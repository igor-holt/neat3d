#!/usr/bin/env python3
"""Coordinate-only byte benchmark; independent NumPy reference, not native JAX.
No network, sweep execution, or writes to historical results. Python >=3.10, NumPy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import zlib

import numpy as np

HEADER = struct.Struct("<4sBBHHHI")  # magic, version, codec, D, k, h, records
MAGIC = b"N3DB"
VERSION = 1
MODES = {"raw32": 0, "raw16": 1, "int8": 2, "zlib32": 3, "dct": 4,
         "pca": 5, "cppn": 6, "direct_decoder": 7, "direct_full": 8,
         "zero": 9}
NAMES = {v: k for k, v in MODES.items()}
CPPN_DIMS = (5, 16, 16, 1)
CPPN_COUNT = sum((a + 1) * b for a, b in zip(CPPN_DIMS, CPPN_DIMS[1:]))
LIMIT = np.float32(1.5)
DTYPE = np.dtype("<f4")


def f32(x):
    return np.asarray(x, dtype=DTYPE)


def mse(x, y):
    return float(np.mean((np.asarray(x, dtype=np.float64) -
                          np.asarray(y, dtype=np.float64)) ** 2))


def strict_break_even(D, k, model_bytes, raw_header=HEADER.size,
                      codec_header=HEADER.size, extra_per_record=0):
    """First integer N with raw bytes strictly greater than coded bytes."""
    gap = 4 * (D - k) - extra_per_record
    if gap <= 0:
        return None
    return max(1, (model_bytes + codec_header - raw_header) // gap + 1)


def shapes(D, k, h):
    s = [D, h, k, h, D] if h else [D, k, D]
    return list(zip(s[:-1], s[1:]))


def coords(D, k, h):
    layers = shapes(D, k, h)
    out = []
    for l, (a, b) in enumerate(layers):
        xi, xo = np.meshgrid(np.linspace(0, 1, a, dtype=DTYPE),
                             np.linspace(0, 1, b, dtype=DTYPE), indexing="ij")
        out.append(f32(np.stack([xi, np.full_like(xi, l / max(len(layers)-1, 1)),
                                  xo, np.full_like(xo, (l+1) / max(len(layers)-1, 1)),
                                  np.ones_like(xi)], axis=-1).reshape(-1, 5)))
    return out


def decode_weights(genomes, D, k, h, mode, decoder_only=False):
    """Matches pinned engine's mathematical query, clamp, scaling, and topology."""
    genomes = f32(genomes)
    if genomes.ndim != 2:
        raise ValueError("expected population matrix")
    layers = shapes(D, k, h)
    if mode == "cppn":
        if genomes.shape[1] != CPPN_COUNT:
            raise ValueError("invalid CPPN genome width")
        queries = coords(D, k, h)
        if decoder_only:
            queries = queries[len(layers)//2:]
            layers = layers[len(layers)//2:]
        x = np.broadcast_to(np.concatenate(queries)[None], (len(genomes), sum(a*b for a,b in layers), 5))
        off = 0
        for i, (a, b) in enumerate(zip(CPPN_DIMS, CPPN_DIMS[1:])):
            W = genomes[:, off:off+a*b].reshape(-1, a, b)
            off += a*b
            bias = genomes[:, off:off+b]
            off += b
            x = x @ W + bias[:, None, :]
            if i < len(CPPN_DIMS)-2:
                x = np.tanh(x)
        y = x[..., 0]
    else:
        if mode not in {"direct_full", "direct_decoder"}:
            raise ValueError("unknown genome mode")
        if mode == "direct_decoder":
            layers = layers[len(layers)//2:]
        if genomes.shape[1] != sum(a*b for a,b in layers):
            raise ValueError("invalid direct genome width")
        y = genomes
    out, off = [], 0
    for a, b in layers:
        out.append((np.tanh(y[:, off:off+a*b]) * np.float32(2/math.sqrt(a))).reshape(-1,a,b))
        off += a*b
    if decoder_only and mode == "direct_full":
        out = out[len(out)//2:]
    return out


def encode(ws, x):
    for W in ws[:len(ws)//2]:
        x = np.tanh(x @ W)
    return x


def decode(ws, z):
    for i, W in enumerate(ws):
        z = z @ W
        if i < len(ws)-1:
            z = np.tanh(z)
    return np.clip(z, -LIMIT, LIMIT)


def fitness(ws, X, cycles=5):
    x = np.broadcast_to(X[None], (ws[0].shape[0], *X.shape))
    x0 = x
    out = []
    for _ in range(cycles):
        x = decode(ws[len(ws)//2:], encode(ws, x))
        out.append(np.mean((x-x0)**2, axis=(1,2), dtype=np.float64))
    return np.stack([out[0], out[-1]], axis=1)


def fronts(obj):
    dom = np.all(obj[:,None] <= obj[None,:], axis=2) & np.any(obj[:,None] < obj[None,:], axis=2)
    incoming = dom.sum(axis=0)
    result = []
    while (front := np.flatnonzero(incoming == 0)).size:
        result.append(front)
        incoming[front] = -1
        incoming -= dom[front].sum(axis=0)
    return result


def selection(obj, count):
    # Independent NumPy implementation of corrected PR rank / unique-point crowding.
    selected = []
    for front in fronts(obj):
        pts, inv = np.unique(obj[front], axis=0, return_inverse=True)
        distance = np.zeros(len(pts))
        for m in range(2):
            values, group = np.unique(pts[:,m], return_inverse=True)
            if len(values) > 1:
                c = np.full(len(values), np.inf)
                c[1:-1] = (values[2:]-values[:-2])/(values[-1]-values[0])
                distance += c[group]
        seen = np.zeros(len(pts), dtype=int)
        keys = []
        for i, g in zip(front, inv):
            keys.append((seen[g], -distance[g], int(i)))
            seen[g] += 1
        selected.extend(i for _,_,i in sorted(keys))
    return np.array(selected[:count])


def evolve(X, D, k, h, mode, seed, P, G):
    rng = np.random.default_rng(seed)
    count = CPPN_COUNT if mode == "cppn" else sum(a*b for a,b in shapes(D,k,h))
    pop = f32(rng.normal(0, .5, (P,count)))
    elite = 2
    sigma = .12 if mode == "cppn" else .25
    for g in range(G+1):
        obj = fitness(decode_weights(pop,D,k,h,mode), X)
        if g == G:
            break
        chosen = pop[selection(obj, P-elite)]
        partners = chosen[rng.integers(0,len(chosen),len(chosen))]
        child = np.where(rng.random(chosen.shape)<.5,chosen,partners)
        child += f32(rng.normal(0,sigma,child.shape))*(rng.random(child.shape)<.3)
        pop = np.concatenate([chosen[:elite], np.clip(child,-3,3)])
    front = fronts(obj)[0]
    i = min(front, key=lambda i:(obj[i,1]+.5*obj[i,0],obj[i,1],obj[i,0],int(i)))
    return pop[i].copy(), obj[i].tolist()


def dct_basis(D,k):
    j = np.arange(D)[:,None]
    t = np.arange(k)[None,:]
    B = np.cos(np.pi*(j+.5)*t/D)*math.sqrt(2/D)
    B[:,0] /= math.sqrt(2)
    return f32(B)


def pca_fit(X,k):
    mean = f32(X.mean(axis=0,dtype=np.float64))
    _, _, vt = np.linalg.svd(X.astype(np.float64)-mean, full_matrices=False)
    if k > len(vt):
        raise ValueError("insufficient train records")
    return mean, f32(vt[:k].T)


def pack(mode, X, k=0, h=0, model=None):
    """Serialize actual coordinate-only stream; return blob, reusable encoder."""
    X = f32(X)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("expected finite records x D")
    n,D = X.shape
    if not 0 < n <= 0xffffffff or not 0 < D <= 65535:
        raise ValueError("invalid dimensions")
    if mode in {"raw32","raw16","int8","zlib32","zero"}:
        k=h=0
    model_bytes = b""
    if mode == "raw32":
        fn = lambda x: f32(x).tobytes()
    elif mode == "raw16":
        fn = lambda x: np.asarray(x,dtype="<f2").tobytes()
    elif mode == "zlib32":
        fn = lambda x: zlib.compress(f32(x).tobytes(),9)
    elif mode == "int8":
        def fn(x):
            scale = f32(np.max(np.abs(x),axis=1)/127)
            safe = np.where(scale==0,1,scale)
            q = np.clip(np.rint(x/safe[:,None]),-127,127).astype("i1")
            return b"".join(f32([s]).tobytes()+row.tobytes() for s,row in zip(scale,q))
    elif mode == "zero":
        fn = lambda x: b""
    elif mode in {"dct","pca"}:
        if mode=="pca":
            mu,B = model
            mu,B = f32(mu),f32(B)
            if mu.shape!=(D,) or B.shape!=(D,k):
                raise ValueError("invalid PCA model")
            model_bytes = mu.tobytes()+B.tobytes()
        else:
            mu,B = np.zeros(D,dtype=DTYPE),dct_basis(D,k)
        fn = lambda x: f32((x-mu)@B).tobytes()
    elif mode in {"cppn","direct_decoder","direct_full"}:
        g = f32(model)
        full_mode = "cppn" if mode=="cppn" else "direct_full"
        ws = decode_weights(g[None],D,k,h,full_mode)
        if mode=="direct_decoder":
            g = g[sum(a*b for a,b in shapes(D,k,h)[:len(ws)//2]):]
        model_bytes = g.tobytes()
        fn = lambda x: f32(encode(ws,f32(x)[None])[0]).tobytes()
    else:
        raise ValueError("unknown codec")
    head = HEADER.pack(MAGIC,VERSION,MODES[mode],D,k,h,n)
    def encode_stream(x):
        x = f32(x)
        if x.ndim!=2 or x.shape[1]!=D or not np.isfinite(x).all():
            raise ValueError("invalid input shape/value")
        return HEADER.pack(MAGIC,VERSION,MODES[mode],D,k,h,len(x))+model_bytes+fn(x)
    return head+model_bytes+fn(X), encode_stream, len(model_bytes)


def pack_genome_latents(mode, genome, latents, D, h):
    """Bridge for a future native engine export: serialize its selected genome
    and *already computed* latents without re-encoding source coordinates.

    Direct decoder mode accepts the full direct genome, and transmits only the
    decoder half. Caller must verify decoded projection against native export.
    """
    z=f32(latents)
    g=f32(genome)
    if z.ndim!=2 or g.ndim!=1 or not len(z) or not np.isfinite(z).all() or not np.isfinite(g).all():
        raise ValueError("invalid genome or latent values")
    n,k=z.shape
    if not 1<=k<=D<=65535 or not 0<=h<=1024 or n*D>10_000_000:
        raise ValueError("invalid architecture")
    layers=shapes(D,k,h)
    if mode=="cppn":
        expected=CPPN_COUNT
    elif mode in {"direct_full","direct_decoder"}:
        expected=sum(a*b for a,b in layers)
    else:
        raise ValueError("invalid genome codec")
    if g.size!=expected:
        raise ValueError("genome width mismatch")
    if mode=="direct_decoder":
        g=g[sum(a*b for a,b in layers[:len(layers)//2]):]
    return HEADER.pack(MAGIC,VERSION,MODES[mode],D,k,h,n)+g.tobytes()+z.tobytes()


def unpack(blob):
    """Decode from bytes alone and codec spec; no source, encoder or external model."""
    if len(blob)<HEADER.size:
        raise ValueError("truncated header")
    magic,ver,mode,D,k,h,n = HEADER.unpack_from(blob)
    if magic!=MAGIC or ver!=VERSION or mode not in NAMES or not D or not n:
        raise ValueError("invalid header")
    # Benchmark file format: bounded allocation; not an arbitrary untrusted-file service.
    if n*D > 10_000_000 or h>1024:
        raise ValueError("shape above format safety limit")
    mode=NAMES[mode]
    data=memoryview(blob)[HEADER.size:]
    def floats(count):
        nonlocal data
        if len(data)<count*4:
            raise ValueError("truncated floats")
        v=np.frombuffer(data[:count*4],dtype=DTYPE)
        data=data[count*4:]
        if not np.isfinite(v).all():
            raise ValueError("nonfinite floats")
        return v
    if mode in {"raw32","raw16","int8","zlib32","zero"} and (k or h):
        raise ValueError("unexpected architecture metadata")
    if mode=="raw32":
        out=floats(n*D).reshape(n,D)
    elif mode=="raw16":
        if len(data)!=n*D*2: raise ValueError("bad raw16 length")
        out=np.frombuffer(data,dtype="<f2").astype(DTYPE).reshape(n,D)
        data=data[len(data):]
    elif mode=="int8":
        if len(data)!=n*(D+4): raise ValueError("bad int8 length")
        values=[]
        for _ in range(n):
            scale=floats(1)[0]
            if scale<0: raise ValueError("invalid scale")
            values.append(scale*np.frombuffer(data[:D],dtype="i1").astype(DTYPE))
            data=data[D:]
        out=np.stack(values)
    elif mode=="zlib32":
        d=zlib.decompressobj()
        raw=d.decompress(data,n*D*4+1)
        if len(raw)!=n*D*4 or not d.eof or d.unused_data or d.unconsumed_tail:
            raise ValueError("invalid zlib stream")
        out=np.frombuffer(raw,dtype=DTYPE).reshape(n,D)
        data=data[len(data):]
    elif mode=="zero":
        out=np.zeros((n,D),dtype=DTYPE)
    else:
        if not 1<=k<=D:
            raise ValueError("invalid latent dimension")
        if mode in {"pca","dct"}:
            if D*k>1_000_000: raise ValueError("basis too large")
            if h: raise ValueError("unexpected hidden width")
            if mode=="pca":
                mu=floats(D)
                B=floats(D*k).reshape(D,k)
            else:
                mu=np.zeros(D,dtype=DTYPE)
                B=dct_basis(D,k)
            out=floats(n*k).reshape(n,k)@B.T+mu
        else:
            layers=shapes(D,k,h)
            if sum(a*b for a,b in layers)>1_000_000: raise ValueError("substrate too large")
            selected=layers[len(layers)//2:] if mode=="direct_decoder" else layers
            count=CPPN_COUNT if mode=="cppn" else sum(a*b for a,b in selected)
            g=floats(count)
            ws=decode_weights(g[None],D,k,h,mode,decoder_only=True)
            out=decode(ws, floats(n*k).reshape(1,n,k))[0]
    if len(data) or not np.isfinite(out).all():
        raise ValueError("trailing data or nonfinite reconstruction")
    return f32(out)


def measured(name,X,k=0,h=0,model=None):
    blob, enc, mbytes=pack(name,X,k,h,model)
    rec=unpack(blob)
    x=rec
    for _ in range(4): x=unpack(enc(x))
    # Measure encoded prefix sizes as actual streams, and prefix quality on the
    # corresponding subset of the full decoded batch (same immutable decoder).
    prefixes={str(n):{"bytes":len(enc(X[:n])),"mse1":mse(X[:n],rec[:n]),
                       "mse5":mse(X[:n],x[:n])}
              for n in (1,2,4,8,9,10,16,32,35,64) if n<=len(X)}
    return {"codec":name,"k":k,"h":h,"records":len(X),
            "header_bytes":HEADER.size,"model_bytes":mbytes,
            "record_payload_bytes":len(blob)-HEADER.size-mbytes,
            "bytes":len(blob),"raw32_bytes":HEADER.size+X.size*4,
            "compression_ratio":(HEADER.size+X.size*4)/len(blob),
            "mse1":mse(X,rec),"mse5":mse(X,x),
            "sha256":hashlib.sha256(blob).hexdigest(),
            "prefix_bytes":{n:v["bytes"] for n,v in prefixes.items()},"prefixes":prefixes}


def matched(rows):
    """Compare same data and both MSE limits, not just latent k."""
    base=[r for r in rows if r["codec"] not in {"cppn","direct_decoder","direct_full"}]
    out=[]
    for r in rows:
        if r["codec"] not in {"cppn","direct_decoder","direct_full"}: continue
        eligible=[b for b in base if b["mse1"]<=r["mse1"]+1e-12 and b["mse5"]<=r["mse5"]+1e-12]
        best=min(eligible,key=lambda b:(b["bytes"],b["mse1"],b["mse5"],b["codec"],b["k"])) if eligible else None
        out.append({"codec":r["codec"],"target_mse1":r["mse1"],"target_mse5":r["mse5"],
                    "coded_bytes":r["bytes"],"baseline":None if best is None else
                    {k:best[k] for k in ("codec","k","bytes","mse1","mse5")}})
    return out


def dataset(family,seed,D=45):
    rng=np.random.default_rng(seed)
    if family=="smooth_rank2":
        t=np.linspace(0,2*np.pi,D,endpoint=False)
        A=rng.uniform(-.6,.6,(81,2))
        X=A@np.stack([np.sin(t),np.cos(t)])
    elif family=="iid":
        X=rng.uniform(-.75,.75,(81,D))
    else: raise ValueError("unknown family")
    X=f32(X)
    return X[:1],X[1:17],X[17:]


def audit(root):
    world=json.loads((root/"data/world_market.json").read_bytes())
    ids=[n["id"] for n in world["nodes"]]
    positions=json.loads((root/"data/layout_market.json").read_bytes())["positions"]
    X=f32([positions[i] for i in ids]).reshape(1,-1)
    D=X.shape[1]
    rows=[]
    for p in sorted((root/"results").glob("embedding_market_*_cppn.json")):
        e=json.loads(p.read_bytes())
        if e["ids"]!=ids: raise ValueError("ID order mismatch")
        q=p.with_name(p.name.replace("embedding","pareto"))
        d=q.with_name(q.name.replace("cppn","direct"))
        a,b=(json.loads(f.read_bytes()) for f in (q,d))
        k,h=a["arch"]["latent"],a["arch"]["hidden"]
        recon=f32(e["recon"]).reshape(1,-1)
        decoder_params=h*(D+k)
        assert a["genome_dim"]==CPPN_COUNT and b["genome_dim"]==2*decoder_params
        rows.append({"k":k,"h":h,"embedding_bytes":p.stat().st_size,
                     "embedding_zlib9_bytes":len(zlib.compress(p.read_bytes(),9)),
                     "cppn_pareto_bytes":q.stat().st_size,"direct_pareto_bytes":d.stat().st_size,
                     "cppn_reported_mse1":a["err1"],"cppn_reported_mse5":a["errC"],
                     "direct_reported_mse1":b["err1"],"direct_reported_mse5":b["errC"],
                     "export_mse1":mse(X,recon),"clipped_export_mse1":mse(X,np.clip(recon,-LIMIT,LIMIT)),
                     "cppn_parameter_payload_bytes":4*(CPPN_COUNT+k),
                     "direct_decoder_payload_bytes":4*(decoder_params+k),
                     "direct_full_payload_bytes":4*(2*decoder_params+k),
                     "cppn_first_strict_N":strict_break_even(D,k,4*CPPN_COUNT),
                     "direct_decoder_first_strict_N":strict_break_even(D,k,4*decoder_params),
                     "direct_full_first_strict_N":strict_break_even(D,k,8*decoder_params),
                     "genome_present":"genome" in e,"direct_embedding_present":p.with_name(p.name.replace("cppn","direct")).exists()})
    if len(rows) != 12:
        raise ValueError(f"expected 12 historical market exports, found {len(rows)}")
    baselines=[measured(m,X) for m in ("raw32","raw16","int8","zlib32","zero")]
    baselines += [measured("dct",X,k) for k in (2,4,8,16,32,45)]
    return {"D":D,"node_records":len(ids),"unique_ids":len(set(ids)),
            "duplicate_ids":sorted({i for i in ids if ids.count(i)>1}),
            "ids_compact_json_bytes":len(json.dumps(ids,separators=(",",":"),ensure_ascii=False).encode()),
            "raw_f32_bytes":X.nbytes,"raw_f32_zlib9_bytes":len(zlib.compress(X.tobytes(),9)),
            "market_exports":rows,"market_baselines":baselines}


def benchmark(root,seeds,P,G):
    result={"expected_source_head":"056af4e40d3d5c59e0b76ad35462d645513cb740",
            "runtime":{"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform(),
                       "zlib":zlib.ZLIB_RUNTIME_VERSION,"backend":"NumPy CPU; independent reference, not JAX"},
            "config":{"D":45,"k":2,"h":32,"P":P,"G":G,"evals_per_mode":P*(G+1),"seeds":seeds,
                      "standalone_train_records":1,"shared_train_records":16,"shared_test_records":64},
            "header_bytes":HEADER.size,"audit":audit(root),"runs":[],
            "source_files": {str(p.relative_to(root)): {
                "sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
                "git_blob_sha1":hashlib.sha1(b"blob "+str(p.stat().st_size).encode()+b"\0"+p.read_bytes()).hexdigest(),
                "bytes":p.stat().st_size}
                for p in sorted([root/"py/compress_neat.py", root/"data/layout_market.json",
                                 root/"data/world_market.json", *list((root/"results").glob("*_market_*json"))])}}
    for family in ("smooth_rank2","iid"):
        for seed in seeds:
            single,train,test=dataset(family,seed)
            for regime,fit,X in (("standalone",single,single),("reuse",train,test)):
                rows=[measured(m,X) for m in ("raw32","raw16","int8","zlib32","zero")]
                for k in (2,4,8,16,32,45): rows.append(measured("dct",X,k))
                # PCA learns only from separate train set; no test leakage even for standalone.
                for k in (2,4,8,16): rows.append(measured("pca",X,k,model=pca_fit(train,k)))
                training={}
                for mode in ("cppn","direct_full"):
                    g,obj=evolve(fit,45,2,32,mode,seed+1000,P,G)
                    training[mode]={"mse1":obj[0],"mse5":obj[1],"genome_sha256":hashlib.sha256(g.tobytes()).hexdigest()}
                    rows.append(measured(mode,X,2,32,g))
                    if mode=="direct_full": rows.append(measured("direct_decoder",X,2,32,g))
                result["runs"].append({"family":family,"seed":seed,"regime":regime,"training":training,
                                       "rows":rows,"matched":matched(rows),
                                       "matched_prefixes":{str(n):matched([
                                           {"codec":r["codec"],"k":r["k"], **r["prefixes"][str(n)]}
                                           for r in rows]) for n in (9,35) if n<=len(X)}})
                print(f"{family} seed={seed} {regime} complete",flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,help="read-only pinned repository or snapshot")
    p.add_argument("--decode",type=Path,help="decode one standalone packet to .npy, with no source repo")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[11,29,47])
    p.add_argument("--population",type=int,default=48)
    p.add_argument("--generations",type=int,default=50)
    a=p.parse_args()
    if a.decode is not None:
        if a.repo is not None: p.error("--decode and --repo are mutually exclusive")
        if a.output.suffix!=".npy": p.error("decoder output must end in .npy")
        reconstruction=unpack(a.decode.read_bytes())
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("xb") as f: np.save(f,reconstruction,allow_pickle=False)
        return
    if a.repo is None: p.error("--repo or --decode is required")
    if a.population<4 or a.generations<0: p.error("require population >= 4 and generations >= 0")
    target=a.output.resolve()
    if target.is_relative_to((a.repo/"results").resolve()):
        p.error("refusing to write in historical results/")
    if target.exists(): p.error("output already exists; choose a new path")
    result=benchmark(a.repo,a.seeds,a.population,a.generations)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("x") as f: json.dump(result,f,indent=2,allow_nan=False); f.write("\n")


if __name__=="__main__":
    main()
