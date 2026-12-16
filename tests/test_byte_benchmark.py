import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("byte_benchmark",ROOT/"py/byte_benchmark.py")
b=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(b)
PINNED=Path(os.environ.get("NEAT3D_PINNED_ROOT",ROOT))


class TestBytes(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(414)
        self.x=b.f32(self.rng.uniform(-.7,.7,(9,45)))

    def test_payload_arithmetic(self):
        self.assertEqual(b.HEADER.size,16)
        self.assertEqual(b.CPPN_COUNT,385)
        self.assertEqual(sum(a*c for a,c in b.shapes(45,2,32)),3008)
        for mode,count,expected in (("cppn",385,1564),("direct_decoder",3008,6040),
                                    ("direct_full",3008,12056)):
            g=b.f32(self.rng.normal(0,.2,count))
            blob,enc,_=b.pack(mode,self.x[:1],2,32,g)
            self.assertEqual(len(blob),expected)
            self.assertEqual(b.unpack(blob).shape,(1,45))

    def test_strict_break_even(self):
        for M,N in ((1540,9),(6016,35),(12032,70)):
            self.assertEqual(b.strict_break_even(45,2,M),N)
            self.assertGreaterEqual(M+8*(N-1),180*(N-1))
            self.assertLess(M+8*N,180*N)
        self.assertIsNone(b.strict_break_even(2,2,100))
        self.assertEqual(b.strict_break_even(45,2,172),2)
        self.assertEqual(b.strict_break_even(45,2,1540,extra_per_record=172),None)

    def test_lossless_and_lossy(self):
        for mode in ("raw32","zlib32"):
            blob,_,_=b.pack(mode,self.x)
            np.testing.assert_array_equal(self.x,b.unpack(blob))
        for mode,expected in (("raw16",16+90*9),("int8",16+49*9)):
            blob,_,_=b.pack(mode,self.x)
            self.assertEqual(len(blob),expected)
            y=b.unpack(blob)
            self.assertLess(b.mse(self.x,y),1e-5)
        blob,_,_=b.pack("zero",self.x)
        self.assertEqual(len(blob),16)
        self.assertFalse(np.any(b.unpack(blob)))

    def test_int8_zero_scale(self):
        blob,_,_=b.pack("int8",np.zeros((2,45),dtype="f4"))
        np.testing.assert_array_equal(b.unpack(blob),np.zeros((2,45)))

    def test_full_decoder_equivalence(self):
        g=b.f32(self.rng.normal(0,.5,3008))
        a,_,_=b.pack("direct_full",self.x,2,32,g)
        d,_,_=b.pack("direct_decoder",self.x,2,32,g)
        np.testing.assert_array_equal(b.unpack(a),b.unpack(d))
        self.assertEqual(len(a)-len(d),6016)
        cpp=b.f32(self.rng.normal(0,.5,385))
        full=b.decode_weights(cpp[None],45,2,32,"cppn")
        dec=b.decode_weights(cpp[None],45,2,32,"cppn",decoder_only=True)
        for v,w in zip(full[2:],dec): np.testing.assert_array_equal(v,w)
        blob,_,_=b.pack("cppn",self.x,2,32,cpp)
        np.testing.assert_array_equal(b.unpack(blob),b.decode(full[2:],b.encode(full,self.x[None]))[0])

    def test_preencoded_native_bridge(self):
        for mode,count in (("cppn",385),("direct_full",3008),("direct_decoder",3008)):
            g=b.f32(self.rng.normal(0,.3,count))
            ws=b.decode_weights(g[None],45,2,32,"cppn" if mode=="cppn" else "direct_full")
            z=b.encode(ws,self.x[None])[0]
            blob=b.pack_genome_latents(mode,g,z,45,32)
            old,_,_=b.pack(mode,self.x,2,32,g)
            self.assertEqual(blob,old)
            np.testing.assert_array_equal(b.unpack(blob),b.unpack(old))

    def test_cppn_scalar_oracle(self):
        g=b.f32(self.rng.normal(0,.3,385))
        W=b.decode_weights(g[None],45,2,32,"cppn")
        for l,(a,c) in enumerate(b.shapes(45,2,32)):
            for i,j in ((0,0),(a-1,c-1),(a//2,c//2)):
                x=np.array([i/max(a-1,1),l/3,j/max(c-1,1),(l+1)/3,1.],dtype=np.float64)
                off=0
                for z,(n,m) in enumerate(zip(b.CPPN_DIMS,b.CPPN_DIMS[1:])):
                    mat=g[off:off+n*m].reshape(n,m); off+=n*m
                    bias=g[off:off+m]; off+=m
                    x=x@mat+bias
                    if z<2:x=np.tanh(x)
                self.assertAlmostEqual(float(W[l][0,i,j]),float(np.tanh(x[0])*2/np.sqrt(a)),places=6)

    def test_codec_validation(self):
        blob,_,_=b.pack("raw32",self.x)
        for invalid in (blob[:-1],blob+b"x",b"BAD!"+blob[4:],b"",blob[:4]+b"\xff"+blob[5:]):
            with self.assertRaises(ValueError): b.unpack(invalid)
        for mode in ("dct","pca","cppn","direct_decoder","direct_full","int8","zlib32"):
            model=(b.pca_fit(self.x,2) if mode=="pca" else
                   b.f32(self.rng.normal(0,.2,385 if mode=="cppn" else 3008)) if mode in
                   ("cppn","direct_decoder","direct_full") else None)
            blob,_,_=b.pack(mode,self.x,2,32 if mode in ("cppn","direct_decoder","direct_full") else 0,model)
            with self.assertRaises(ValueError): b.unpack(blob[:-1])

    def test_standalone_fresh_process(self):
        g=b.f32(self.rng.normal(0,.3,385))
        blob,_,_=b.pack("cppn",self.x,2,32,g)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"packet.n3db";p.write_bytes(blob)
            child=subprocess.check_output([sys.executable,"-c",
                "import sys; sys.path.insert(0,sys.argv[1]); import byte_benchmark as b; "
                "from pathlib import Path; import hashlib; print(hashlib.sha256(b.unpack(Path(sys.argv[2]).read_bytes()).tobytes()).hexdigest())",
                str(ROOT/"py"),str(p)],cwd=tmp,text=True).strip()
            import hashlib
            self.assertEqual(child,hashlib.sha256(b.unpack(blob).tobytes()).hexdigest())

    def test_pca_and_dct(self):
        _,train,test=b.dataset("smooth_rank2",11)
        blob,_,_=b.pack("pca",test,2,model=b.pca_fit(train,2))
        self.assertEqual(len(blob),16+45*3*4+64*2*4)
        self.assertLess(b.mse(test,b.unpack(blob)),1e-12)
        blob,_,_=b.pack("dct",test,45)
        self.assertLess(b.mse(test,b.unpack(blob)),1e-12)

    def test_same_reuse_decoder_and_prefix(self):
        _,train,test=b.dataset("iid",11)
        g,_=b.evolve(train,45,2,32,"cppn",17,8,1)
        blob,enc,M=b.pack("cppn",test,2,32,g)
        for n in (1,9,64):
            prefix=enc(test[:n])
            self.assertEqual(len(prefix),16+M+8*n)
            self.assertEqual(prefix[16:16+M],blob[16:16+M])
            np.testing.assert_allclose(b.unpack(prefix),b.unpack(blob)[:n],atol=5e-7,rtol=5e-7)

    def test_selection_pin(self):
        source=ast.parse((PINNED/"py/compress_neat.py").read_text())
        names={"nondominated_fronts","crowding_order","pareto_select"}
        tree=ast.Module(body=[x for x in source.body if isinstance(x,ast.FunctionDef) and x.name in names],type_ignores=[])
        ns={"np":np}
        exec(compile(tree,"pinned_selection","exec"),ns)
        for n in (4,12,48):
            for _ in range(20):
                obj=self.rng.integers(0,8,(n,2)).astype("f8")
                np.testing.assert_array_equal(b.selection(obj,n),ns["pareto_select"](obj,n))

    def test_matched_both_errors(self):
        rows=[dict(codec="cppn",k=2,bytes=100,mse1=.1,mse5=.2),
              dict(codec="raw32",k=0,bytes=200,mse1=0,mse5=0),
              dict(codec="dct",k=2,bytes=20,mse1=.09,mse5=.21),
              dict(codec="dct",k=4,bytes=30,mse1=.1,mse5=.2)]
        self.assertEqual(b.matched(rows)[0]["baseline"]["k"],4)

    def test_evolution_repeat(self):
        _,train,_=b.dataset("iid",11)
        for mode in ("cppn","direct_full"):
            g,a=b.evolve(train,45,2,32,mode,22,8,2)
            h,c=b.evolve(train,45,2,32,mode,22,8,2)
            np.testing.assert_array_equal(g,h)
            self.assertEqual(a,c)

    @unittest.skipUnless(importlib.util.find_spec("jax"),"JAX unavailable")
    def test_native_jax_parity(self):
        os.environ.setdefault("JAX_PLATFORMS","cpu")
        import jax
        import jax.numpy as jnp
        spec=importlib.util.spec_from_file_location("native_neat",PINNED/"py/compress_neat.py")
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        _,sh=m.cppn_init(jax.random.PRNGKey(3))
        g=b.f32(self.rng.normal(0,.3,385))
        native=m.decode_substrate(jnp.array(g[None]),sh,m.substrate_coords([45,32,2,32,45]))
        ref=b.decode_weights(g[None],45,2,32,"cppn")
        for a,c in zip(native,ref): np.testing.assert_allclose(a,c,atol=2e-6,rtol=2e-6)
        lat=m.encode_population(native,jnp.array(self.x[:1]))
        actual=m.decode_population(native,lat)
        blob=b.pack_genome_latents("cppn",g,np.asarray(lat),45,32)
        np.testing.assert_allclose(actual,b.unpack(blob),atol=3e-6,rtol=3e-6)

    def test_audit_market(self):
        a=b.audit(PINNED)
        self.assertEqual((a["D"],a["unique_ids"],len(a["market_exports"])),(45,14,12))
        row=next(x for x in a["market_exports"] if x["h"]==32 and x["k"]==2)
        self.assertEqual(row["embedding_bytes"],1310)
        self.assertAlmostEqual(row["export_mse1"],125.48005469352934,places=8)
        self.assertFalse(row["genome_present"])
        self.assertFalse(row["direct_embedding_present"])


if __name__=="__main__":
    unittest.main()
