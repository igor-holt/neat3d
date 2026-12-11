#!/usr/bin/env python3
"""HyperNEAT (CPPN -> substrate autoencoder) + direct-encoding GA, both vectorized in JAX.

Goal per user: identify the highest compression rate at the lowest error accumulation.

Pipeline per world (queues / seismic / market) and per architecture (latent dim k, hidden H):
  - substrate = symmetric autoencoder  D -> H -> ... -> k -> ... -> H -> D
    where D = 3 * n_nodes (the 3D layout point cloud).
  - HyperNEAT mode: a CPPN maps (x_in, y_in, x_out, y_out, bias) -> weight, so the
    autoencoder weights are *generated* by an evolved CPPN genome (small genome, big net).
  - direct mode: genome = the autoencoder weights themselves (classic direct NEAT-style encoding).
  - fitness (multi-objective): maximize compression ratio r = D / k,
    minimize reconstruction error err1, minimize error accumulation errC after C encode/decode cycles.
  - evolution: vectorized GA over the population with non-dominated (Pareto) selection
    on (r is constant per arch, so effectively err1 vs errC), plus elitism.

Outputs: results/summary.json, results/pareto_<world>_<arch>_<mode>.json,
results/embedding_<world>_<arch>_<mode>.json (latent coords per node, best knee individual).
"""
import json, os, sys, time, itertools
import numpy as np
import jax
import jax.numpy as jnp
from jax import random, vmap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

WORLDS = ["queues", "seismic", "market"]
ARCHS = [{"latent": k, "hidden": h} for k in (2, 3, 4, 6, 8, 12) for h in (32, 64)]
POP = 48
GENS = 50
CYCLES = 5
SEED = 11


# ---------------- CPPN genome ----------------
def cppn_dims(hidden=(16, 16)):
    return [5, *hidden, 1]


def cppn_init(key, hidden=(16, 16)):
    dims = cppn_dims(hidden)
    params = []
    for i, o in zip(dims[:-1], dims[1:]):
        key, k1, k2 = random.split(key, 3)
        W = random.normal(k1, (i, o)) * np.sqrt(2.0 / (i + o))
        b = jnp.zeros(o)
        params.append((W, b))
    flat, shapes = [], []
    for W, b in params:
        shapes.append((W.shape, b.shape))
        flat.append(W.ravel())
        flat.append(b.ravel())
    return jnp.concatenate(flat), shapes


def cppn_apply_unflat(flat, shapes, x):
    """x: (..., 5) -> (..., 1)"""
    off = 0
    for Ws, bs in shapes:
        W = flat[off:off + int(np.prod(Ws))].reshape(Ws); off += int(np.prod(Ws))
        b = flat[off:off + int(np.prod(bs))].reshape(bs); off += int(np.prod(bs))
        x = jnp.tanh(x @ W + b) if (Ws, bs) != shapes[-1] else x @ W + b
    return x


cppn_apply = vmap(cppn_apply_unflat, in_axes=(0, None, None))


def substrate_coords(sizes):
    """For each weight matrix between layer l (size a) and l+1 (size b), build query grid."""
    coords = []
    n_layers = len(sizes) - 1
    for l in range(n_layers):
        a, b = sizes[l], sizes[l + 1]
        ya = l / max(n_layers - 1, 1)
        yb = (l + 1) / max(n_layers - 1, 1)
        xi = jnp.linspace(0, 1, a)
        xo = jnp.linspace(0, 1, b)
        g = jnp.stack(jnp.meshgrid(xi, xo, indexing="ij"), axis=-1).reshape(-1, 2)
        q = jnp.concatenate([g[:, 0:1], jnp.full((a * b, 1), ya), g[:, 1:2], jnp.full((a * b, 1), yb),
                             jnp.ones((a * b, 1))], axis=1)  # (a*b, 5)
        coords.append((q, (a, b)))
    return coords


def decode_substrate(pop_flat, shapes_cppn, coords):
    """pop_flat: (P, cppn_dim) -> list of (P, a*b) weight vectors per layer."""
    outs = []
    for q, (a, b) in coords:
        w = cppn_apply(pop_flat, shapes_cppn, q)  # (P, a*b, 1)
        w = jnp.tanh(w) * jnp.sqrt(1.0 / a) * 2.0  # HyperNEAT clamp + fan-in scaling
        outs.append(w.reshape(pop_flat.shape[0], a, b))
    return outs


# ---------------- autoencoder forward ----------------
def forward(weights, x):
    """weights: list of (a,b) matrices (single individual). x: (D,)"""
    h = x
    for i, W in enumerate(weights):
        h = h @ W
        h = jnp.where(i == len(weights) - 1, h, jnp.tanh(h))
    return h


def encode_decode_cycle(weights, X, cycles):
    """X: (N,3). Returns (err1, errC) after 1 and `cycles` encode/decode rounds."""
    mid = len(weights) // 2
    x = X.reshape(-1)
    orig = x
    errs = []
    for c in range(cycles):
        h = x
        for i, W in enumerate(weights[:mid]):
            h = jnp.tanh(h @ W)
        for i, W in enumerate(weights[mid:]):
            h = h @ W
            if i < len(weights) - mid - 1:
                h = jnp.tanh(h)
        x = h
        errs.append(float(jnp.mean((x - orig) ** 2)))
    return errs[0], errs[-1], errs


# vectorized over population
def pop_fitness(weights_pop, X, cycles=CYCLES):
    """weights_pop: list of (P,a,b). Returns err1 (P,), errC (P,), err_curve (P,cycles)."""
    mid = len(weights_pop) // 2
    P = weights_pop[0].shape[0]
    x0 = X.reshape(-1)[None, :].repeat(P, axis=0)  # (P,D)
    curves = []
    x = x0
    for c in range(cycles):
        h = x
        for i, W in enumerate(weights_pop[:mid]):
            h = jnp.tanh(jnp.einsum('pd,pdb->pb', h, W))
        for i, W in enumerate(weights_pop[mid:]):
            h = jnp.einsum('pd,pdb->pb', h, W)
            if i < len(weights_pop) - mid - 1:
                h = jnp.tanh(h)
        x = jnp.clip(h, -1.5, 1.5)  # project back onto the data domain each cycle
        curves.append(jnp.mean((x - x0) ** 2, axis=1))
    return jnp.stack(curves[:1], axis=1)[:, 0], jnp.stack(curves, axis=1)[:, -1], jnp.stack(curves, axis=1)


# ---------------- GA with Pareto selection ----------------
def pareto_select(objs, P):
    """objs: (pop, 2) minimize both. Returns indices of survivors (size P)."""
    pop = objs.shape[0]
    is_dom = np.zeros((pop, pop), dtype=bool)
    for i in range(pop):
        is_dom[i] = np.all(objs <= objs[i], axis=1) & ~np.all(objs == objs[i], axis=1)
    dominated_count = is_dom.sum(axis=0)
    ranks = np.argsort(dominated_count)
    survivors = []
    front = []
    for idx in ranks:
        if len(survivors) >= P:
            break
        survivors.append(idx)
        front.append(idx)
    # fill remaining by crowding on the last front-ish: just take lowest dominated count then random
    if len(survivors) < P:
        rest = [i for i in range(pop) if i not in survivors]
        survivors += rest[: P - len(survivors)]
    return np.array(survivors[:P])


def evolve(genome_dim, fitness_fn, key, P=POP, G=GENS, mut_sigma=0.15, elite=4):
    key, k = random.split(key)
    pop = random.normal(k, (P, genome_dim)) * 0.5
    best = None
    for g in range(G):
        obj = fitness_fn(pop)  # tuple of (P,) arrays to minimize
        obj_arr = np.stack([np.asarray(o) for o in obj], axis=1)  # (P, 2)
        sel = pareto_select(obj_arr, P - elite)
        elites = sel[:elite]
        key, k1, k2 = random.split(key, 3)
        newpop = pop[elites]
        # variation: crossover + mutation
        parents = pop[np.asarray(sel)]
        idx = random.randint(k1, (P - elite,), 0, len(sel))
        partner = parents[idx]
        mask = random.uniform(k2, (P - elite, genome_dim)) < 0.5
        child = jnp.where(mask, parents[: P - elite], partner)
        key, k3 = random.split(key)
        child = jnp.clip(child + random.normal(k3, child.shape) * mut_sigma * (random.uniform(k3, child.shape) < 0.3), -3.0, 3.0)
        pop = jnp.concatenate([newpop, child], axis=0)
    obj = fitness_fn(pop)
    return pop, np.stack([np.asarray(o) for o in obj], axis=1)


def run_world(name):
    layout = json.load(open(os.path.join(DATA, f"layout_{name}.json")))
    world = json.load(open(os.path.join(DATA, f"world_{name}.json")))
    ids = [n["id"] for n in world["nodes"]]
    X = jnp.array([layout["positions"][i] for i in ids], dtype=jnp.float32)
    N = X.shape[0]
    D = N * 3
    summary = {"world": name, "nodes": N, "dim": D, "archs": []}
    for arch in ARCHS:
        k, h = arch["latent"], arch["hidden"]
        sizes = [D, h, k, h, D] if h > 0 else [D, k, D]
        coords = substrate_coords(sizes)
        # ---- HyperNEAT mode ----
        key = random.PRNGKey(SEED + N + k * 7 + h)
        flat0, shapes_c = cppn_init(key)
        gdim = flat0.shape[0]

        def fit_cppn(pop_flat):
            Ws = decode_substrate(pop_flat, shapes_c, coords)
            return pop_fitness(Ws, X)[:2]

        t0 = time.time()
        pop, obj = evolve(gdim, fit_cppn, key, mut_sigma=0.12)
        err1, errC = np.asarray(obj[:, 0]), np.asarray(obj[:, 1])
        # knee: among pareto, max r/(errC) trade -> r constant per arch; pick min errC with err1 <= 1.05*min err1
        i_best = int(np.argmin(errC + 0.5 * err1))
        Ws = decode_substrate(pop[i_best:i_best + 1], shapes_c, coords)
        Ws1 = [w[0] for w in Ws]
        mid = len(Ws1) // 2
        # latent = encoder applied to the flattened cloud (the compressed representation)
        act = X.reshape(-1)
        for W in Ws1[:mid]:
            act = jnp.tanh(act @ W)
        latent = np.asarray(act)  # (k,)
        # reconstruction = full autoencoder output, reshaped back to (N,3)
        x = act
        for i, W in enumerate(Ws1[mid:]):
            x = x @ W
            if i < len(Ws1) - mid - 1:
                x = jnp.tanh(x)
        recon = np.asarray(x.reshape(N, 3))
        r = D / k
        rec = {"world": name, "arch": arch, "mode": "hyperneat-cppn",
               "compression_ratio": r, "err1": float(err1[i_best]), "errC": float(errC[i_best]),
               "pareto": [[float(r), float(a), float(b)] for a, b in zip(err1, errC)],
               "secs": round(time.time() - t0, 1), "genome_dim": gdim}
        json.dump(rec, open(os.path.join(RESULTS, f"pareto_{name}_{k}_{h}_cppn.json"), "w"))
        json.dump({"ids": ids, "latent": latent.tolist(), "recon": recon.tolist(), "k": k},
                  open(os.path.join(RESULTS, f"embedding_{name}_{k}_{h}_cppn.json"), "w"))
        # ---- direct mode ----
        key2 = random.PRNGKey(SEED + N + k * 13 + h * 3)
        gdim_d = sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))

        def fit_direct(pop_flat):
            Ws = []
            off = 0
            for a, b in zip(sizes[:-1], sizes[1:]):
                Ws.append((jnp.tanh(pop_flat[:, off:off + a * b]) * jnp.sqrt(1.0 / a) * 2.0).reshape(-1, a, b)); off += a * b
            return pop_fitness(Ws, X)[:2]

        t0 = time.time()
        popd, objd = evolve(gdim_d, fit_direct, key2, mut_sigma=0.25)
        err1d, errCd = np.asarray(objd[:, 0]), np.asarray(objd[:, 1])
        j_best = int(np.argmin(errCd + 0.5 * err1d))
        recd = {"world": name, "arch": arch, "mode": "direct-ga",
                "compression_ratio": r, "err1": float(err1d[j_best]), "errC": float(errCd[j_best]),
                "pareto": [[float(r), float(a), float(b)] for a, b in zip(err1d, errCd)],
                "secs": round(time.time() - t0, 1), "genome_dim": int(gdim_d)}
        json.dump(recd, open(os.path.join(RESULTS, f"pareto_{name}_{k}_{h}_direct.json"), "w"))
        summary["archs"].append({
            "latent": k, "hidden": h, "ratio": r,
            "cppn": {"err1": rec["err1"], "errC": rec["errC"]},
            "direct": {"err1": recd["err1"], "errC": recd["errC"]},
            "winner": "cppn" if rec["errC"] <= recd["errC"] else "direct",
        })
        print(f"{name} k={k} h={h}: cppn errC={rec['errC']:.2e} direct errC={recd['errC']:.2e} -> {summary['archs'][-1]['winner']}", flush=True)
    json.dump(summary, open(os.path.join(RESULTS, f"summary_{name}.json"), "w"), indent=1)
    return summary


def main():
    worlds = sys.argv[1:] or WORLDS
    all_sum = {}
    for w in worlds:
        if not os.path.exists(os.path.join(DATA, f"layout_{w}.json")):
            print("skip", w, "(no layout)")
            continue
        all_sum[w] = run_world(w)
    json.dump(all_sum, open(os.path.join(RESULTS, "summary.json"), "w"), indent=1)
    # global best per world: highest ratio with errC below threshold
    for w, s in all_sum.items():
        ok = [a for a in s["archs"] if a[a["winner"]]["errC"] < 1e-4]
        best = max(ok or s["archs"], key=lambda a: a["ratio"])
        print(f"BEST {w}: latent={best['latent']} hidden={best['hidden']} ratio={best['ratio']:.0f}x "
              f"errC={best[best['winner']]['errC']:.2e} via {best['winner']}")


if __name__ == "__main__":
    main()
