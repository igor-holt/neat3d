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
results/embedding_<world>_<arch>_<mode>.json (whole-cloud latent, weighted-sum representative).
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
RECON_LIMIT = 1.5


def encode_population(weights_pop, x):
    for W in weights_pop[:len(weights_pop) // 2]:
        x = jnp.tanh(jnp.einsum('pd,pdb->pb', x, W))
    return x


def decode_population(weights_pop, latent):
    decoder = weights_pop[len(weights_pop) // 2:]
    for i, W in enumerate(decoder):
        latent = jnp.einsum('pd,pdb->pb', latent, W)
        if i < len(decoder) - 1:
            latent = jnp.tanh(latent)
    return jnp.clip(latent, -RECON_LIMIT, RECON_LIMIT)


def reconstruct_population(weights_pop, X):
    x = X.reshape(-1)[None, :].repeat(weights_pop[0].shape[0], axis=0)
    latent = encode_population(weights_pop, x)
    return latent, decode_population(weights_pop, latent)


def forward(weights, x):
    """One projected reconstruction, consistent with fitness and export."""
    return reconstruct_population([W[None, ...] for W in weights], x)[1][0]


def encode_decode_cycle(weights, X, cycles):
    """Single-individual projected errors after 1..cycles rounds."""
    err1, errC, curve = pop_fitness([W[None, ...] for W in weights], X, cycles)
    return float(err1[0]), float(errC[0]), np.asarray(curve[0]).tolist()


def pop_fitness(weights_pop, X, cycles=CYCLES):
    """MSE against the original cloud after each projected reconstruction."""
    if cycles < 1:
        raise ValueError("cycles must be positive")
    P = weights_pop[0].shape[0]
    x0 = X.reshape(-1)[None, :].repeat(P, axis=0)
    curves = []
    x = x0
    for _ in range(cycles):
        x = decode_population(weights_pop, encode_population(weights_pop, x))
        curves.append(jnp.mean((x - x0) ** 2, axis=1))
    curve = jnp.stack(curves, axis=1)
    return curve[:, 0], curve[:, -1], curve


def export_embedding(weights_pop, X, ids, idx):
    """Use the same population-shaped computation as fitness."""
    latent, recon = reconstruct_population(weights_pop, X)
    return {"ids": ids, "latent": np.asarray(latent[idx]).tolist(),
            "recon": np.asarray(recon[idx]).reshape(-1, 3).tolist(),
            "k": int(latent.shape[1])}


# ---------------- GA with Pareto selection ----------------
def nondominated_fronts(objs):
    """Return successive strict Pareto fronts for finite minimized objectives."""
    objs = np.asarray(objs, dtype=np.float64)
    if objs.ndim != 2 or objs.shape[1] != 2 or not np.isfinite(objs).all():
        raise ValueError("expected finite (population, 2) objectives")
    # dominates[i, j] iff i dominates j; incoming counts sum over i.
    dominates = (np.all(objs[:, None] <= objs[None, :], axis=2)
                 & np.any(objs[:, None] < objs[None, :], axis=2))
    incoming = dominates.sum(axis=0)
    front = np.flatnonzero(incoming == 0)
    fronts = []
    while front.size:
        fronts.append(front)
        incoming[front] = -1  # mark assigned; cannot be selected again
        incoming -= dominates[front].sum(axis=0)
        front = np.flatnonzero(incoming == 0)
    return fronts


def crowding_order(objs, front):
    """Rank unique objective vectors by normalized crowding, then duplicates.

    Equal vectors do not dominate each other. Prefer distinct vectors before
    duplicate copies; break exact remaining ties by original population index.
    Constant axes contribute zero; tied extrema receive identical distances.
    """
    points, inverse = np.unique(objs[front], axis=0, return_inverse=True)
    distance = np.zeros(len(points))
    for m in range(points.shape[1]):
        values, group = np.unique(points[:, m], return_inverse=True)
        if len(values) < 2:
            continue
        contribution = np.full(len(values), np.inf)
        contribution[1:-1] = (values[2:] - values[:-2]) / (values[-1] - values[0])
        distance += contribution[group]
    occurrences = np.zeros(len(points), dtype=int)
    keys = []
    for idx, group in zip(front, inverse):
        keys.append((occurrences[group], -distance[group], int(idx)))
        occurrences[group] += 1
    return np.array([idx for _, _, idx in sorted(keys)], dtype=int)


def pareto_select(objs, P):
    """Select by front rank, unique-vector crowding, then stable index."""
    objs = np.asarray(objs, dtype=np.float64)
    fronts = nondominated_fronts(objs)
    if not 0 <= P <= len(objs):
        raise ValueError("survivor count outside population")
    survivors = []
    for front in fronts:
        survivors.extend(crowding_order(objs, front)[:P - len(survivors)])
        if len(survivors) == P:
            break
    return np.asarray(survivors, dtype=int)


def pareto_result(objs, ratio):
    """First final-population front and positive weighted-sum representative."""
    front = nondominated_fronts(objs)[0]
    idx = min(front, key=lambda i: (float(objs[i, 1]) + 0.5 * float(objs[i, 0]),
                                   float(objs[i, 1]), float(objs[i, 0]), int(i)))
    return int(idx), [[float(ratio), float(a), float(b)] for a, b in objs[front]]


def compare_representatives(cppn, direct):
    """Compare selected representatives by errC, then err1; expose exact ties.

    Keep the legacy winner mode key usable by downstream readers. An exact
    tie on both objectives uses cppn only as a deterministic representative.
    """
    a = (cppn["errC"], cppn["err1"])
    b = (direct["errC"], direct["err1"])
    return ("cppn" if a <= b else "direct"), a[0] == b[0], a == b


def evolve(genome_dim, fitness_fn, key, P=POP, G=GENS, mut_sigma=0.15, elite=4):
    if not 0 < elite <= P - elite or G < 0:
        raise ValueError("require 0 < elite <= P - elite and G >= 0")
    key, k = random.split(key)
    pop = random.normal(k, (P, genome_dim)) * 0.5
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
        r = D / k
        i_best, front = pareto_result(obj, r)
        Ws = decode_substrate(pop, shapes_c, coords)
        embedding = export_embedding(Ws, X, ids, i_best)
        rec = {"world": name, "arch": arch, "mode": "hyperneat-cppn",
               "compression_ratio": r, "err1": float(err1[i_best]), "errC": float(errC[i_best]),
               "pareto": front, "cycles": CYCLES,
               "secs": round(time.time() - t0, 1), "genome_dim": gdim}
        json.dump(rec, open(os.path.join(RESULTS, f"pareto_{name}_{k}_{h}_cppn.json"), "w"))
        json.dump(embedding,
                  open(os.path.join(RESULTS, f"embedding_{name}_{k}_{h}_cppn.json"), "w"))
        # ---- direct mode ----
        key2 = random.PRNGKey(SEED + N + k * 13 + h * 3)
        gdim_d = sum(a * b for a, b in zip(sizes[:-1], sizes[1:]))

        def decode_direct(pop_flat):
            Ws = []
            off = 0
            for a, b in zip(sizes[:-1], sizes[1:]):
                Ws.append((jnp.tanh(pop_flat[:, off:off + a * b]) * jnp.sqrt(1.0 / a) * 2.0).reshape(-1, a, b)); off += a * b
            return Ws

        def fit_direct(pop_flat):
            return pop_fitness(decode_direct(pop_flat), X)[:2]

        t0 = time.time()
        popd, objd = evolve(gdim_d, fit_direct, key2, mut_sigma=0.25)
        err1d, errCd = np.asarray(objd[:, 0]), np.asarray(objd[:, 1])
        j_best, frontd = pareto_result(objd, r)
        embeddingd = export_embedding(decode_direct(popd), X, ids, j_best)
        recd = {"world": name, "arch": arch, "mode": "direct-ga",
                "compression_ratio": r, "err1": float(err1d[j_best]), "errC": float(errCd[j_best]),
                "pareto": frontd, "cycles": CYCLES,
                "secs": round(time.time() - t0, 1), "genome_dim": int(gdim_d)}
        json.dump(recd, open(os.path.join(RESULTS, f"pareto_{name}_{k}_{h}_direct.json"), "w"))
        json.dump(embeddingd, open(os.path.join(RESULTS, f"embedding_{name}_{k}_{h}_direct.json"), "w"))
        winner, errC_tie, objective_tie = compare_representatives(rec, recd)
        summary["archs"].append({
            "latent": k, "hidden": h, "ratio": r,
            "cppn": {"err1": rec["err1"], "errC": rec["errC"]},
            "direct": {"err1": recd["err1"], "errC": recd["errC"]},
            "winner": winner, "errC_tie": errC_tie, "objective_tie": objective_tie,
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
    # Highest ratio among selected representatives meeting the errC threshold.
    for w, s in all_sum.items():
        ok = [a for a in s["archs"] if a[a["winner"]]["errC"] < 1e-4]
        if not ok:
            print(f"NO QUALIFYING {w}: representative errC must be < 1e-4")
            continue
        best = max(ok, key=lambda a: (a["ratio"], -a[a["winner"]]["errC"],
                                      -a[a["winner"]]["err1"]))
        print(f"BEST {w}: latent={best['latent']} hidden={best['hidden']} ratio={best['ratio']:.0f}x "
              f"errC={best[best['winner']]['errC']:.2e} via {best['winner']}")


if __name__ == "__main__":
    main()
