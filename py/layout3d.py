#!/usr/bin/env python3
"""JAX force-directed 3D layout for each world graph. Saves data/layout_<name>.json
with node id -> [x,y,z] in a roughly unit-cube-normalized space."""
import json, os
import numpy as np
import jax
import jax.numpy as jnp
from jax import jit

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")


def layout(n_nodes, edges, iters=400, seed=0):
    key = jax.random.PRNGKey(seed)
    pos = jax.random.normal(key, (n_nodes, 3)) * 0.1
    src = jnp.array([e[0] for e in edges], dtype=jnp.int32)
    dst = jnp.array([e[1] for e in edges], dtype=jnp.int32)

    @jit
    def step(pos):
        # repulsion (all pairs, O(n^2) fine for n<200), with epsilon to avoid blow-up
        diff = pos[:, None, :] - pos[None, :, :]
        dist2 = jnp.sum(diff * diff, axis=-1) + 1e-4
        rep = jnp.sum((diff / dist2[..., None] ** 1.5), axis=1) * 0.01
        # attraction along edges, ideal length 1
        d = pos[src] - pos[dst]
        dist = jnp.sqrt(jnp.sum(d * d, axis=-1)) + 1e-4
        attr = jnp.zeros_like(pos).at[src].add(-d * (dist - 1.0)[:, None] * 0.02)
        attr = attr.at[dst].add(d * (dist - 1.0)[:, None] * 0.02)
        # centering
        center = -pos.mean(axis=0, keepdims=True) * 0.01
        f = rep + attr + center
        step_d = jnp.clip(f, -0.05, 0.05)  # bound per-step displacement: stability
        return pos + step_d

    for _ in range(iters):
        pos = step(pos)
    pos = pos - pos.mean(axis=0, keepdims=True)
    scale = jnp.max(jnp.abs(pos))
    return np.asarray(pos / (scale + 1e-9))


def main():
    for name in ("queues", "seismic", "market"):
        p = os.path.join(DATA, f"world_{name}.json")
        if not os.path.exists(p):
            continue
        w = json.load(open(p))
        n = len(w["nodes"])
        edges = [(i, j) for i, a, _ in enumerate([]) for j in []]  # placeholder
        idx = {node["id"]: i for i, node in enumerate(w["nodes"])}
        edges = [(idx[a], idx[b]) for a, b, _ in w["edges"] if a in idx and b in idx]
        pos = layout(n, edges)
        out = {node["id"]: [round(float(x), 6) for x in pos[i]] for i, node in enumerate(w["nodes"])}
        with open(os.path.join(DATA, f"layout_{name}.json"), "w") as f:
            json.dump({"name": name, "positions": out}, f)
        print(f"layout_{name}.json: {n} nodes laid out")


if __name__ == "__main__":
    main()
