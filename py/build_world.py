#!/usr/bin/env python3
"""Merge the three 3D data sources into one world graph per source + a combined market view.

Sources:
  1. crosswalk queues/tasks graph (exported from crosswalk tasks list + needs_person)
  2. seismic architecture component graph (data/seismic_arch.json)
  3. live market snapshot (data/market_snapshot.json from crosswalk-bridge /situation)

Output: data/world_<name>.json  with nodes [{id,kind,label,feat:[...]}], edges [[a,b,rel]]
Node feature vector (fixed width 8): one-hot kind (7) + normalized degree.
Market nodes get an extra numeric slot folded into degree-normalized slot 8 for spreads.
"""
import json, math, os, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")

KINDS = ["crosswalk", "task", "agent", "market", "macro", "spread", "component"]


def load(path):
    with open(path) as f:
        return json.load(f)


def degree_map(nodes, edges):
    deg = {n[0]: 0 for n in nodes}
    for a, b, _ in edges:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    return deg


def finalize(name, nodes, edges, note=""):
    deg = degree_map(nodes, edges)
    maxdeg = max(deg.values()) or 1
    out_nodes = []
    for n in nodes:
        nid, kind, label = n[0], n[1], n[2]
        feat = [0.0] * 8
        if kind in KINDS:
            feat[KINDS.index(kind)] = 1.0
        feat[7] = deg.get(nid, 0) / maxdeg
        out_nodes.append({"id": nid, "kind": kind, "label": label, "feat": feat})
    world = {"name": name, "note": note, "nodes": out_nodes,
             "edges": [[a, b, rel] for a, b, rel in edges],
             "counts": {"nodes": len(out_nodes), "edges": len(edges)}}
    with open(os.path.join(DATA, f"world_{name}.json"), "w") as f:
        json.dump(world, f)
    print(f"world_{name}.json: {len(out_nodes)} nodes, {len(edges)} edges")
    return world


def build_queues():
    g = load(os.path.join(DATA, "queues_graph.json"))
    return finalize("queues", g["nodes"], g["edges"],
                    "Open crosswalk task queues graph, exported 2026-12-11 (90 open tasks, 15 owner decisions).")


def build_seismic():
    g = load(os.path.join(DATA, "seismic_arch.json"))
    # seismic file uses 3-col nodes too; normalize
    nodes = [[n[0], n[1], n[2]] for n in g["nodes"]]
    edges = [[e[0], e[1], e[2]] for e in g["edges"]]
    # add task nodes referenced in edges that are missing
    have = {n[0] for n in nodes}
    extra = []
    for a, b, _ in edges:
        for nid in (a, b):
            if nid not in have:
                kind = "task" if nid.startswith("task:") else "agent"
                extra.append([nid, kind, nid])
                have.add(nid)
    nodes += extra
    return finalize("seismic", nodes, edges, g.get("note", ""))


def build_market():
    snap = load(os.path.join(DATA, "market_snapshot.json"))
    nodes, edges = [], []
    macro = snap.get("macro", {})
    nodes.append(["market:macro", "macro", f"macro regime={macro.get('regime')} F&G={((macro.get('fearGreed') or {}).get('value'))} etf5d={((macro.get('etfFlows') or {}).get('change5dUsd'))}"])
    nodes.append(["market:etf", "market", f"ETF flows 5d {((macro.get('etfFlows') or {}).get('change5dUsd'))} USD"])
    nodes.append(["market:fg", "market", f"Fear&Greed {((macro.get('fearGreed') or {}).get('value'))}"])
    nodes.append(["market:mc", "market", f"market cap {macro.get('marketCapUsd')}"])
    edges += [["market:macro", "market:etf", "has"], ["market:macro", "market:fg", "has"], ["market:macro", "market:mc", "has"]]
    for s in snap.get("spreads", []):
        nid = "spread:" + str(s.get("slug", "?"))
        nodes.append([nid, "spread", f"{s.get('slug')}: spot={s.get('spot')} min={s.get('min')} ratio={s.get('ratio')}x providers={s.get('providers')}"])
        edges.append(["market:macro", nid, "spread"])
    for a in (snap.get("alerts") or [])[:3]:
        nid = "alert:" + str(a.get("id", a.get("title", "")[:12]))
        nodes.append([nid, "market", "alert: " + str(a.get("title"))[:80]])
        edges.append(["market:macro", nid, "alert"])
    return finalize("market", nodes, edges, f"Live snapshot from crosswalk-bridge /situation at export time.")


if __name__ == "__main__":
    # refresh market snapshot live if reachable
    try:
        with urllib.request.urlopen("https://crosswalk-bridge.invariantx.workers.dev/situation", timeout=15) as r:
            snap = json.load(r)
        with open(os.path.join(DATA, "market_snapshot.json"), "w") as f:
            json.dump(snap, f)
        print("market snapshot refreshed live")
    except Exception as e:
        print("market snapshot refresh failed, using cached:", e)
    build_queues()
    build_seismic()
    build_market()
