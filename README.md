# neat3d

Graphical 3D representation of the crosswalk queues (plus the Seismic architecture
and live CMC/x402 market snapshot), compressed via JAX with HyperNEAT (CPPN -> substrate
autoencoder) and a direct-encoding GA as baseline. Per architecture (latent dim k x
hidden width h x mode) we evolve for the **highest compression ratio at the lowest
error accumulation** (error measured after 1 and after 5 encode/decode cycles),
keeping the Pareto front.

## Layout

- `data/` — `queues_graph.json` (exported from crosswalk), `seismic_arch.json`,
  `market_snapshot.json` (live from `crosswalk-bridge /situation`), then generated
  `world_*.json` and `layout_*.json` (JAX force-directed 3D positions).
- `py/build_world.py` — merges the three sources into world graphs.
- `py/layout3d.py` — JAX force-directed 3D layout.
- `py/compress_neat.py` — the NEAT engine: HyperNEAT CPPN decoded onto a symmetric
  autoencoder substrate `[D,h,k,h,D]`, vectorized population GA with Pareto selection;
  `direct` mode evolves the weights directly. Writes `results/pareto_*.json`,
  `results/embedding_*.json`, `results/summary*.json`.
- `go/cmd/server` — Go server: `/api/worlds`, `/api/world?name=`, `/api/results`,
  `/api/pareto?file=`, `/api/embedding?file=`, plus the Three.js viewer at `/`.
- `web/index.html` — 3D scene (original vs NEAT-reconstructed layout) + Pareto chart.
- `quadlets/` — Podman quadlets (`neat3d-pipeline.container`, `neat3d-web.container`).
- `Containerfile.pipeline`, `go/Containerfile.web` — images for the quadlets.
- `.github/workflows/neat3d.yml` — ephemeral self-hosted runner pipeline.

## Run locally (this Mac)

```sh
cd neat3d
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python jax numpy
.venv/bin/python py/build_world.py && .venv/bin/python py/layout3d.py
.venv/bin/python py/compress_neat.py            # the sweep (CPU JAX)
PATH="/tmp/opencode/elf-runner-work/_go/go/bin:$PATH" go -C go build -o /tmp/neat3d-server ./cmd/server
NEAT3D_ROOT=$PWD /tmp/neat3d-server           # http://localhost:8080
```

## Run via Podman quadlets

```sh
podman build -t localhost/neat3d-pipeline:latest -f Containerfile.pipeline .
podman build -t localhost/neat3d-web:latest -f go/Containerfile.web ./go
mkdir -p ~/.config/containers/systemd && cp quadlets/*.container ~/.config/containers/systemd/
systemctl --user daemon-reload
systemctl --user start neat3d-pipeline.service   # writes results/
systemctl --user start neat3d-web.service        # http://localhost:8080
```

## Run on Kaggle

`kaggle/` holds a self-contained notebook version of the sweep, executed through a
Kaggle notebook session (see the board post for the session id/output).
