# Bilinear Autoencoders

Official repository for [finding manifolds with bilinear autoencoders](https://openreview.net/pdf?id=ybJXIh4vcF).

## Quickstart

This repo uses [uv](https://docs.astral.sh/uv/). Install it, then:

```bash
uv sync
```

Optional, for the dashboard frontend:

```bash
cd frontend && npm install
```

Once set up, an autoencoder loads as:

```python
from autoencoders import Autoencoder
ae = Autoencoder.load("Qwen/Qwen3.5-0.8B", "mixed", layer=18, expansion=8, bottleneck=8, hoyer=0.3)
```

## Pipeline

Three Hydra-driven CLIs share a single config tree at [src/cli/conf/train.yaml](src/cli/conf/train.yaml). The output paths are derived from the config — never typed by hand.

```bash
uv run extract                                                # base-model forward pass → activation cache
uv run train  autoencoder.kind=mixed sparsifier.nnz=0.001     # cache → autoencoder weights
uv run render autoencoder.kind=mixed                          # cache + AE → per-composite data folder
```

`extract` is a precondition for `train` (caching is mandatory; there is no streaming branch). `render` produces a folder of `.feather` + `.json` files that the frontend consumes — no Python touches the visualisation.

## Canonical paths

Every artefact lives at one well-known location, hardcoded in [src/autoencoders/paths.py](src/autoencoders/paths.py). `<base>` is `cfg.model_name.lower().split("/")[-1]`, e.g. `qwen3.5-0.8b`.

```text
_activations/<base>-l<NN>-<target>/         manifest.json + shard_NNNN.safetensors
_weights/<base>/<ae.config.name>/           config.json + model.safetensors
artifacts/manifolds/<base>/<ae.config.name>/
    index.json                              ranked / random groupings + composite Hoyer scores
    composite_NNNNN.feather                 3D point cloud (x, y, z, intensity, token_id, row, col, token, context)
    composite_NNNNN.json                    eigvals, top-eigvals, feature indices/weights/densities, arrow segments
```

The manifolds folder is the analysis deliverable. The frontend reads it directly.

## Dashboard

Static site, [Svelte](https://svelte.dev) + [Vite](https://vitejs.dev) + [Tailwind v4](https://tailwindcss.com) + [Echarts](https://echarts.apache.org) + [Plotly](https://plotly.com/javascript/) (3D scatter only) + [Apache Arrow](https://arrow.apache.org/docs/js/) (`.feather` reader). Lives in [frontend/](frontend/); fetches from `/data/<base>/<name>/` which is symlinked to `artifacts/manifolds/`.

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

The base model + AE name are hardcoded constants at the top of [src/App.svelte](frontend/src/App.svelte) — edit to point at a different run.

## Organisation

### Autoencoders

`v2` is canonical: bias-free, RMS-normalised input, MSE-as-SSE / `(d_model + 1)²` loss in `[0, 1]`. The four kinds live in [src/autoencoders/v2/](src/autoencoders/v2/):

| Kind | Has `down` (composites)? | Hoyer density measured on |
|---|---|---|
| `vanilla` | no | features `f` |
| `ordered` | no | features `f`, weighted by the htail prefix |
| `mixed` | yes | composites `h = D · f` |
| `combined` | yes | composites `h` |

Architectures with composites measure density on composites — directly sparsifying what the analysis cares about. [src/autoencoders/experimental/](src/autoencoders/experimental/) holds retired alternatives (biased, lifted, baseline, spade, manifold-AE) for quick iterations.

### Cache

[`Cache`](src/autoencoders/utils/cache.py) is a read-only iterable dataclass; [`CacheWriter`](src/autoencoders/utils/cache.py) is the writer. Each shard is mmapped via `safetensors.safe_open`, so iteration only materialises one `(batch, seq, d)` slice at a time. `Cache(path, model_name=…, layer=…, hook_target=…)` validates the manifest on `__iter__` — wrong cache, wrong AE → hard fail.

### Analysis

[`Manifold`](src/analysis/manifold.py) precomputes the eigvec projections / intensity / per-feature Hoyer in one streaming pass over a `Cache`, then exposes:

- `manifold(idx, tokenizer)` → Plotly figure (notebook / quick-look).
- `manifold.dump(directory, tokenizer, composite_ids)` → folder of `.feather` + `.json` per composite, consumed by the dashboard.

### Workspace

[workspace/transient/](workspace/transient/) holds one-off scripts. Anything repeated belongs as a `uv run` entry point under [src/cli/](src/cli/).

### Figures

Reproduce paper figures with `uv run plot <name>`; modules live in [src/figures/](src/figures/).

## Conventions

- Inputs are RMS-normalised in the encoder, so `mean(x²) = 1` and `‖x‖² = d_model`.
- The reconstruction target is the augmented product `X = x_aug ⊗ x_aug` with `x_aug = [1, x]`; the loss divides by `(d_model + 1)²` to land in `[0, 1]`.
- The activation cache stores `(acts, input_ids, attention_mask)`; `CacheWriter` zeroes the BOS-sink at column 0 of every sequence at write time — once.
- Manifold colour uses the density-matrix form `|B| = V diag(|λ|) Vᵀ` so `xᵀ|B|x ≥ 0` — interfering eigvecs never cancel.
