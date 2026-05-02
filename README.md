# Bilinear Autoencoders

Official repository for [finding manifolds with bilinear autoencoders](https://openreview.net/pdf?id=ybJXIh4vcF).

## Quickstart

```bash
uv sync --extra dev
uv run extract                                                                 # base model → activation cache
uv run train activations=_activations/qwen3.5-0.8b-l18-mlp autoencoder.kind=mixed   # cache → AE weights
uv run dashboard _weights/qwen3.5-0.8b/<name>                                  # cache + AE → per-composite manifold data
cd frontend && npm install && npm run dev                                      # http://localhost:5173
```

`uv run train` without `activations=` runs in **live mode**: activations stream from the base model on-the-fly via `LiveCache`, no disk usage, ~1.5× wall-time per step. Useful for layer sweeps where caching every layer would be wasteful.

A trained AE loads with:

```python
from autoencoders import Autoencoder
ae = Autoencoder.load(
    "Qwen/Qwen3.5-0.8B", "mixed",
    layer=18, expansion=16, bottleneck=8, hoyer=0.3,
    tags=("nocenter", "sharp"),
)
```

## Pipeline

```text
extract  ─►  _activations/<base>-l<NN>-<target>/   (token-flat cache + sequences + manifest)
train    ─►  _weights/<base>/<config.name>/        (config.json + model.safetensors)
render   ─►  artifacts/manifolds/<base>/<config.name>/   (per-composite feather + json)
```

Five `uv run` entrypoints. Hydra-driven; `train.yaml` is the shared config, `extract.yaml` inherits and adds the harvest-only `append` flag.

| Command | Reads | Writes | Config |
| --- | --- | --- | --- |
| `uv run extract` | streamed HF dataset | `_activations/...` | [`extract.yaml`](src/cli/conf/extract.yaml) |
| `uv run train` | `_activations/...` (cache) **or** base model (live) | `_weights/...` | [`train.yaml`](src/cli/conf/train.yaml) |
| `uv run dashboard <weights>` | `_activations/...` + `_weights/...` | `artifacts/manifolds/...` | — |
| `uv run prepare <fig>` | `_weights/...`, `_activations/...` | `artifacts/figures/cache/<fig>/` (the data bottleneck) | — |
| `uv run plot <fig>` | `artifacts/figures/cache/<fig>/` | `artifacts/figures/{pdf,png}/<fig>.{pdf,png}` | — |
| `uv run refine <file>...` | (any source file) | `artifacts/review/<file>.json` (iterative claude-subagent code-taste loop) | — |

`prepare` and `plot` are split by a strict data bottleneck: `prepare` is the only step that touches the GPU and produces the cached `compute()` output, `plot` is pure-render and reproduces the same figure from cache alone. Re-rendering after a render-only edit (palette, layout) is GPU-free; only math changes that affect `compute()` need a re-`prepare`.

Both `extract` and `train` are **fail-fast** about state:

- `extract` refuses to write into a directory that already has a `manifest.json`. Pass `append=true` to extend.
- `train activations=<path>` validates the cache's manifest against `model_name`, `hook_layer`, `hook_target`, `data.name`, `data.subset`, `data.sequence_length` — any mismatch crashes immediately. `train` without `activations=` enters live mode (no validation needed; the live source IS the source of truth).

A fresh clone with no data needs only `uv sync --extra dev` + the four pipeline commands to reproduce every artefact end-to-end. Live mode reduces this to three commands (`extract` skipped).

## Cache layout

The cache is **token-flat** with full provenance.

```text
_activations/<base>-l<NN>-<target>/
    manifest.json              model_name, hook_target, seed, total_tokens, ...
    sequences.safetensors      (n_seqs, sequence_length) int32 — source token IDs
    shard_NNNN.safetensors     parallel columns acts (n, d_model), seq_idx (n,), pos (n,)
```

Each shard holds activations after BOS + padding are dropped. The shuffle buffer (~1 GB, 50 % per-flush) mixes tokens from a wide source-time window so downstream batches are well-distributed without per-step shuffling. Conservation is exact: every input token appears in exactly one shard, and `(seq_idx, pos)` indexes back into `sequences.safetensors` for the source row + column. Combined with `manifest['seed']`, every activation is reproducibly retraceable.

Reads:

```python
cache = Cache(path, batch_size=B)
for acts, seq_idx, pos in cache:
    ...
seqs = cache.sequences         # lazy-loaded once
token_id = seqs[seq_idx[0], pos[0]]
```

## Autoencoders

`v2` is canonical — bias-free, ``(n, d_model)`` flat input. Forward is the bare bilinear product `f = (Lx) ⊙ (Rx)`; loss is the per-token cosine-sim distance against `xxᵀ` divided by `‖x‖⁴`, in `[0, 1]`.

| Kind | Has `D`? | Hoyer measured on |
|---|---|---|
| `vanilla`  | no  | features `f` |
| `ordered`  | no  | features `f`, `htail`-weighted |
| `mixed`    | yes | composites `h = D · f` (with translation-invariant offset, mean-of-squares aggregation) |
| `combined` | yes | composites `h` |
| `topk`     | (no D) | top-k selection inside the encoder; baseline SAE |

`mixed` is the production AE. Each variant lives in [src/autoencoders/v2/](src/autoencoders/v2/).

## Analysis

[`Manifold`](src/analysis/manifold.py) eigendecomposes each composite's symmetric form `B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2` and projects each token onto the top-3 eigvecs (3D scatter), colored by `xᵀ|B_k|x ≥ 0` (the PSD operator-absolute, no cancellation). `manifold.dump(...)` writes one feather + json pair per composite that the dashboard consumes directly.

`canonicalize()` is a pure gauge fix: `‖L_j‖ = ‖R_j‖ = 1` and `⟨L_j, R_j⟩ ≥ 0`, with the absorbed scale moved into `D`. Forward, loss, and `B_k` are invariant. Run before rendering so the displayed signs and magnitudes are canonical.

## Dashboard

Static site under [frontend/](frontend/) — Astro + Svelte + Tailwind / DaisyUI + Three.js (3D scatter) + ECharts + Apache Arrow. Reads `artifacts/manifolds/<base>/<name>/`; the active AE is set in [frontend/src/lib/data.js](frontend/src/lib/data.js).

```bash
cd frontend && npm install && npm run dev          # http://localhost:5173
```

Deploy via `bin/deploy.sh` (one-shot push of the active AE to R2 + Cloudflare Pages).
Required env / config: `rclone` configured with an `r2:` remote, `wrangler` authenticated,
`R2_BUCKET` / `R2_PUBLIC_HASH` / `PAGES_PROJECT` / `PAGES_URL` set at the top of the script.

## Paper experiments

All at Qwen3.5-0.8B unless noted, `steps=1024`, `data.batch_size=32`, default `penalty=0.1` and `nnz=0.001` from the yaml. Each 1024-step run is ~15 min on a 4080.

### Sweeps figure

The two-panel figure rendered by [src/figures/sweeps.py](src/figures/sweeps.py) needs three things:

1. Per-layer activation caches (only layer 18 currently exists).
2. Layer-sweep checkpoints — 3 kinds × 12 layers.
3. Hoyer-sweep checkpoints — 2 kinds × 11 hoyer values at layer 18.

The figure currently renders mock data; falls back to `LAYER_MOCK` / `HOYER_MOCK` per cell when a checkpoint or cache is missing.

#### Step 1 — pre-harvest activation caches (~5.5 hr, ~16 GB each)

```bash
for L in 0 2 4 6 8 10 12 14 16 20 22; do uv run extract layer=$L; done
```

Each cache holds `1024 × 32 × 256 ≈ 8 M` tokens — exactly enough for one 1024-step training run. Layer 18 already exists at `_activations/qwen3.5-0.8b-l18-mlp/`.

#### Step 2 — layer sweep (3 kinds × 12 layers = 36 runs; `promote=true` auto-archives each)

The `activations=` path varies per layer, so the outer loop is bash and the inner sweep is hydra `--multirun` on `kind`:

```bash
for L in 0 2 4 6 8 10 12 14 16 18 20 22; do
  PAD=$(printf "%02d" $L)
  uv run train --multirun \
    layer=$L activations=_activations/qwen3.5-0.8b-l${PAD}-mlp \
    autoencoder.kind=mixed,vanilla,topk \
    autoencoder.expansion=16 autoencoder.bottleneck=8 autoencoder.hoyer=0.3 autoencoder.k=64 \
    'autoencoder.tags=[lsweep]' project=bae promote=true
done
```

`vanilla` and `topk` ignore the params they don't need (`bottleneck` / `k` / `hoyer` respectively); each kind saves to `<kind>-v2-l<NN>-...-lsweep` and mirrors to `_weights/qwen3.5-0.8b/production/`.

#### Step 3 — hoyer sweep at layer 18 (2 kinds × 11 hoyers = 22 runs, ~5.5 hr; auto-promoted)

```bash
# Mixed
uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=mixed autoencoder.expansion=16 autoencoder.bottleneck=8 \
  autoencoder.hoyer=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 \
  'autoencoder.tags=[hsweep]' project=bae promote=true

# Vanilla
uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=vanilla autoencoder.expansion=16 \
  autoencoder.hoyer=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 \
  'autoencoder.tags=[hsweep]' project=bae promote=true
```

Granularity matches `HOYERS = (0.0, 0.1, …, 1.0)` in [src/figures/sweeps.py](src/figures/sweeps.py).

#### Step 4 — render

```bash
uv run prepare sweeps && uv run plot sweeps   # rebuild the figure cache, then render
```

**Total budget**: pre-harvest ~5.5 hr + layer sweep ~9 hr + hoyer sweep ~5.5 hr ≈ **20 hr**.

#### Conflict cleanup before launching

The pre-penalty `*-hsweep` and `*-bsweep` checkpoints are still in `_weights/qwen3.5-0.8b/`. With the new naming (penalty no longer in path), the new sweeps would land on the same paths — `train.py`'s no-overwrite assert blocks. Move them aside first:

```bash
mkdir -p _weights/qwen3.5-0.8b/old
mv _weights/qwen3.5-0.8b/mixed-v2-l18-*-{bsweep,esweep,hsweep} \
   _weights/qwen3.5-0.8b/mixed-v2-l18-x16-b8-h3e-1-s{0,1,2} \
   _weights/qwen3.5-0.8b/old/ 2>/dev/null || true
```

### Other sweeps (deferred)

- **Architecture sweep** (`esweep` / `bsweep`) — paused; sweeps figure doesn't need it. Old commands at git history.
- **Seed sweep** (`s0` / `s1` / `s2`) — paused until sweeps figure is locked.

## Privileged weights

`_weights/<base>/<config-name>/` is the canonical save path — re-running the same config will overwrite it (now blocked by an assert in `train.py` to prevent accidental loss). Checkpoints worth preserving across re-runs are copied under `_weights/<base>/production/` as an immutable archive. `Autoencoder.load(...)` keeps working because the canonical path is left in place; `production/` is the "don't lose this" snapshot.

Currently archived:

| Path | Run | MSE | Notes |
| --- | --- | --- | --- |
| `_weights/qwen3.5-0.8b/production/mixed-v2-l18-x16-b8-h3e-1/` | 8192 steps × batch=64, hoyer=0.3, nnz=0.001 | 0.352 | Pre-penalty production baseline. |

The new long-form run with the closed-form decorrelation penalty (see [artifacts/reports/twins.md](artifacts/reports/twins.md)) — drop-in for the production checkpoint above, ready to launch:

```bash
uv run train \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=mixed \
  autoencoder.expansion=16 autoencoder.bottleneck=8 \
  autoencoder.hoyer=0.3 autoencoder.penalty=0.1 \
  sparsifier.nnz=0.001 \
  data.batch_size=64 steps=8192 \
  project=bae promote=true
```

Saves to `_weights/qwen3.5-0.8b/mixed-v2-l18-x16-b8-h3e-1-p1e-1/` and copies to `production/` on completion. ETA ~2:15 hr on a 4080.

To promote any other checkpoint manually:

```bash
cp -r _weights/<base>/<config-name> _weights/<base>/production/
```

## Conventions

- **Token-flat is the universal interface.** Cache shards, AE forward, AE loss all operate on `(n, d_model)`. No reshapes, no attention masks past extraction. Higher-rank inputs to `forward`/`loss_fn` raise.
- **Provenance is canonical.** `(seq_idx, pos)` pairs are the primary key for any token; vocab IDs and decoded text are derived at presentation time.
- **Manifest = "complete" sentinel.** `manifest.json` is written last; partial extracts leave shards but no manifest, so reruns start fresh instead of silently no-op'ing.
- **Loss is per-token cosine-sim distance** against the pure quadratic `xxᵀ`: `error = ‖recon − xxᵀ‖² / ‖x‖⁴`, mean over tokens, in `[0, 1]` (after a `clamp_min` on the divisor).
- **Manifold colour is non-negative.** Uses `|B| = V diag(|λ|) Vᵀ` so interfering eigvecs never cancel.
- **No CWD-relative artifacts.** `WEIGHTS` / `ACTIVATIONS` / `MANIFOLDS` are anchored to the repo root; commands work from any subdir.
- **`workspace/transient/`** holds one-off scripts. Anything repeated belongs in [src/cli/](src/cli/) as a `uv run` command.
- **`artifacts/figures/transient/`** holds throw-away PNGs from those scripts. If a plot proves worth keeping, promote it to a `src/figures/<name>.py` module so it joins the canonical `artifacts/figures/{pdf,png}/` outputs and is regenerable from cached `compute()`.

## Repository layout

```text
src/
  autoencoders/
    base.py            Config + Autoencoder ABC + save/load + canonicalize
    paths.py           canonical artifact paths
    v2/                production AEs (mixed, vanilla, combined, ordered, topk)
    utils/             cache, sparsifier, density / tiled bilinear products, hooks
  analysis/manifold.py per-composite eigvec projections + intensity + h
  cli/                 train, extract, dashboard, prepare, plot, refine entrypoints
  figures/             paper figure modules
frontend/              Astro + Svelte dashboard
tests/                 pytest (61 tests covering invariants, conservation, gauge, schedule, ...)
artifacts/             figures, manifolds, reports — gitignored except reports
```
