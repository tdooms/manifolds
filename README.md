# Bilinear Autoencoders

Reference implementation accompanying the bilinear-autoencoder paper (anonymous NeurIPS submission).

## Quickstart

```bash
uv sync --extra dev
uv run extract                                                                 # base model → activation cache
uv run train activations=_activations/qwen3.5-0.8b-l18-mlp autoencoder.kind=composite  # cache → AE weights
uv run dashboard _weights/qwen3.5-0.8b/<name>                                  # cache + AE → per-composite manifold data
cd frontend && npm install && npm run dev                                      # http://localhost:5173
```

`uv run train` without `activations=` runs in **live mode**: activations stream from the base model on-the-fly via `LiveCache`, no disk usage, ~1.5× wall-time per step. Useful for layer sweeps where caching every layer would be wasteful.

A trained AE loads with:

```python
from autoencoders import Autoencoder

ae = Autoencoder.load(
    "Qwen/Qwen3.5-0.8B", "composite",
    layer=18, d_model=1024, d_hidden=16384, d_latent=8192, hoyer=0.3,
    tags=("hsweep",),
)
# Or load any checkpoint folder directly (works for production/...):
ae = Autoencoder.from_path("_weights/qwen3.5-0.8b/production/composite-l18-x16-b8-h3e-1")
```

## Pipeline

```text
extract  ─►  _activations/<base>-l<NN>-<target>/   (token-flat cache + sequences + manifest)
train    ─►  _weights/<base>/<config.name>/        (config.json + model.safetensors)
render   ─►  artifacts/manifolds/<base>/<config.name>/   (per-composite feather + json)
```

Seven `uv run` entrypoints (`extract`, `train`, `dashboard`, `figure`, `cluster`, `record`, `refine`). Hydra-driven; `train.yaml` is the shared config, `extract.yaml` inherits.

| Command | Reads | Writes | Config |
| --- | --- | --- | --- |
| `uv run extract` | streamed HF dataset | `_activations/...` | [`extract.yaml`](src/cli/conf/extract.yaml) |
| `uv run train` | `_activations/...` (cache) **or** base model (live) | `_weights/...` | [`train.yaml`](src/cli/conf/train.yaml) |
| `uv run dashboard <weights>` | `_activations/...` + `_weights/...` | `artifacts/manifolds/...` | — |
| `uv run cluster <id>` | active dump (`artifacts/manifolds/...`) | `artifacts/manifolds/.../latent_NNNNN.cluster.json` + `clusters.json` | — |
| `uv run figure prepare <fig>` | `_weights/...`, `_activations/...` | `artifacts/figures/cache/<fig>/` (the data bottleneck) | — |
| `uv run figure plot <fig>` | `artifacts/figures/cache/<fig>/` | `artifacts/figures/{pdf,png}/<fig>.{pdf,png}` | — |
| `uv run figure all <fig>` | (both above) | (both above) | — |
| `uv run record <id>` | active dump | `artifacts/videos/composite_NNNNN.{mp4,gif}` | — |
| `uv run refine <file>...` | (any source file) | `artifacts/review/<file>.json` (iterative claude-subagent code-taste loop) | — |

`prepare` and `plot` are split by a strict data bottleneck: `prepare` is the only step that touches the GPU and produces the cached `compute()` output, `plot` is pure-render and reproduces the same figure from cache alone. Re-rendering after a render-only edit (palette, layout) is GPU-free; only math changes that affect `compute()` need a re-`prepare`.

Both `extract` and `train` are **fail-fast** about state:

- `extract` refuses to write into a directory that already has a `manifest.json`. Delete the directory to start fresh.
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

Bias-free, ``(n, d_model)`` flat input. Bilinear forward `f = (Lx) ⊙ (Rx)`; loss is per-token NMSE — bilinear AEs against `xxᵀ` (`/ ‖x‖⁴`), TopK against `x` (`/ ‖x‖²`). Both land in `[0, 1]`.

| Kind | Class | Has `D`? | Sparsifier | Notes |
| --- | --- | --- | --- | --- |
| `atomic` | `Primitive` | no | n/a | bilinear product is the latent |
| `composite` | `Composite` | yes | on (`nnz=0.001`) | masked `D` at train time |
| `quadratic` | `Quadratic(Composite)` | yes | off | subclass overrides `sparsify → []`; save name omits `-b{bot}-` |
| `topk` | `TopK` | no | n/a | top-k inside encoder; baseline SAE |
| `composite-weighted` | `CompositeWeighted(Composite)` (retired, load-only) | yes | — | — |

Each class implements `encode(x) → latent` + `reconstruction(latent, x) → (recon_sq, cross, target)`. The parent owns the loss assembly and Hoyer regularizer; the triple unifies bilinear (target = ‖x‖⁴) with vector-recon TopK (target = ‖x‖²) under a single `loss_fn`.

`Quadratic` is a real subclass of `Composite`, not an alias — overriding `sparsify` (returns `[]`, so the Sparsifier sees nothing) and `format_name` (drops the `-b{bot}-` segment). Subclassing keeps the kind-specific behaviour in the language, not in `if config.kind == ...` branches scattered across the codebase.

## Analysis

[`Manifold`](src/analysis/manifold.py) eigendecomposes each composite's symmetric form `B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2` and projects each token onto the top-3 eigvecs (3D scatter), colored by `xᵀ|B_k|x ≥ 0` (the PSD operator-absolute, no cancellation). `manifold.dump(...)` writes one feather + json pair per composite that the dashboard consumes directly.

`canonicalize()` is a pure gauge fix: `‖L_j‖ = ‖R_j‖ = 1` and `⟨L_j, R_j⟩ ≥ 0`, with the absorbed scale moved into `D`. Forward, loss, and `B_k` are invariant. Run before rendering so the displayed signs and magnitudes are canonical.

## Dashboard

Static site under [frontend/](frontend/) — SvelteKit + Tailwind / DaisyUI + Three.js (3D scatter) + ECharts + Apache Arrow. Reads `artifacts/manifolds/<base>/<name>/`; the active AE is set in [frontend/src/lib/manifest.json](frontend/src/lib/manifest.json) (written by `uv run dashboard <weights> --repoint`).

```bash
cd frontend && npm install && npm run dev          # http://localhost:5173
```

```bash
cd frontend && npm run build                       # static site → frontend/dist/
```

### Curation pipeline

`uv run dashboard <weights> --describe` runs one batched Claude call per ~80 latents in parallel, labelling every alive latent into `curated.json` (`{labels: {id: label}}`). Incremental: re-running only re-labels missing IDs, so threshold/schema changes only pay for newcomers.

`uv run cluster <id>` does deep autointerp on a single latent. KMeans on the (x, y, z) projection (`k=6`, `random_state=0`), per-cluster firing-token frequency stats + top-|h| contexts, one Claude call labels each cluster. Writes `latent_NNNNN.cluster.json` next to the per-latent feather and rebuilds `clusters.json` (the index of clustered latents that drives the landing-page sidebar). Re-run for any latent you want to dig into.

## Paper experiments

All at Qwen3.5-0.8B unless noted, `steps=1024`, `data.batch_size=32`, default `penalty=0.1` and `nnz=0.001` from the yaml. Each 1024-step run is ~15 min on a 4080. **Always train via Hydra (multirun where possible)** and pass `project=bae` so the run logs to wandb. Don't write ad-hoc shell scripts; the bash loops below exist purely because Hydra interpolation can't zero-pad `${layer}` into the activations path.

### Activation caches

```bash
for L in 0 2 4 6 8 10 12 14 16 18 20 22; do uv run extract layer=$L; done
```

Each cache holds `1024 × 32 × 256 ≈ 8 M` tokens — exactly enough for one 1024-step training run. Pre-harvested for every layer used downstream.

### Layer sweep — `figures/layers.py` ([src/figures/layers.py](src/figures/layers.py))

Four kinds × 12 layers, NMSE per layer. Outer bash for `layer`, inner Hydra `--multirun` over kinds:

```bash
for L in 0 2 4 6 8 10 12 14 16 18 20 22; do
  PAD=$(printf "%02d" $L)
  uv run train --multirun \
    layer=$L activations=_activations/qwen3.5-0.8b-l${PAD}-mlp \
    autoencoder.kind=composite,atomic,quadratic \
    autoencoder.d_hidden=16384 autoencoder.d_latent=8192 autoencoder.hoyer=0.3 \
    'autoencoder.tags=[lsweep]' project=bae promote=true
done

# topk SAE baseline — separate multirun because it ignores d_hidden/hoyer and needs k
for L in 0 2 4 6 8 10 12 14 16 18 20 22; do
  PAD=$(printf "%02d" $L)
  uv run train layer=$L activations=_activations/qwen3.5-0.8b-l${PAD}-mlp \
    autoencoder.kind=topk autoencoder.d_latent=8192 autoencoder.k=32 autoencoder.hoyer=0 \
    'autoencoder.tags=[lsweep]' project=bae promote=true
done
```

Saves to `<kind>-l<NN>-x16-b8-h3e-1-lsweep` (Composite) / `atomic-l<NN>-x8-h3e-1-lsweep` / `topk-l<NN>-x8-k32-h0-lsweep` and mirrors to `production/`.

### Pareto + similarity figures ([src/figures/pareto.py](src/figures/pareto.py), [src/figures/similarity.py](src/figures/similarity.py))

α-sweep at layer 18: `composite` at 2× expansion, `quadratic` and `atomic` at 1× expansion, all 11 hoyer values:

```bash
uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=composite autoencoder.d_hidden=16384 autoencoder.d_latent=8192 \
  autoencoder.hoyer=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 \
  'autoencoder.tags=[hsweep2x]' project=bae promote=true

uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=quadratic autoencoder.d_hidden=16384 autoencoder.d_latent=8192 \
  autoencoder.hoyer=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 \
  'autoencoder.tags=[hsweep]' project=bae promote=true

uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=atomic autoencoder.d_latent=16384 \
  autoencoder.hoyer=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 \
  'autoencoder.tags=[hsweep]' project=bae promote=true
```

Granularity matches `HOYERS = (0.0, 0.1, …, 1.0)` in [src/figures/theme.py](src/figures/theme.py).

### Render

```bash
uv run figure all layers          # GPU; eval on cached layer-batches
uv run figure all pareto          # GPU
uv run figure all similarity      # GPU; pairwise B_k Frobenius
uv run figure all feature         # CPU; reads an existing manifold dump
```

`prepare` is the only step that touches the GPU; `plot` reads the figure cache and is GPU-free. Re-rendering after a palette / layout edit doesn't need a re-`prepare`.

**Approximate budget**: pre-harvest ~5.5 hr + layer sweep ~12 hr + α-sweep (3 kinds × 11 = 33 runs) ~8 hr ≈ **25 hr** end-to-end.

## Privileged weights

`_weights/<base>/<config-name>/` is the canonical save path — re-running the same config will overwrite it (now blocked by an assert in `train.py` to prevent accidental loss). Checkpoints worth preserving across re-runs are copied under `_weights/<base>/production/` as an immutable archive. `Autoencoder.load(...)` keeps working because the canonical path is left in place; `production/` is the "don't lose this" snapshot.

Currently archived:

| Path | Run | MSE | Notes |
| --- | --- | --- | --- |
| `_weights/qwen3.5-0.8b/production/composite-l18-x16-b8-h3e-1/` | 8192 steps × batch=64, hoyer=0.3, nnz=0.001 | 0.352 | Production baseline. |

Long-form run with the closed-form decorrelation penalty:

```bash
uv run train \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=composite \
  autoencoder.d_hidden=16384 autoencoder.d_latent=8192 \
  autoencoder.hoyer=0.3 autoencoder.penalty=0.1 \
  sparsifier.nnz=0.001 \
  data.batch_size=64 steps=8192 \
  project=bae promote=true
```

ETA ~2:15 hr on a 4080.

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
    composite.py       Composite (kind="composite") + Quadratic(Composite) (kind="quadratic")
    primitive.py       Primitive (kind="atomic")
    topk.py            TopK SAE baseline
    experimental/      retired kinds — load-only fallback (e.g. composite-weighted)
    utils/             cache, sparsifier, hooks
  analysis/manifold.py per-composite eigvec projections + intensity + h
  cli/                 train, extract, dashboard, prepare, plot, refine entrypoints
  figures/             paper figure modules
frontend/              Astro + Svelte dashboard
tests/                 pytest (71 tests covering invariants, conservation, gauge, schedule, ...)
artifacts/             figures, manifolds, reports — gitignored
```

## License

MIT — see [LICENSE](LICENSE).
