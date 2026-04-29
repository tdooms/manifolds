# Bilinear Autoencoders

Official repository for [finding manifolds with bilinear autoencoders](https://openreview.net/pdf?id=ybJXIh4vcF).

## Quickstart

```bash
uv sync --extra dev
uv run extract                                                                 # base model → activation cache
uv run train activations=_activations/qwen3.5-0.8b-l18-mlp autoencoder.kind=mixed   # cache → AE weights
uv run render autoencoder.kind=mixed                                           # cache + AE → per-composite manifold data
cd frontend && npm install && npm run dev                                      # dashboard at http://localhost:4321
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
| `uv run render` | `_activations/...` + `_weights/...` | `artifacts/manifolds/...` | (uses `train.yaml`) |
| `uv run prepare <fig>` | `_weights/...`, `_activations/...` | `artifacts/figures/cache/<fig>/` (the data bottleneck) | — |
| `uv run plot <fig>` | `artifacts/figures/cache/<fig>/` | `artifacts/figures/{pdf,png}/<fig>.{pdf,png}` | — |
| `uv run refine` | (any source file) | `artifacts/review/<file>.json` (iterative claude-subagent code-taste loop) | — |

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
cd frontend && npm install && npm run dev          # http://localhost:4321
node test/test_feather.mjs                         # data-contract test
```

## Paper experiments

All on `kind=mixed` (production) at Qwen3.5-0.8B layer 18 unless overridden. Each run targets ~15 min at `steps=1024, batch_size=64` (so a 6-run sweep is ~1.5 hr).

**Hoyer sweep** — replaces paper Figure 6 / 7 mixed columns:

```bash
uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=mixed autoencoder.expansion=16 autoencoder.bottleneck=8 \
  autoencoder.hoyer=0,0.03,0.1,0.3,1,3 \
  sparsifier.nnz=0.001 steps=1024 'autoencoder.tags=[hsweep]' project=bae
```

**Architecture sweep** — bottleneck × expansion. x32/b8 OOMs on a 16 GB 4080, so vary the two dimensions separately. The two arms get distinct tags so the shared `(x=16, b=8)` cell doesn't trigger the no-overwrite assert:

```bash
# Vary expansion at b=8 — saves to ...-esweep
uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=mixed autoencoder.bottleneck=8 \
  autoencoder.expansion=8,16,24 \
  autoencoder.hoyer=0.3 sparsifier.nnz=0.001 steps=1024 \
  'autoencoder.tags=[esweep]' project=bae

# Vary bottleneck at x=16 — saves to ...-bsweep
uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=mixed autoencoder.expansion=16 \
  autoencoder.bottleneck=2,4,8,16 \
  autoencoder.hoyer=0.3 sparsifier.nnz=0.001 steps=1024 \
  'autoencoder.tags=[bsweep]' project=bae
```

**Layer sweep** — live mode, no disk caches (caching every layer at the same `1024 × 64 × 256` budget would be 24 × ~32 GB ≈ 768 GB; live mode trades that disk for an extra LLM forward per training step):

```bash
uv run train --multirun \
  hook_layer=2,6,10,14,18,22 \
  autoencoder.kind=mixed autoencoder.expansion=16 autoencoder.bottleneck=8 \
  autoencoder.hoyer=0.3 sparsifier.nnz=0.001 steps=1024 \
  'autoencoder.tags=[lsweep]' project=bae
```

No `activations=` → live mode. ~22 min × 6 layers ≈ 2.2 hr (LLM forward adds ~50% per step).

**Seed sweep** — same hparams, different seeds, to measure cross-run reconstruction similarity (matches paper §4.3 Frobenius-similarity story for `mixed`). Distinct `tags=[s{N}]` per run prevents save-folder collision (`Config.name` doesn't include `seed`):

```bash
uv run train --multirun \
  activations=_activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=mixed autoencoder.expansion=16 autoencoder.bottleneck=8 \
  autoencoder.hoyer=0.3 sparsifier.nnz=0.001 steps=1024 \
  seed=0,1,2 'autoencoder.tags=[s${seed}]' project=bae
```

3 × ~15 min ≈ 45 min. Saves to `mixed-v2-l18-x16-b8-h3e-1-s0`, `…-s1`, `…-s2`.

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

## Repository layout

```text
src/
  autoencoders/
    base.py            Config + Autoencoder ABC + save/load + canonicalize
    paths.py           canonical artifact paths
    v2/                production AEs (mixed, vanilla, combined, ordered, topk)
    utils/             cache, sparsifier, density / tiled bilinear products, hooks
  analysis/manifold.py per-composite eigvec projections + intensity + h
  cli/                 train, extract, render, plot, refine entrypoints
  figures/             paper figure modules
frontend/              Astro + Svelte dashboard
tests/                 pytest (61 tests covering invariants, conservation, gauge, schedule, ...)
artifacts/             figures, manifolds, reports — gitignored except reports
```
