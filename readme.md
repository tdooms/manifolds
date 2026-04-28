# Bilinear Autoencoders

Official repository for [finding manifolds with bilinear autoencoders](https://openreview.net/pdf?id=ybJXIh4vcF).

## Quickstart

```bash
uv sync --extra dev
uv run extract                                   # base model → activation cache
uv run train  autoencoder.kind=mixed             # cache → AE weights
uv run render autoencoder.kind=mixed             # cache + AE → per-composite manifold data
cd frontend && npm install && npm run dev        # dashboard at http://localhost:4321
```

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

Five `uv run` entrypoints. All Hydra-driven from a single config tree at [src/cli/conf/train.yaml](src/cli/conf/train.yaml); paths are derived, never typed by hand.

| Command | Reads | Writes |
|---|---|---|
| `uv run extract` | streamed HF dataset | `_activations/...` |
| `uv run train`   | `_activations/...`  | `_weights/...`     |
| `uv run render`  | `_activations/...` + `_weights/...` | `artifacts/manifolds/...` |
| `uv run plot`    | `src/figures/`      | `artifacts/figures/` |
| `uv run refine`  | (any source file)   | `artifacts/review/<file>.json` (iterative claude-subagent code-taste loop) |

A fresh clone with no data needs only `uv sync --extra dev` + the four pipeline commands to reproduce every artefact end-to-end.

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
