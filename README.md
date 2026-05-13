# Bilinear Autoencoders

General-purpose bilinear-autoencoder toolkit for dimensionality reduction. Works on any `(n_samples, d)` tensor — MNIST images, single-cell gene expression, transformer activations, anything you can fit in memory or stream from disk. The original paper's LM-activation pipeline ships as the canonical worked example; see [artifacts/paper/](artifacts/paper/) for paper-companion recipes.

## Quickstart

```bash
uv sync                                                                            # core install
uv sync --extra examples                                                           # adds scanpy / anndata for tutorial notebooks
```

```python
import torch
from autoencoders import Autoencoder
from autoencoders.training import batches_from, train_loop

x = torch.randn(50_000, 784).cuda()                                                # any (n, d) tensor
ae = Autoencoder.from_config(kind="composite", d_model=784, d_hidden=4096, d_latent=2048, hoyer=0.3).cuda()
train_loop(ae, batches_from(x, batch_size=256), steps=500)
ae.save(pathlib.Path("_weights/my-dataset") / ae.name)                             # caller owns the path
```

Worked notebooks under [examples/](examples/): [`examples/mnist.ipynb`](examples/mnist.ipynb) (28×28 digits → bilinear receptive fields) and [`examples/tabula_sapiens.ipynb`](examples/tabula_sapiens.ipynb) (scRNA → cell-type latents via scanpy preprocessing).

## Autoencoders

Bias-free, `(n, d_model)` flat input. Bilinear forward `f = (Lx) ⊙ (Rx)`; loss is per-token NMSE — bilinear AEs against `xxᵀ` (`/ ‖x‖⁴`), TopK against `x` (`/ ‖x‖²`). Both land in `[0, 1]`.

| Kind | Class | Has `D`? | Sparsifier | Notes |
| --- | --- | --- | --- | --- |
| `atomic` | `Primitive` | no | n/a | bilinear product is the latent |
| `composite` | `Composite` | yes | on (`nnz=0.001`) | masked `D` at train time |
| `quadratic` | `Quadratic(Composite)` | yes | off | subclass overrides `sparsify → []`; save name omits `-b{bot}-` |
| `topk` | `TopK` | no | n/a | top-k inside encoder; baseline SAE |

Each class implements `encode(x) → latent` + `reconstruction(latent, x) → (recon_sq, cross, target)`. The parent owns the loss assembly and Hoyer regularizer; the triple unifies bilinear (target = ‖x‖⁴) with vector-recon TopK (target = ‖x‖²) under a single `loss_fn`.

`Config` carries **architecture + training** hyperparameters only (`kind`, `d_model`, `d_latent`, `d_hidden`, `hoyer`, `k`, `tiles`, `penalty`, `tags`). Dataset provenance (transformer layer, hook target, gene panel id, …) lives at the orchestration layer — `train_loop` takes a tensor source; the LM CLI carries `layer` + `hook` as part of the save-base name.

## Analysis

[`Manifold`](src/analysis/manifold.py) eigendecomposes each composite's symmetric form `B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2` and projects each input onto the top-3 eigvecs (3D scatter), colored by `xᵀ|B_k|x ≥ 0` (the PSD operator-absolute, no cancellation). `manifold.dump(...)` writes one feather + json pair per composite that the dashboard consumes directly.

`canonicalize()` is a pure gauge fix: `‖L_j‖ = ‖R_j‖ = 1` and `⟨L_j, R_j⟩ ≥ 0`, with the absorbed scale moved into `D`. Forward, loss, and `B_k` are invariant. Run before rendering so the displayed signs and magnitudes are canonical.

## Use case: LM activations

The canonical worked example: extract residual-stream or MLP activations from a base LLM, train a bilinear AE on them, render per-composite manifolds, browse in the dashboard.

```bash
uv run extract                                                                     # base model → activation cache
uv run train activations=_activations/qwen3.5-0.8b-l18-mlp autoencoder.kind=composite  # cache → AE weights
uv run dashboard _weights/qwen3.5-0.8b-l18-mlp/<name>                              # cache + AE → per-composite manifold data
cd frontend && npm install && npm run dev                                          # http://localhost:5173
```

`uv run train` without `activations=` runs in **live mode**: activations stream from the base model on-the-fly, no disk usage, ~1.5× wall-time per step. Useful for layer sweeps where caching every layer would be wasteful.

A trained AE loads with:

```python
from autoencoders import Autoencoder
ae = Autoencoder.from_path("_weights/qwen3.5-0.8b-l18-mlp/production/composite-x16-b8-h3e-1")
```

### Pipeline

```text
extract  ─►  _activations/<base>-l<NN>-<hook>/             (token-flat cache + sequences + manifest)
train    ─►  _weights/<base>-l<NN>-<hook>/<ae.name>/       (config.json + model.safetensors)
render   ─►  artifacts/manifolds/<base>-l<NN>-<hook>/<ae.name>/  (per-composite feather + json)
```

Eight `uv run` entrypoints (`extract`, `train`, `dashboard`, `figure`, `cluster`, `collapse`, `record`, `refine`). Hydra-driven; `train.yaml` is the shared config, `extract.yaml` inherits.

| Command | Reads | Writes | Config |
| --- | --- | --- | --- |
| `uv run extract` | streamed HF dataset | `_activations/...` | [`extract.yaml`](src/cli/conf/extract.yaml) |
| `uv run train` | `_activations/...` (cache) **or** base model (live) | `_weights/...` | [`train.yaml`](src/cli/conf/train.yaml) |
| `uv run dashboard <weights>` | `_activations/...` + `_weights/...` | `artifacts/manifolds/...` | — |
| `uv run cluster <id>` | active dump (`artifacts/manifolds/...`) | `artifacts/manifolds/.../latent_NNNNN.cluster.json` + `clusters.json` | — |
| `uv run figure prepare <fig>` | `_weights/...`, `_activations/...` | `artifacts/paper/figures/cache/<fig>/` | — |
| `uv run figure plot <fig>` | `artifacts/paper/figures/cache/<fig>/` | `artifacts/paper/figures/{pdf,png}/<fig>.{pdf,png}` | — |
| `uv run figure all <fig>` | (both above) | (both above) | — |
| `uv run collapse <weights>` | `_weights/...` + manifold `index.feather` | `artifacts/paper/figures/collapse-<name>.{html,png}` | — |
| `uv run record <id>` | active dump | `artifacts/paper/videos/composite_NNNNN.{mp4,gif}` | — |
| `uv run refine <file>...` | (any source file) | `artifacts/review/<file>.json` (iterative claude-subagent code-taste loop) | — |

`prepare` and `plot` are split by a strict data bottleneck: `prepare` is the only step that touches the GPU and produces the cached `compute()` output, `plot` is pure-render and reproduces the same figure from cache alone. Re-rendering after a render-only edit (palette, layout) is GPU-free; only math changes that affect `compute()` need a re-`prepare`.

Both `extract` and `train` are **fail-fast** about state:

- `extract` refuses to write into a directory that already has a `manifest.json`. Delete the directory to start fresh.
- `train activations=<path>` validates the cache's manifest against `model_name`, `hook_layer`, `hook_target`, `data.name`, `data.subset`, `data.sequence_length` — any mismatch crashes immediately. `train` without `activations=` enters live mode (no validation needed; the live source IS the source of truth).

### Cache layout

The cache is **token-flat** with full provenance.

```text
_activations/<base>-l<NN>-<hook>/
    manifest.json              model_name, hook_target, seed, total_tokens, ...
    sequences.safetensors      (n_seqs, sequence_length) int32 — source token IDs
    shard_NNNN.safetensors     parallel columns acts (n, d_model), seq_idx (n,), pos (n,)
```

Each shard holds activations after BOS + padding are dropped. The shuffle buffer (~1 GB, 50 % per-flush) mixes tokens from a wide source-time window so downstream batches are well-distributed without per-step shuffling. Conservation is exact: every input token appears in exactly one shard, and `(seq_idx, pos)` indexes back into `sequences.safetensors` for the source row + column.

Reads:

```python
from autoencoders.utils import Activations
cache = Activations(path=..., batch_size=B)
for acts, seq_idx, pos in cache:
    ...
seqs = cache.sequences         # lazy-loaded once
token_id = seqs[seq_idx[0], pos[0]]
```

### Dashboard

Static site under [frontend/](frontend/) — SvelteKit + Tailwind / DaisyUI + Three.js (3D scatter) + ECharts + Apache Arrow. **LM-specific**: renders the token-context view (per-composite top-firing token windows, vocabulary, autointerp labels). For non-LM data, render inline in the tutorial notebooks.

```bash
cd frontend && npm install && npm run dev          # http://localhost:5173
cd frontend && npm run build                       # static site → frontend/dist/
./frontend/deploy.sh                               # build + push artifacts to Cloudflare R2 + Pages
```

Each AE's dashboard data lives in `artifacts/manifolds/<base>-l<NN>-<hook>/<name>/` (Apache Arrow feathers + JSON sidecars). The **frontend owns the schemas** under [`frontend/src/lib/schemas/atlas.ts`](frontend/src/lib/schemas/atlas.ts); route loaders parse-on-read, and [`frontend/test/atlas_contract.test.ts`](frontend/test/atlas_contract.test.ts) validates the local active atlas. The Python side ([`src/analysis/atlas.py`](src/analysis/atlas.py)) is a dumb producer.

`uv run dashboard <weights> describe` runs one batched Claude call per ~80 latents in parallel, labelling every alive latent into `curated.json`. Incremental: re-running only re-labels missing IDs.

`uv run cluster <id>` does deep autointerp on a single latent. KMeans on the (x, y, z) projection (`k=6`, `random_state=0`), per-cluster firing-token frequency stats + top-|h| contexts, one Claude call labels each cluster. Re-run for any latent you want to dig into.

### Paper experiments

Layer sweeps, α-sweeps, privileged checkpoints, Aurora optimizer comparison — see [artifacts/paper/README.md](artifacts/paper/README.md).

## Conventions

- **Token-flat is the universal interface.** Cache shards, AE forward, AE loss all operate on `(n, d_model)`. No reshapes, no attention masks past extraction. Higher-rank inputs to `forward`/`loss_fn` raise.
- **Config is dataset-agnostic.** Autoencoder `Config` carries architecture + training only. Provenance (LM layer, hook, dataset name, …) lives at the orchestration layer — train.py's save-base name, the manifest under `_activations/`, the wandb run config.
- **Manifest = "complete" sentinel.** `manifest.json` is written last; partial extracts leave shards but no manifest, so reruns start fresh instead of silently no-op'ing.
- **Loss is per-token cosine-sim distance** against the pure quadratic `xxᵀ`: `error = ‖recon − xxᵀ‖² / ‖x‖⁴`, mean over tokens, in `[0, 1]` (after a `clamp_min` on the divisor).
- **Manifold colour is non-negative.** Uses `|B| = V diag(|λ|) Vᵀ` so interfering eigvecs never cancel.
- **No CWD-relative artifacts.** `WEIGHTS` / `ACTIVATIONS` / `MANIFOLDS` are anchored to the repo root; commands work from any subdir.
- **`workspace/transient/`** holds one-off scripts. Anything repeated belongs in [src/cli/](src/cli/) as a `uv run` command.
- **`artifacts/reports/`** is tracked; everything else under `artifacts/` is gitignored.

## Repository layout

```text
src/
  autoencoders/
    base.py            Config + Autoencoder ABC + save/load + canonicalize
    paths.py           canonical artifact paths
    training.py        train_loop — dataset-agnostic inner loop
    composite.py       Composite (kind="composite") + Quadratic(Composite) (kind="quadratic")
    primitive.py       Primitive (kind="atomic")
    topk.py            TopK SAE baseline
    monarch.py         Monarch-matrix variant (cotengra TN contractions)
    experimental/      retired kinds — load-only fallback
    utils/             cache (Activations), sparsifier, hooks, aurora optimizer
  analysis/            manifold, spectrum, similarity, atlas — all general
  cli/                 train, extract, dashboard, cluster, figure, collapse, record, refine
  figures/             paper figure modules
examples/              tutorial notebooks (MNIST, Tabula Sapiens scRNA)
frontend/              SvelteKit dashboard (LM-specific token-context view)
tests/                 pytest (invariants, conservation, gauge, schedule, ...)
artifacts/
  paper/               paper-companion outputs (figures, experiments, videos) — gitignored
  reports/             tracked audit reports
  manifolds/           dashboard data — gitignored
```

## License

MIT — see [LICENSE](LICENSE).
