# Bilinear Autoencoders

Reference implementation accompanying the bilinear-autoencoder paper (anonymous NeurIPS submission). Same code fits any `(n, d)` tensor; [tutorials/](tutorials/) has notebooks for images (MNIST) and scRNA (Tabula Sapiens).

## Quickstart

```bash
uv sync --extra dev
uv run extract                                                                 # base model → activation cache
uv run train activations=data/activations/qwen3.5-0.8b-l18-mlp autoencoder.kind=composite  # cache → AE weights
uv run evaluate artifacts/weights/qwen3.5-0.8b-l18-mlp/<name>                  # AE → metrics parquet
```

A trained AE loads with:

```python
from bae import Autoencoder
ae = Autoencoder.from_path("artifacts/weights/qwen3.5-0.8b-l18-mlp/production/composite-x16-b8-a3e-1")
```

## Pipeline

```text
extract  ─►  data/activations/<base>-l<NN>-<hook>/         (token-flat cache + sequences + manifest)
train    ─►  artifacts/weights/<base>-l<NN>-<hook>/<ae.name>/  (config.json + model.safetensors + source.json)
atlas    ─►  artifacts/manifolds/<base>-l<NN>-<hook>/<ae.name>/  (per-latent feather + json, for downstream viz)
```

Seven `uv run` entrypoints, Hydra-driven where it matters (`train.yaml`, `extract.yaml`).

| Command | Reads | Writes |
| --- | --- | --- |
| `uv run extract` | streamed HF dataset | `data/activations/...` |
| `uv run train activations=<path>` | cache | `artifacts/weights/...` |
| `uv run evaluate <weights>...` | weights + cache | `artifacts/evals/<name>.parquet` |
| `uv run atlas <weights>` | weights + cache | `artifacts/manifolds/.../<latent>.feather` |
| `uv run cluster <weights> <latent_id>` | atlas | `artifacts/manifolds/.../latent_NNNNN.cluster.json` |
| `uv run figure prepare\|plot\|all <fig>` | weights + cache | `artifacts/paper/figures/...` |
| `uv run collapse <weights>` | weights + atlas | `artifacts/paper/figures/collapse-<name>.{html,png}` |

`figure prepare` is GPU; `figure plot` is pure-render from cached `compute()` output. Re-rendering after a palette / layout edit costs nothing.

Both `extract` and `train` are fail-fast about state: `extract` refuses to overwrite an existing cache (delete to start fresh); `train` validates the cache's manifest against `model_name`, `layer`, `hook`, and the `data.*` block — any mismatch crashes immediately. `activations=` is required.

## Cache layout

The cache is **token-flat** with full provenance.

```text
data/activations/<base>-l<NN>-<hook>/
    manifest.json              model_name, hook_target, seed, total_tokens, ...
    sequences.safetensors      (n_seqs, sequence_length) int32 — source token IDs
    shard_NNNN.safetensors     parallel columns acts (n, d_model), seq_idx (n,), pos (n,)
```

Each shard holds activations after BOS + padding are dropped. The shuffle buffer (~1 GB, 50 % per-flush) mixes tokens from a wide source-time window so downstream batches are well-distributed without per-step shuffling. Conservation is exact: every input token appears in exactly one shard, and `(seq_idx, pos)` indexes back into `sequences.safetensors` for the source row + column.

```python
from bae.utils import Activations
cache = Activations(path=..., batch_size=B)
for acts, seq_idx, pos in cache:
    ...
seqs = cache.sequences         # lazy-loaded once
token_id = seqs[seq_idx[0], pos[0]]
```

## Autoencoders

Bias-free, `(n, d_model)` flat input. Bilinear forward `f = (Lx) ⊙ (Rx)`; loss is per-token NMSE — bilinear AEs against `xxᵀ` (`/ ‖x‖⁴`), `Baseline` against `x` (`/ ‖x‖²`). Both land in `[0, 1]`.

| Kind | Class | Has `C`? | Sparsifier | Notes |
| --- | --- | --- | --- | --- |
| `atomic` | `Primitive` | no | n/a | bilinear product is the latent |
| `composite` | `Composite` | yes | on (`support=0.001`) | masked `C` at train time; symmetric-quotient recon |
| `quadratic` | `Quadratic(Composite)` | yes | off | subclass overrides `sparsify → []`; save name omits `-b{bot}-` |
| `baseline` | `Baseline` | no | n/a | linear top-k SAE; vector reconstruction |

Each class implements `encode(x) → latent` + `reconstruction(latent, x) → (recon_sq, cross, target)`. The parent owns the loss assembly and the density penalty; the triple unifies bilinear (target = ‖x‖⁴) with vector-recon `Baseline` (target = ‖x‖²) under a single `loss_fn`.

`Config` carries arch + training only (`kind`, `d_model`, `d_latent`, `d_hidden`, `alpha`, `k`, `tiles`, `tags`). LM provenance — `model_name`, `layer`, `hook` — sits in a sibling `source.json` written next to `config.json`.

## Analysis

[`Manifold`](src/bae/analysis/manifold.py) eigendecomposes each composite's symmetric form `B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2` and projects each input onto the top-3 eigvecs (3D scatter), colored by `xᵀ|B_k|x ≥ 0` (the PSD operator-absolute, no cancellation). `atlas.write(...)` lays out the per-latent feathers + index a downstream visualizer reads.

`canonicalize()` is a pure gauge fix: `‖L_j‖ = ‖R_j‖ = 1` and `⟨L_j, R_j⟩ ≥ 0`, with the absorbed scale moved into `D`. Forward, loss, and `B_k` are invariant. Run before rendering so the displayed signs and magnitudes are canonical.

`uv run atlas <weights> describe` runs one batched Claude call per ~80 latents, labelling every alive latent into `curated.json`. Incremental: re-running only re-labels missing IDs.

`uv run cluster <weights> <latent_id>` does deep autointerp on a single latent. KMeans on the (x, y, z) projection (`k=6`, `random_state=0`), per-cluster firing-token frequency stats + top-|h| contexts, one Claude call labels each cluster.

The rendering dashboard (token-context view, 3D scatter, autointerp UI) lives in a separate repo and consumes the `artifacts/manifolds/` output.

## Paper experiments

Layer sweeps, α-sweeps, privileged checkpoints, Aurora optimizer comparison — see [artifacts/paper/README.md](artifacts/paper/README.md).

## Conventions

- **Token-flat is the universal interface.** Cache shards, AE forward, AE loss all operate on `(n, d_model)`. No reshapes, no attention masks past extraction. Higher-rank inputs to `forward`/`loss_fn` raise.
- **Provenance is canonical.** `(seq_idx, pos)` pairs are the primary key for any token; vocab IDs and decoded text are derived at presentation time.
- **Manifest = "complete" sentinel.** `manifest.json` is written last; partial extracts leave shards but no manifest, so reruns start fresh instead of silently no-op'ing.
- **Loss is per-token cosine-sim distance** against the pure quadratic `xxᵀ`: `error = ‖recon − xxᵀ‖² / ‖x‖⁴`, mean over tokens, in `[0, 1]` (after a `clamp_min` on the divisor).
- **Manifold colour is non-negative.** Uses `|B| = V diag(|λ|) Vᵀ` so interfering eigvecs never cancel.
- **No CWD-relative artifacts.** `WEIGHTS` / `ACTIVATIONS` / `MANIFOLDS` are anchored to the repo root; commands work from any subdir.
- **Canonical locations.** Two tiers — transient gitignored, production tracked. Hydra runs land in `data/logs/<date>/<time>/` (including `train.log`); wandb under `data/logs/wandb/`. Transient code lives in `workspace/transient/`, transient outputs in `artifacts/scratch/`. Never `&> some.log` inside `workspace/transient/` — Hydra captures stdout already, and ad-hoc redirects belong in `artifacts/scratch/`.
- **`artifacts/reports/`** is tracked: distilled audit and design notes. Single-experiment logs (Hypothesis / Method / Result / Learning / Surprises) live one drawer over at [artifacts/experiments/](artifacts/experiments/). Everything else under `artifacts/` is gitignored.

## Repository layout

```text
src/bae/
  base.py            Config + Autoencoder ABC + save/from_path + canonicalize
  composite.py       Composite (kind="composite") + Quadratic(Composite)
  primitive.py       Primitive (kind="atomic")
  baseline.py        Baseline (kind="baseline") — linear top-k SAE
  analysis/          manifold, spectrum, similarity, atlas, forms, metrics
  cli/               train, extract, evaluate, atlas, cluster, figure, collapse
  figures/           paper figure modules
  utils/             Activations, Aurora, Sparsifier, hooks
tutorials/           images.ipynb + scrna.ipynb + dinov3.ipynb
tests/               pytest
data/                raw activations + logs — gitignored
artifacts/
  weights/           trained AE checkpoints — gitignored
  paper/             paper-companion outputs (figures, experiments) — gitignored
  reports/           tracked audit reports
  experiments/       tracked H/M/R/L experiment logs
  manifolds/         atlas data — gitignored
```

## Development

Four tools, no wrapper script. Static checkers run ephemerally via `uvx`; test
tools run via `uv run` because they import `bae` (and torch):

```bash
uvx ruff check src tests        # lint — ruleset in pyproject [tool.ruff.lint]
uvx ty check src tests          # types — torch-stub noise silenced in [tool.ty.rules]
uv run pytest                   # tests + per-CLI import/--help smokes (test_cli_imports.py)
uv run --with coverage coverage run --source=src/bae -m pytest && uv run --with coverage coverage report
```

Coverage is on-demand (no dep, no config). Static dead-code/usage is undecidable
here (registry + ABC dispatch + CLI entry points), so coverage over `pytest` is
the ground truth — only as good as what the smokes exercise.

## License

MIT — see [LICENSE](LICENSE).
