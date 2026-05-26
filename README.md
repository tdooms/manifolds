# Bilinear Autoencoders

Reference implementation accompanying the bilinear-autoencoder paper (anonymous NeurIPS submission). Same code fits any `(n, d)` tensor; [tutorials/](tutorials/) has notebooks for images (MNIST) and scRNA (Tabula Sapiens).

## Quickstart

```bash
uv sync --extra dev
uv run extract                                                                 # base model → activation cache
uv run train activations=data/activations/qwen3.5-0.8b-l18-mlp autoencoder.kind=composite  # cache → AE weights
uv run dashboard artifacts/weights/qwen3.5-0.8b-l18-mlp/<name>                  # cache + AE → per-composite manifold data
cd frontend && npm install && npm run dev                                      # http://localhost:5173
```

`uv run train` without `activations=` runs in **live mode**: activations stream from the base model on the fly, no disk usage, ~1.5× wall-time per step. Useful for layer sweeps where caching every layer would be wasteful.

A trained AE loads with:

```python
from bae import Autoencoder
ae = Autoencoder.from_path("artifacts/weights/qwen3.5-0.8b-l18-mlp/production/composite-x16-b8-h3e-1")
```

## Pipeline

```text
extract  ─►  data/activations/<base>-l<NN>-<hook>/         (token-flat cache + sequences + manifest)
train    ─►  artifacts/weights/<base>-l<NN>-<hook>/<ae.name>/  (config.json + model.safetensors + source.json)
render   ─►  artifacts/manifolds/<base>-l<NN>-<hook>/<ae.name>/  (per-composite feather + json)
```

Eight `uv run` entrypoints (`extract`, `train`, `dashboard`, `figure`, `cluster`, `collapse`, `record`, `evaluate`). Hydra-driven; `train.yaml` is the shared config, `extract.yaml` inherits.

| Command | Reads | Writes | Config |
| --- | --- | --- | --- |
| `uv run extract` | streamed HF dataset | `data/activations/...` | [`extract.yaml`](src/bae/cli/conf/extract.yaml) |
| `uv run train` | `data/activations/...` (cache) | `artifacts/weights/...` | [`train.yaml`](src/bae/cli/conf/train.yaml) |
| `uv run dashboard <weights>` | `data/activations/...` + `artifacts/weights/...` | `artifacts/manifolds/...` | — |
| `uv run cluster <id>` | active dump (`artifacts/manifolds/...`) | `artifacts/manifolds/.../latent_NNNNN.cluster.json` + `clusters.json` | — |
| `uv run figure prepare <fig>` | `artifacts/weights/...`, `data/activations/...` | `artifacts/paper/figures/cache/<fig>/` | — |
| `uv run figure plot <fig>` | `artifacts/paper/figures/cache/<fig>/` | `artifacts/paper/figures/{pdf,png}/<fig>.{pdf,png}` | — |
| `uv run figure all <fig>` | (both above) | (both above) | — |
| `uv run collapse <weights>` | `artifacts/weights/...` + manifold `index.feather` | `artifacts/paper/figures/collapse-<name>.{html,png}` | — |
| `uv run record <id>` | active dump | `artifacts/paper/videos/composite_NNNNN.{mp4,gif}` | — |
| `uv run evaluate <weights>...` | `artifacts/weights/...` | `artifacts/evals/<name>.parquet` | — |

`prepare` and `plot` are split by a strict data bottleneck: `prepare` is the only step that touches the GPU and produces the cached `compute()` output, `plot` is pure-render and reproduces the same figure from cache alone. Re-rendering after a render-only edit (palette, layout) is GPU-free; only math changes that affect `compute()` need a re-`prepare`.

Both `extract` and `train` are **fail-fast** about state:

- `extract` refuses to write into a directory that already has a `manifest.json`. Delete the directory to start fresh.
- `train activations=<path>` validates the cache's manifest against `model_name`, `layer`, `hook`, `data.name`, `data.subset`, `data.sequence_length` — any mismatch crashes immediately. `activations=` is required; live-streaming mode was retired in favour of an explicit ahead-of-time `extract` step.

## Cache layout

The cache is **token-flat** with full provenance.

```text
data/activations/<base>-l<NN>-<hook>/
    manifest.json              model_name, hook_target, seed, total_tokens, ...
    sequences.safetensors      (n_seqs, sequence_length) int32 — source token IDs
    shard_NNNN.safetensors     parallel columns acts (n, d_model), seq_idx (n,), pos (n,)
```

Each shard holds activations after BOS + padding are dropped. The shuffle buffer (~1 GB, 50 % per-flush) mixes tokens from a wide source-time window so downstream batches are well-distributed without per-step shuffling. Conservation is exact: every input token appears in exactly one shard, and `(seq_idx, pos)` indexes back into `sequences.safetensors` for the source row + column.

Reads:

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
| `composite` | `Composite` | yes | on (`support=0.001`) | masked `C` at train time |
| `quadratic` | `Quadratic(Composite)` | yes | off | subclass overrides `sparsify → []`; save name omits `-b{bot}-` |
| `symcomposite`, `symcentercomposite`, `symtr0composite` | `Symmetric*Composite` | yes | on | Composite in the symmetric / centered / traceless-symmetric quadratic quotient |
| `baseline` | `Baseline` | no | n/a | linear top-k SAE; vector reconstruction |

Each class implements `encode(x) → latent` + `reconstruction(latent, x) → (recon_sq, cross, target)`. The parent owns the loss assembly and the density penalty; the triple unifies bilinear (target = ‖x‖⁴) with vector-recon `Baseline` (target = ‖x‖²) under a single `loss_fn`.

`Config` carries arch + training only (`kind`, `d_model`, `d_latent`, `d_hidden`, `alpha`, `k`, `tiles`, `tags`). LM provenance — `model_name`, `layer`, `hook` — sits in a sibling `source.json` written next to `config.json`.

## Analysis

[`Manifold`](src/bae/analysis/manifold.py) eigendecomposes each composite's symmetric form `B_k = Σⱼ D[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2` and projects each input onto the top-3 eigvecs (3D scatter), colored by `xᵀ|B_k|x ≥ 0` (the PSD operator-absolute, no cancellation). `manifold.dump(...)` writes one feather + json pair per composite that the dashboard consumes directly.

`canonicalize()` is a pure gauge fix: `‖L_j‖ = ‖R_j‖ = 1` and `⟨L_j, R_j⟩ ≥ 0`, with the absorbed scale moved into `D`. Forward, loss, and `B_k` are invariant. Run before rendering so the displayed signs and magnitudes are canonical.

## Dashboard

Static site under [frontend/](frontend/) — SvelteKit + Tailwind / DaisyUI + Three.js (3D scatter) + ECharts + Apache Arrow. Renders the token-context view (per-composite top-firing token windows, vocabulary, autointerp labels).

```bash
cd frontend && npm install && npm run dev          # http://localhost:5173
cd frontend && npm run build                       # static site → frontend/dist/
./frontend/deploy.sh                               # build + push to Cloudflare R2 + Pages
```

Each AE's dashboard data lives in `artifacts/manifolds/<base>-l<NN>-<hook>/<name>/` (Apache Arrow feathers + JSON sidecars). The **frontend owns the schemas** under [`frontend/src/lib/schemas/atlas.ts`](frontend/src/lib/schemas/atlas.ts); route loaders parse-on-read, and [`frontend/test/atlas_contract.test.ts`](frontend/test/atlas_contract.test.ts) validates the local active atlas. The Python side ([`src/bae/analysis/atlas.py`](src/bae/analysis/atlas.py)) is a dumb producer.

`uv run dashboard <weights> describe` runs one batched Claude call per ~80 latents in parallel, labelling every alive latent into `curated.json`. Incremental: re-running only re-labels missing IDs.

`uv run cluster <id>` does deep autointerp on a single latent. KMeans on the (x, y, z) projection (`k=6`, `random_state=0`), per-cluster firing-token frequency stats + top-|h| contexts, one Claude call labels each cluster. Re-run for any latent you want to dig into.

## Paper experiments

Layer sweeps, α-sweeps, privileged checkpoints, Aurora optimizer comparison — see [artifacts/paper/README.md](artifacts/paper/README.md).

## Conventions

- **Token-flat is the universal interface.** Cache shards, AE forward, AE loss all operate on `(n, d_model)`. No reshapes, no attention masks past extraction. Higher-rank inputs to `forward`/`loss_fn` raise.
- **Provenance is canonical.** `(seq_idx, pos)` pairs are the primary key for any token; vocab IDs and decoded text are derived at presentation time.
- **Manifest = "complete" sentinel.** `manifest.json` is written last; partial extracts leave shards but no manifest, so reruns start fresh instead of silently no-op'ing.
- **Loss is per-token cosine-sim distance** against the pure quadratic `xxᵀ`: `error = ‖recon − xxᵀ‖² / ‖x‖⁴`, mean over tokens, in `[0, 1]` (after a `clamp_min` on the divisor).
- **Manifold colour is non-negative.** Uses `|B| = V diag(|λ|) Vᵀ` so interfering eigvecs never cancel.
- **No CWD-relative artifacts.** `WEIGHTS` / `ACTIVATIONS` / `MANIFOLDS` are anchored to the repo root; commands work from any subdir.
- **`workspace/transient/`** holds one-off scripts. Anything repeated belongs in [src/bae/cli/](src/bae/cli/) as a `uv run` command.
- **`artifacts/paper/figures/transient/`** holds throw-away PNGs from those scripts. If a plot proves worth keeping, promote it to a `src/bae/figures/<name>.py` module so it joins `artifacts/paper/figures/{pdf,png}/` and is regenerable from cached `compute()`.
- **`artifacts/reports/`** is tracked: distilled audit and design notes. Single-experiment logs (Hypothesis / Method / Result / Learning / Surprises) live one drawer over at [artifacts/experiments/](artifacts/experiments/); template at [artifacts/experiments/_template/](artifacts/experiments/_template/). Everything else under `artifacts/` is gitignored.

## Repository layout

```text
src/
  bae/
    base.py            Config + Autoencoder ABC + save/from_path + canonicalize
    composite.py       Composite (kind="composite") + Quadratic(Composite) + Symmetric{,Centered,Traceless} variants
    primitive.py       Primitive (kind="atomic")
    baseline.py        Baseline (kind="baseline") — linear top-k SAE
    aurora.py          Aurora optimizer (paper reproduction)
    cp_aurora.py       CP-factored Aurora variant
    analysis/          manifold, spectrum, similarity, atlas, forms, metrics
    cli/               train, extract, dashboard, cluster, figure, collapse, record, evaluate
    figures/           paper figure modules
    utils/             Activations, Sparsifier, hooks
tutorials/             images.ipynb + scrna.ipynb + dinov3.ipynb
frontend/              Svelte dashboard
tests/                 pytest
data/                  raw activations + logs — gitignored
artifacts/
  weights/             trained AE checkpoints — gitignored
  paper/               paper-companion outputs (figures, experiments, videos) — gitignored
  reports/             tracked audit reports
  experiments/         tracked H/M/R/L experiment logs
  manifolds/           dashboard data — gitignored
```

## License

MIT — see [LICENSE](LICENSE).
