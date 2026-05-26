# Paper companion — bilinear-autoencoder NeurIPS submission

Recipes, sweeps, and privileged artefacts for the paper. Outputs land under `artifacts/paper/` (gitignored): `experiments/`, `figures/`, `presentation/`, `videos/`. Tracked reports remain at [artifacts/reports/](../reports/); tracked per-experiment logs at [artifacts/experiments/](../experiments/).

## Figures

Every figure has a `prepare()` (GPU; reads weights/activations, writes a cache under `artifacts/paper/figures/cache/<name>/`) and a `plot()` (GPU-free; reads the cache, returns `go.Figure`). Drive them with `uv run figure {list,prepare,plot,all} <name>`.

| Name | Module | What it shows |
| --- | --- | --- |
| `layers` | [src/bae/figures/layers.py](../../src/bae/figures/layers.py) | Per-layer NMSE bars across kinds (quadratic / composite / atomic / baseline) at Qwen3.5-0.8B |
| `layers_gemma` | (same) | Same plot, Gemma base |
| `layers_llama` | (same) | Same plot, Llama base |
| `pareto` | [src/bae/figures/pareto.py](../../src/bae/figures/pareto.py) | α-sweep at layer 18 → MSE vs density Pareto front (three curves) |
| `similarity` | [src/bae/figures/similarity.py](../../src/bae/figures/similarity.py) | Cross-α B_k similarity heatmaps (Frobenius + Hungarian, 4×2 grid) |
| `composites` | [src/bae/figures/composites.py](../../src/bae/figures/composites.py) | Per-composite eigvals + manifold projections for two production AEs |
| `feature` | [src/bae/figures/feature.py](../../src/bae/figures/feature.py) | Appendix: single-latent zoom + activation histogram for the active atlas |

Re-rendering after a palette / layout edit doesn't need a re-`prepare`; only math changes that affect `compute()` need it. Outputs land in `artifacts/paper/figures/{pdf,png}/`.

## Paper experiments

All at Qwen3.5-0.8B unless noted, `steps=1024`, `data.batch_size=32`, default `autoencoder.alpha=0.3` (density penalty) and `sparsifier.support=0.001` from the yaml. Each 1024-step run is ~15 min on a 4080. **Always train via Hydra (multirun where possible)** and pass `project=bae` so the run logs to wandb. Hydra can't zero-pad `${layer}` into the activations path, so the outer bash loop does it.

### Activation caches

```bash
for L in 0 2 4 6 8 10 12 14 16 18 20 22; do uv run extract layer=$L; done
```

Each cache holds `1024 × 32 × 256 ≈ 8 M` tokens — one 1024-step training run, pre-harvested per layer.

### Layer sweep — `figures/layers.py` ([src/bae/figures/layers.py](../../src/bae/figures/layers.py))

Four kinds × 12 layers, NMSE per layer. Outer bash for `layer`, inner Hydra `--multirun` over kinds:

```bash
for L in 0 2 4 6 8 10 12 14 16 18 20 22; do
  PAD=$(printf "%02d" $L)
  uv run train --multirun \
    layer=$L activations=data/activations/qwen3.5-0.8b-l${PAD}-mlp \
    autoencoder.kind=composite,atomic,quadratic \
    autoencoder.d_hidden=16384 autoencoder.d_latent=8192 autoencoder.alpha=0.3 \
    'autoencoder.tags=[lsweep]' project=bae promote=true
done

# baseline SAE — separate multirun because it ignores d_hidden/alpha and needs k
for L in 0 2 4 6 8 10 12 14 16 18 20 22; do
  PAD=$(printf "%02d" $L)
  uv run train layer=$L activations=data/activations/qwen3.5-0.8b-l${PAD}-mlp \
    autoencoder.kind=baseline autoencoder.d_latent=8192 autoencoder.k=32 autoencoder.alpha=0 \
    'autoencoder.tags=[lsweep]' project=bae promote=true
done
```

Saves to `artifacts/weights/qwen3.5-0.8b-l<NN>-mlp/<kind>-x16-b8-a3e-1-lsweep` (Composite) / `atomic-x8-a3e-1-lsweep` / `baseline-x8-k32-a0-lsweep` and mirrors to `production/` under the same parent.

### Pareto + similarity figures ([src/bae/figures/pareto.py](../../src/bae/figures/pareto.py), [src/bae/figures/similarity.py](../../src/bae/figures/similarity.py))

α-sweep at layer 18: `composite` at 2× expansion, `quadratic` and `atomic` at 1× expansion, all 11 alpha values:

```bash
uv run train --multirun \
  activations=data/activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=composite autoencoder.d_hidden=16384 autoencoder.d_latent=8192 \
  autoencoder.alpha=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 \
  'autoencoder.tags=[hsweep2x]' project=bae promote=true

uv run train --multirun \
  activations=data/activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=quadratic autoencoder.d_hidden=16384 autoencoder.d_latent=8192 \
  autoencoder.alpha=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 \
  'autoencoder.tags=[hsweep]' project=bae promote=true

uv run train --multirun \
  activations=data/activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=atomic autoencoder.d_latent=16384 \
  autoencoder.alpha=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 \
  'autoencoder.tags=[hsweep]' project=bae promote=true
```

Granularity matches `ALPHAS = (0.0, 0.1, …, 1.0)` in [src/bae/figures/__init__.py](../../src/bae/figures/__init__.py).

### Render

```bash
uv run figure all layers          # GPU; eval on cached layer-batches
uv run figure all pareto          # GPU
uv run figure all similarity      # GPU; pairwise B_k Frobenius
uv run figure all feature         # CPU; reads an existing manifold dump
```

Outputs land in `artifacts/paper/figures/{pdf,png}/`. See the figures table at the top for the full list and what each shows.

**Approximate budget**: pre-harvest ~5.5 hr + layer sweep ~12 hr + α-sweep (3 kinds × 11 = 33 runs) ~8 hr ≈ **25 hr** end-to-end.

## Privileged weights

Canonical save path is `artifacts/weights/<base>-l<NN>-<hook>/<ae.name>/`. Re-running the same config aborts on an existing `model.safetensors` (assert in `train.py`). Checkpoints worth preserving across re-runs sit under `artifacts/weights/<base>-l<NN>-<hook>/production/<ae.name>/` — load either with `Autoencoder.from_path(folder)`.

Currently archived:

| Path | Run | MSE | Notes |
| --- | --- | --- | --- |
| `artifacts/weights/qwen3.5-0.8b-l18-mlp/production/composite-x16-b8-a3e-1/` | 8192 steps × batch=64, alpha=0.3, support=0.001 | 0.352 | Production baseline. |

Long-form run with the density penalty:

```bash
uv run train \
  activations=data/activations/qwen3.5-0.8b-l18-mlp \
  autoencoder.kind=composite \
  autoencoder.d_hidden=16384 autoencoder.d_latent=8192 \
  autoencoder.alpha=0.3 \
  sparsifier.support=0.001 \
  data.batch_size=64 steps=8192 \
  project=bae promote=true
```

ETA ~2:15 hr on a 4080.

### Aurora optimizer comparison

The production composite is trained with `torch.optim.Muon` on tall matrices (`L`, `R` are `16384 × 1024`, 16:1) — the regime [Tilde's Aurora post](https://blog.tilderesearch.com/blog/aurora) flags for bimodal row-leverage in Muon's polar-factor update. `uv run collapse <weights>` audits any trained AE: reads the existing dashboard `index.feather` for per-latent `importance` / `density` / `support`, computes Aurora row-leverage for every 2-D weight via SVD, writes a Plotly HTML report to `artifacts/paper/figures/collapse-<name>.html`. The audit on production is at [artifacts/reports/aurora-collapse-audit.md](../reports/aurora-collapse-audit.md).

Aurora itself is implemented in [src/bae/aurora.py](../../src/bae/aurora.py) — drop-in surface for `torch.optim.Muon` with two extra knobs (`pp_iterations=2`, `pp_beta=0.5`) that wrap Newton–Schulz in a damped row-norm uniformisation. The Aurora-vs-Muon comparison is a transient pilot at [workspace/transient/train_aurora.py](../../workspace/transient/train_aurora.py), hardcoded to the paper-sweep recipe (`steps=1024, batch_size=32`, 16× fewer tokens than production):

```bash
uv run python workspace/transient/train_aurora.py --activations data/activations/qwen3.5-0.8b-l18-mlp --project bae
```

The script logs left/right row-leverage histograms to wandb every 64 steps. After it finishes, `uv run dashboard <weights>` then `uv run collapse <weights>` reproduce the audit on the Aurora checkpoint for side-by-side comparison.

Promote a checkpoint manually:

```bash
cp -r artifacts/weights/<base>-l<NN>-<hook>/<ae.name> artifacts/weights/<base>-l<NN>-<hook>/production/
```
