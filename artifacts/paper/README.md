# Paper companion — bilinear-autoencoder NeurIPS submission

Recipes, sweeps, and privileged artefacts for the NeurIPS bilinear-autoencoder paper. The repo's main [README.md](../../README.md) covers the general-purpose toolkit; this file covers everything that's specific to reproducing the paper.

All paper-specific outputs land under `artifacts/paper/` (gitignored): `experiments/`, `figures/`, `presentation/`, `videos/`. Tracked reports remain at [artifacts/reports/](../reports/).

## Paper experiments

All at Qwen3.5-0.8B unless noted, `steps=1024`, `data.batch_size=32`, default `penalty=0.1` and `nnz=0.001` from the yaml. Each 1024-step run is ~15 min on a 4080. **Always train via Hydra (multirun where possible)** and pass `project=bae` so the run logs to wandb. Don't write ad-hoc shell scripts; the bash loops below exist purely because Hydra interpolation can't zero-pad `${layer}` into the activations path.

### Activation caches

```bash
for L in 0 2 4 6 8 10 12 14 16 18 20 22; do uv run extract layer=$L; done
```

Each cache holds `1024 × 32 × 256 ≈ 8 M` tokens — exactly enough for one 1024-step training run. Pre-harvested for every layer used downstream.

### Layer sweep — `figures/layers.py` ([src/figures/layers.py](../../src/figures/layers.py))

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

### Pareto + similarity figures ([src/figures/pareto.py](../../src/figures/pareto.py), [src/figures/similarity.py](../../src/figures/similarity.py))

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

Granularity matches `HOYERS = (0.0, 0.1, …, 1.0)` in [src/figures/theme.py](../../src/figures/theme.py).

### Render

```bash
uv run figure all layers          # GPU; eval on cached layer-batches
uv run figure all pareto          # GPU
uv run figure all similarity      # GPU; pairwise B_k Frobenius
uv run figure all feature         # CPU; reads an existing manifold dump
```

`prepare` is the only step that touches the GPU; `plot` reads the figure cache and is GPU-free. Re-rendering after a palette / layout edit doesn't need a re-`prepare`. Outputs land in `artifacts/paper/figures/{pdf,png}/`.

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

### Aurora optimizer comparison

The production composite is trained with `torch.optim.Muon` on tall matrices (`L`, `R` are `16384 × 1024`, 16:1) — the regime [Tilde's Aurora post](https://blog.tilderesearch.com/blog/aurora) flags for bimodal row-leverage in Muon's polar-factor update. `uv run collapse <weights>` audits any trained AE: reads the existing dashboard `index.feather` for per-latent `importance` / `density` / `support`, computes Aurora row-leverage for every 2-D weight via SVD, and writes a single self-contained Plotly report to `artifacts/paper/figures/collapse-<name>.html`. The audit on production is at [artifacts/reports/aurora-collapse-audit.md](../reports/aurora-collapse-audit.md).

Aurora itself is implemented in [src/autoencoders/utils/aurora.py](../../src/autoencoders/utils/aurora.py) — drop-in surface for `torch.optim.Muon` with two extra knobs (`pp_iterations=2`, `pp_beta=0.5`) that wrap Newton–Schulz in a damped row-norm uniformisation. The Aurora-vs-Muon comparison is a transient pilot at [workspace/transient/train_aurora.py](../../workspace/transient/train_aurora.py), hardcoded to the paper-sweep recipe (`steps=1024, batch_size=32`, 16× fewer tokens than production):

```bash
uv run python workspace/transient/train_aurora.py --activations _activations/qwen3.5-0.8b-l18-mlp --project bae
```

The script logs left/right row-leverage histograms to wandb every 64 steps — the live diagnostic for whether the optimizer's row-uniformisation is doing its job. After it finishes, `uv run dashboard <weights>` then `uv run collapse <weights>` reproduce the audit on the Aurora checkpoint for side-by-side comparison.

To promote any other checkpoint manually:

```bash
cp -r _weights/<base>/<config-name> _weights/<base>/production/
```
