# Linear Decoder Sanity
**Status**: succeeded
**Date**: 2026-06-06   **Git**: 9efb856760bec10d08b3fc7ae0d0f794ebd8e520   **Branch**: autoresearch

## Hypothesis

A bilinear encoder with sparse `C` and a free linear decoder might reconstruct
activation vectors quickly, but stronger Hoyer should expose whether it is
mostly using dense or mean-aligned quadratic probes.

## Method

Scratch-only runner: `workspace/transient/linear_decoder_ablation.py`.

No existing package code or Hydra config was changed. The runner defines a
temporary `kind="linear"` subclass of `Composite`, preserving `L`, `R`, sparse
`C`, Aurora, and the normal Hoyer density loss. The only architectural change is
`decoder: R^{d_latent} -> R^{d_model}` and vector reconstruction against
normalized `x`.

Config: Qwen/Qwen3.5-0.8B layer 18 MLP cache, `d_hidden=1024`,
`d_latent=512`, `batch_size=8`, `steps=64`, `eval_batches=8`,
`support=0.001`, `row_floor=3`, Aurora `lr=0.03`, `wd=1e-3`.
Wandb ran in offline mode because online upload from this session was blocked
by the approval reviewer.

Compute prior: peak model parameters about 11 MB in bf16 before optimizer
state, plus cache batches of about 8 MB. Expected runtime was under five
minutes. Actual per-alpha runtime was under one second after startup.

## Result

Figure: [vector_nmse.html](vector_nmse.html)

Metrics: [metrics.feather](metrics.feather)

Wandb offline runs:

- `alpha=0.3`: `data/logs/wandb/offline-run-20260606_210631-b20rh77k`
- `alpha=1.0`: `data/logs/wandb/offline-run-20260606_210633-412j2fas`
- `alpha=3.0`: `data/logs/wandb/offline-run-20260606_210635-pt0uonc5`
- `alpha=10.0`: `data/logs/wandb/offline-run-20260606_210636-1bk5x39n`
- `summary`: `data/logs/wandb/offline-run-20260606_210637-k4bd0r56`

| alpha | eval vector NMSE | eval density | support |
| ---: | ---: | ---: | ---: |
| 0.3 | 0.5703 | 0.4434 | 0.00293 |
| 1.0 | 0.7500 | 0.2598 | 0.00295 |
| 3.0 | 0.9062 | 0.2139 | 0.00293 |
| 10.0 | 0.9258 | 0.2051 | 0.00293 |

The sanity check is fairly sharp: stronger Hoyer makes the code sparser, but
the vector reconstruction moves back toward noise. `alpha=0.3` is the only
setting that learns meaningful vector reconstruction in 64 steps.

Mean-direction alignment did not scream a simple mean cheat. At high alpha,
max factor alignment with the eval mean falls to about `0.07-0.09`; at
`alpha=1.0` it is higher, about `0.28`, while reconstruction is already worse
than `alpha=0.3`.

## Learning

Linear decoder BAE is not immediately absurd, but it looks Hoyer-fragile.
If this is useful, the useful regime is not "much stronger Hoyer"; the penalty
quickly spends capacity on sparsifying the code before the decoder learns.

The quick read: this variant behaves more like a nonlinear vector SAE ablation
than a replacement target for the BAE.

## Follow-ups

Run the same scratch shape against a linear top-k SAE with matched `d_latent`
and token budget. That is the right denominator for the vector target.

Add a product-sketch eval target if this thread survives the SAE comparison.
That would test whether the bilinear encoder kept any product-space structure
while training only vector reconstruction.

## Surprises

The high-alpha runs did not merely trade reconstruction for lower density; they
nearly failed to move vector NMSE at all. The drop from density `0.443` to
`0.260` costs about `0.18` eval NMSE in this tiny run.

The support floor dominates the nominal `0.001` target: live support lands near
`0.00293`, as expected from `row_floor=3` on a `512 x 1024` composition matrix.
