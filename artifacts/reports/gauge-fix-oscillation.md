# Gauge-Fixing Optimizer Postmortem

## Verdict

The hard gauge-fixing optimizer line is closed for now. In the sparsified
Composite setting, every gauge-fixing variant we tried was worse than the
official Aurora baseline: either more oscillatory, slower, or both.

The clean production recipe is:

1. Use official Aurora on all parameters (`optimizer: aurora`).
2. Keep UNTF initialization for the bilinear factors.
3. Apply one-shot minimum-norm CP gauge initialization. This is not a hard
   training constraint; it only picks the initial coordinate gauge while
   preserving the represented function.
4. Keep gauge-invariant sparsifier scoring:
   `importance(C_ka) = |C_ka| * ||L_a|| * ||R_a||`.
5. Project masked `C` parameter mass and matching optimizer state before mask
   scoring and after optimizer steps.
6. Use the one-piece `smooth_log` schedule with `gamma = sqrt(2)` for the
   sparsity path.

CP-Aurora remains as a research artifact only. The routable ablations are:

- `cpaurora`
- `cpaurora_diag`
- `cpaurora_sym`

Removed from the active code path:

- hard unit-gauge Muon/CP-Muon variants;
- balanced-gauge factorized variants;
- `tn_cheap`;
- AdamW or custom trust-region updates on `C`.

## Why This Is The Right Cleanup

The original mathematical intuition was reasonable: CP factorization has gauge
freedom, so quotienting or fixing that freedom might reduce wasted optimizer
motion. Empirically, hard gauge fixing fought the sparse mask dynamics. It
forced useful atom-strength adaptation into the sparsified composition factor
and introduced cross-optimizer state transport problems.

The one robust lesson is narrower: sparsification should be gauge-aware even if
the optimizer is not. Scoring `C` entries by the represented atom scale and
removing phantom mass from masked entries are structural fixes that do not
change Aurora's update rule.

## Known Good Baseline

Current default config:

```yaml
optimizer: aurora
cp_gauge_init: true
sparsifier:
  schedule: smooth_log
  smooth_log_gamma: 1.4142135623730951
```

This means the baseline is not "plain old Aurora" in the weak sense. It is:

```text
official Aurora
+ UNTF bilinear initialization
+ one-shot minimum-norm CP gauge initialization
+ gauge-invariant sparsifier importance
+ smooth log support schedule between pure log and quadratic
+ pre-forward/post-step sparse projection
+ W&B diagnostics for CP norms and C gradients
```

That is the baseline future optimizer ideas should beat before they are
promoted.

## Historical Note

The old hard-gauge experiments found one real bug: gradient momentum buffers
were initially transported in the wrong direction under a gauge change.
Gradients are covectors, so they transform with the inverse parameter basis
change. Fixing that reduced oscillation amplitude, but it still did not make
the hard-gauge optimizer competitive with Aurora.

That result is useful as a caution, not as a reason to keep the implementation
alive.
