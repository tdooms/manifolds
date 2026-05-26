# Gauge-fixing optimizer line — closed

**Status**: failed (line abandoned) &nbsp;
**Date**: 2026-05-23 &nbsp; **Git**: `b022ed2` &nbsp; **Branch**: `cp-aurora`

## Hypothesis

CP factorisation has gauge freedom, so hard-quotienting that freedom inside
the optimizer should reduce wasted motion and tighten convergence — at
least in the sparsified Composite regime where the mask + factor coupling
is most stressed.

## Method

Compared every hard gauge-fixing optimizer variant against the official
Aurora baseline on a sparsified Composite at production sizes. Variants:
hard unit-gauge Muon, CP-Muon, balanced-gauge factorised updates,
`tn_cheap`, and AdamW / custom trust-region updates on `C`. Baseline
keeps gauge freedom but lifts a CP-aware one-shot minimum-norm gauge
into the *initialization*, not the update rule. Detail in
[gauge-fix-oscillation.md](../reports/gauge-fix-oscillation.md) (the
distilled report this log summarises).

## Result

Every gauge-fixing variant was worse than baseline — more oscillatory,
slower, or both. Hard gauge fixing fights the sparse mask dynamics: it
forces useful atom-strength adaptation into the sparsified composition
factor and creates cross-optimizer-state transport problems.

The clean production recipe is now: official Aurora on all parameters,
UNTF init, one-shot minimum-norm CP gauge init, gauge-invariant
sparsifier importance `|C_ka| * ‖L_a‖ * ‖R_a‖`, projection of masked
`C` mass + matching optimizer state, and the one-piece `smooth_log`
support schedule with `γ = √2`.

## Learning

The robust lesson is narrower than the original framing: sparsification
should be gauge-aware even when the optimizer is not. The fix lives in
importance scoring and masked-state projection (structural), not in the
update rule (algebraic). Hard quotients of a representation symmetry
buy nothing if the *training signal* downstream is symmetry-blind.

## Follow-ups

- Drop the hard-gauge thread. Future optimizer ideas must beat the
  documented baseline (Aurora + UNTF + minimum-norm CP init + gauge-
  invariant sparsifier + smooth-log) before promotion.
- Keep CP-Aurora as a research artefact only: `cpaurora`,
  `cpaurora_diag`, `cpaurora_sym` remain routable for ablations.
- Removed from the active code path: hard unit-gauge Muon/CP-Muon
  variants, balanced-gauge factorised variants, `tn_cheap`, custom
  trust-region updates on `C`.

## Surprises

One real bug fell out: gradient momentum buffers were initially
transported in the *wrong direction* under a gauge change. Gradients
are covectors, so they transform with the inverse parameter basis
change. Fixing that reduced oscillation amplitude — but the corrected
hard-gauge optimizer was still worse than Aurora. A useful caution,
not a reason to keep the implementation alive.
