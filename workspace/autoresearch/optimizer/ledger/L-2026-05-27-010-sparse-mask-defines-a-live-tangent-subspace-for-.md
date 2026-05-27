## L-2026-05-27-010: Sparse mask defines a live tangent subspace for C

**Observed**: the Sparsifier registers a binary mask on `C` and projects
both masked weights and matching optimizer state after each step. Aurora,
however, computes a dense polar update before that projection. Any update
component outside the live support is spent by the LMO and then erased.

**Context**: code observation from `Sparsifier.project()` and the Aurora
step. This is distinct from L-003: L-003 is about singular CP metrics from
dead columns; this entry is about wasted update norm on dead entries of
the composition matrix itself.

**Why it might matter**: a mask-aware LMO for `C` could project momentum
and gradients into the live support before the polar step, so update
magnitude is not spent on entries the forward pass cannot see. First
diagnostic: log
`||(1-mask) * aurora_project(g_C)||² / ||aurora_project(g_C)||²` during
the baseline.

**Status**: unexploited

**Linked attempts**: —

### Round-by-round entries

(empty; populated by the curator role per round)
