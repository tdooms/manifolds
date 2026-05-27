## L-2026-05-26-005: Hard CP gauge-fix fights the sparse mask dynamics

**Observed**: Every hard gauge-fixing optimiser variant tested
(unit-gauge Muon/CP-Muon, balanced-gauge factorised, `tn_cheap`,
custom trust-region on C) was worse than baseline Aurora — more
oscillatory, slower, or both — in the sparsified Composite regime.
The forced gauge pushes useful atom-strength adaptation into the
sparsified composition factor.

**Context**: see
[../../artifacts/experiments/2026-05-23-gauge-fix-oscillation.md](../../../artifacts/experiments/2026-05-23-gauge-fix-oscillation.md).

**Why it might matter**: axis-1 level-3 (gauge-aware) proposals that
*hard-fix* the gauge during optimisation are ruled out by this
result. Soft gauge-awareness — initialisation gauges, gauge-invariant
importance scoring, masked-state projection — does help (currently
in the baseline). Future level-3 proposals should be *soft* or
*projective* (live in the quotient space without forcing a
representative).

**Status**: exploited (the soft moves are already in baseline)

**Linked attempts**: —

### Phase-0.5 seeds (post-critique ideation)

A second pass after the user's "these seem mid, not at all math-inspired"
critique. The original L-001..L-005 catalogued the *blockers* surfaced by
prior experiments. L-006 corrects a false symmetry proposal; L-007..L-010
catalogue structural observations the current optimisers either ignore or
already quotient.
