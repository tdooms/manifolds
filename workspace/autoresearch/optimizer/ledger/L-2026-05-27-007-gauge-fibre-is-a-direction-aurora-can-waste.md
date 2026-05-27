## L-2026-05-27-007: Gauge fibre is a direction Aurora can waste

**Observed**: L-001 contains at least two scale gauges. The narrow
two-factor gauge is `(L_j, R_j) → (s·L_j, R_j/s)` with `C` unchanged.
The broader CP-storage gauge is
`L_j → p·L_j, R_j → q·R_j, C_:j → C_:j/(pq)`. At any point `(L, R)`,
the infinitesimal generator of the narrow gauge is `(L_j, -R_j)`.
Aurora's per-matrix polar step does not project this direction out.

**Context**: structural; one-line derivation from L-001 plus the
`balance_cp_gauge_` implementation. Distinct from L-005: hard-fixing a
representative across optimizer steps fights the sparse mask, while a
per-step tangent projection only removes wasted gradient component.

**Why it might matter**: projecting out the narrow fibre before applying
the LMO can recover step magnitude for represented-form motion. Closed
form:
`α_j = (g_L · L_j - g_R · R_j) / (‖L_j‖² + ‖R_j‖²)`, then
`g_L ← g_L - α_j · L_j`, `g_R ← g_R + α_j · R_j`. This projection needs
paired access to `L` and `R` gradients; it cannot live inside the
single-matrix `aurora()` helper.

**Status**: unexploited

**Linked attempts**: —
