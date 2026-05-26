# Proposal queue

The Phase-0.5 starter queue: pre-staged proposals that span both axes
of the framework, ranked by **ready-to-run tier**. Round N's ideator
either pops one of these or generates a fresh proposal anchored on a
new ledger entry; the skeptic still gates everything.

This file is the queue, not the history. `attempts.md` is the
history; `ledger.md` is the durable learning.

## How to use the queue

For each proposal:

- Read the proposal block.
- **Skeptic pass** — dispatch a fresh `doubter` subagent with the
  9-item checklist from `context.md` § "Skeptic's checklist" as the
  evaluation criteria. The proposal's `skeptic_precheck` field
  records my own walkthrough; the live doubter pass either confirms
  it (REVISE → APPROVE) or finds the gap I missed.
- **Runner pass** — `python orchestrator.py r<NNN> P-XXX`.
- **Curator pass** — dispatch a fresh `gardener` subagent with the
  attempts.md row + experiment log + current ledger.md, ask it to
  update the ledger.

## Tier 1 — runs as-is on existing code

These exercise existing `optimizer:` choices in `train.yaml`. Use
them to validate the harness end-to-end and establish the Aurora
baseline anchor before any code-modifying proposal.

### P-000: Aurora baseline (round-0 calibration)

```yaml
proposal_id: P-000
ideator_anchor: baseline-anchor (not axis-1 or axis-2)
hydra_overrides:
  optimizer: aurora
ledger_refs: []
framework_position:
  axis_1_level: 1 (per-matrix)
  axis_2_norm: spectral
framework_justification: |
  Not a research proposal — establishes the (mse, density) anchor
  every later proposal is judged against. Run this BEFORE any K=2
  ideator round so Pareto-dominance has a baseline pair to compare
  to. Result feeds into context.md § "Multi-objective metric".
predicted_direction: |
  Anchor. Magnitude prediction: mse ≈ 0.35–0.40 at 512 steps
  (extrapolation from the 1024-step canonical 0.352).
skeptic_precheck: BYPASS (calibration, not subject to the 9 checks)
implementation_effort: zero
```

### P-001: cpaurora_diag — diagonal Kron ablation

```yaml
proposal_id: P-001
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora_diag
ledger_refs: [L-2026-05-26-002, L-2026-05-26-004]
framework_position:
  axis_1_level: 2 (per-factor)
  axis_2_norm: spectral
framework_justification: |
  L-002 caps any Kron preconditioner at ~0.91 cosine vs the true
  Hessian. cpaurora_diag is the cheapest Kron (per-atom scalar
  s_a = ‖C_·a‖·‖R_a‖), no R×R Grams, runs at Aurora speed. Tests
  whether the off-diagonal Khatri-Rao coupling is load-bearing
  vs the diagonal-only approximation. If diag matches full
  cpaurora on mse, the off-diagonal terms aren't doing work.
  Density: per-atom scaling shouldn't disturb Hoyer (no
  per-element state), but the diagonal preconditioner may
  slightly slow the sparsifier mask anneal — predict density
  flat to slightly higher (less sparse) than baseline.
predicted_direction: |
  mse: ≈ baseline (the diagonal captures most of the win if the
       Kron approximation is dominantly diagonal)
  density: slightly higher (less sparse) than baseline
  Pareto vs baseline: non-comparable likely; lex-fallback picks
  whichever has lower mse
skeptic_precheck: APPROVE (cites L-002, L-004; addresses both signals)
implementation_effort: zero
```

### P-002: cpaurora — full Kron pullback

```yaml
proposal_id: P-002
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora
ledger_refs: [L-2026-05-26-002, L-2026-05-26-003, L-2026-05-26-004]
framework_position:
  axis_1_level: 2 (per-factor)
  axis_2_norm: spectral
framework_justification: |
  The full Kron sandwich `polar(g · M^{−½}) · M^{−½}` with
  Chebyshev applied to M = (LᵀL) ⊙ (CᵀC). Tests whether the off-
  diagonal coupling buys anything vs P-001. Per L-003, M may go
  singular under the sparsifier — observable as κ(M) → 10⁷ during
  the anneal phase. Predict mse slightly lower than P-001 in the
  pre-anneal phase, then bouncing as κ blows up.
  Density: the M-metric preconditioner shouldn't change the Hoyer
  trajectory directly; the sparsifier anneal is unchanged.
predicted_direction: |
  mse: similar to P-001 early, possibly worse late (κ explosion)
  density: ≈ baseline
  Pareto vs baseline: probably dominated by P-001 if the diag
  ablation is faithful
skeptic_precheck: APPROVE (cites three ledger entries; addresses both signals)
implementation_effort: zero
```

### P-003: cpaurora_sym — symmetric pullback

```yaml
proposal_id: P-003
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora_sym
ledger_refs: [L-2026-05-26-001, L-2026-05-26-002]
framework_position:
  axis_1_level: 2 (per-factor)
  axis_2_norm: spectral (under the symmetric quadratic-form metric)
framework_justification: |
  The full (R·d_m) symmetric pullback metric, matvec-based
  Chebyshev. Per the docstring, ~2–3× the cost of cpaurora; tests
  whether the *symmetric* projection of the M-metric captures the
  Hessian's structure better than the storage-form M of P-002.
  Hooks into L-001 (the gauge invariance) — the symmetric form
  lives in the quotient, so this is implicitly axis-1 level-3
  partial. Density: the symmetric form respects the antipodal
  symmetry of xxᵀ; predict similar density to baseline.
predicted_direction: |
  mse: marginal improvement over P-002 in well-conditioned regime;
       same failure mode under the sparsifier
  density: ≈ baseline
skeptic_precheck: APPROVE
implementation_effort: zero
```

## Tier 2 — small focused code change (one session each)

Each exploits a specific ledger entry with a targeted intervention.
Implementation effort listed; runner should land the change as a
focused commit before invoking the harness so the experiment log
cites a clean git ref.

### P-004: Polar Express coefficient swap in `polar()`

```yaml
proposal_id: P-004
ideator_anchor: axis-2 (norm)
hydra_overrides: {}                  # no Hydra override; code change
ledger_refs: []                      # greenfield axis-2 probe
framework_position:
  axis_1_level: 1 (per-matrix)
  axis_2_norm: polar-express (still spectral LMO; faster polynomial)
framework_justification: |
  Same spectral-norm LMO as Muon; swap the Newton-Schulz
  coefficients in `bae.aurora.polar` for the Polar Express
  schedule (arxiv:2505.16932). Empirically faster convergence per
  iter — fewer iterations to reach the same singular-value spread,
  meaning each step uses less compute or each step is more
  spectrally accurate at fixed compute. No ledger exploit; this
  is a baseline axis-2 probe to calibrate "norm choice" cost in
  the BAE regime independent of the geometry axis.
  Density: same LMO, same expected density trajectory.
predicted_direction: |
  mse: ≈ baseline or marginal improvement; the win is wall-clock,
       not loss
  density: ≈ baseline
implementation_effort: ~15 LOC swap in `bae.aurora.polar`. Vendored
  Polar Express coefficient tables are in the arxiv paper appendix.
skeptic_precheck: REVISE (no ledger ref → mark "greenfield axis-2
  probe" explicitly to satisfy check 9; otherwise APPROVE)
```

### P-005: Per-step soft gauge projection

```yaml
proposal_id: P-005
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: aurora
  gauge_period: 32                   # new param; needs train.py support
ledger_refs: [L-2026-05-26-001, L-2026-05-26-005]
framework_position:
  axis_1_level: 3 (gauge-aware, SOFT)
  axis_2_norm: spectral
framework_justification: |
  L-001 says the BAE atoms are CP-gauge invariant; L-005 says HARD
  gauge fixing fights the sparsifier mask. The exploit is SOFT
  gauge-awareness: call `bae.analysis.forms.canonicalize(ae)`
  every `gauge_period` steps as a projection (not inside the
  update rule). The intermediate steps drift along the gauge
  fibre; the periodic projection re-anchors without forcing the
  representation. Tests whether the soft form captures the
  geometric benefit without the L-005 anti-pattern.
  Density: gauge projection redistributes mass between L, R, C
  but the represented form (and density) is invariant by L-001.
predicted_direction: |
  mse: slight improvement (less wasted optimiser motion on gauge
       fibre) if L-005 anti-pattern doesn't bite at gauge_period=32
  density: ≈ baseline (invariant by L-001)
implementation_effort: ~10 LOC in train.py loop:
  `if step % cfg.gauge_period == 0: canonicalize(autoencoder)`.
  Optional: gradient buffers (Aurora's momentum) need to be
  transformed under the gauge change per the L-005 historical
  note; failing to do so is the source of the historical bug.
skeptic_precheck: APPROVE (cites two ledger entries; addresses both
  signals; explicitly distinguishes from L-005 hard-gauge)
```

### P-006: Alive-subspace projection in cpaurora

```yaml
proposal_id: P-006
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora_alive            # new optimizer variant
ledger_refs: [L-2026-05-26-003, L-2026-05-26-004]
framework_position:
  axis_1_level: 2 (per-factor) with structural projection
  axis_2_norm: spectral
framework_justification: |
  L-003: M = (BᵀB) ⊙ (CᵀC) is exactly singular under the
  sparsifier at support=0.001 because hundreds of C-columns are
  fully masked. The §5 fix from muon-cpd-stability: project onto
  the alive subspace before Chebyshev. M_alive = P · M · P with
  P = diag(column-alive indicator from the Sparsifier). Updates
  only land on alive rows of L/R; the rest are frozen this step.
  This is what ALS effectively does (deflate dead columns before
  solving normal equations).
  Density: alive-only updates don't touch the dead atoms, so the
  sparsifier's discrete decisions are preserved. Expect density
  to track the sparsifier's anneal schedule cleanly.
predicted_direction: |
  mse: should fix the cpaurora bouncing in the post-anneal regime
       (L-003 failure mode). Strong predicted improvement vs P-002
       in the sparsified regime.
  density: cleaner anneal trajectory (no preconditioner-induced
       leak into dead columns)
implementation_effort: ~10 LOC in `bae.cp_aurora.CPAurora.step`:
  build P from the Sparsifier's mask (passed in or accessed via the
  parametrize-aware accessor), apply P · M · P, project the update
  through P before applying.
skeptic_precheck: APPROVE (cites L-003, L-004; addresses both
  signals; specifies which gauge is being removed (the
  dead-column subspace))
```

## Tier 3 — research implementations (multi-session)

Listed for completeness; not on the queue until Tier 1 + Tier 2
have surfaced their findings.

### P-007: Nuclear-norm LMO on (L, R)

```yaml
proposal_id: P-007
ideator_anchor: axis-2 (norm)
ledger_refs: [L-2026-05-26-002]
framework_position:
  axis_1_level: 1 (per-matrix)
  axis_2_norm: nuclear (Scion, arxiv:2502.07529)
framework_justification: |
  Per L-002 the Kron ceiling is structural; pure axis-1 won't
  break it. Try moving on axis-2 instead: nuclear-norm LMO
  concentrates update mass on the top singular direction,
  matching the rank-1 atom structure of the BAE dictionary. This
  is the most theory-motivated axis-2 move given the BAE's CP
  structure.
implementation_effort: substantial. Need `lmo_nuclear(G)`:
  power-iteration top singular vector + outer product;
  replace polar(G) with this in an Aurora variant.
```

### P-008: Modular Duality per-layer norm

```yaml
proposal_id: P-008
ideator_anchor: axis-2 (norm)
ledger_refs: []
framework_position:
  axis_1_level: 1 (per-matrix)
  axis_2_norm: modular (per-param-group choice)
framework_justification: |
  Per arxiv:2410.21265, the norm is a per-layer free parameter
  that width-transfer preserves. Plausible split for the BAE:
  L/R get spectral (rank-uniformity matches rank-1 atom claim);
  C gets max-row-sparse (∞→2 LMO) to bias toward sparsifier-
  friendly atoms; biases get Frobenius. The framework's "modular"
  norm is exactly this surface.
implementation_effort: large. Need per-param-group norm dispatch
  inside the Aurora step; partial overlap with the existing
  CP-aware param routing.
```

## Notes on queue coverage

**Axis-1 (geometry) is well-covered** by Tier 1 (P-001/P-002/P-003 at
level 2) and Tier 2 (P-005 at level 3, P-006 at level 2 + alive
projection).

**Axis-2 (norm) is under-covered** in the ready-to-run tier — every
Tier 1 proposal sits at axis-2 spectral because that's all
`train.yaml` exposes today. P-004 (Polar Express) is the cheapest
axis-2 probe to land first; P-007/P-008 are the research moves.

The K=2 multi-ideator design will be **degenerate for the first ~2
rounds** (both ideator-A and ideator-B will anchor on axis-1
because that's where the proposals live). The first real K=2 round
where the anchors meaningfully differ is when P-004 ships.

This is the right place to surface the gap rather than paper over
it: the framework promised axis-2 coverage; only one axis-2 probe
is queued to start. Future ideator rounds should prefer adding
axis-2 proposals over yet more axis-1 ones.
