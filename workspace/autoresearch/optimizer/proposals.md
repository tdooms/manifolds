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

## Tier 1 — runs on canonical or autoresearch-branch code

After the cp_aurora research move (`src/bae/cp_aurora.py` →
`workspace/research/cp_aurora.py`), canonical `train.yaml` exposes
only `optimizer: aurora`. P-000 still runs as-is on canonical code.
P-001 / P-002 / P-003 require the autoresearch branch to re-wire
`workspace/research/cp_aurora` into `train.py`'s optimizer dispatch
(the research code itself stays in `workspace/research/` regardless
of branch).

Use the Tier 1 proposals to validate the harness end-to-end and
establish the Aurora baseline anchor before any code-modifying
proposal.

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
  axis_1_level: 2 (per-factor; symmetric pullback, not gauge quotient)
  axis_2_norm: spectral (under the symmetric quadratic-form metric)
framework_justification: |
  The full (R·d_m) symmetric pullback metric, matvec-based
  Chebyshev. Per the docstring, ~2–3× the cost of cpaurora; tests
  whether the *symmetric* projection of the M-metric captures the
  Hessian's structure better than the storage-form M of P-002.
  This is not a CP gauge quotient move; it removes antisymmetric
  storage energy from the quadratic form. Density: the symmetric
  form respects the sign-blind quadratic target; predict similar
  density to baseline.
predicted_direction: |
  mse: marginal improvement over P-002 in well-conditioned regime;
       same failure mode under the sparsifier
  density: ≈ baseline
skeptic_precheck: REVISE (runnable, but the previous text overclaimed
  quotient/gauge awareness; rerun the skeptic after this narrower
  framing)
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
hydra_overrides:
ledger_refs: []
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
skeptic_precheck: REJECT (optimizer-internals probe with no BAE
  symmetry or ledger entry; no coefficient table specified; no code
  path exists)
```

### P-005: Per-step soft gauge projection

```yaml
proposal_id: P-005
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: aurora
  gauge_period: 32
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
skeptic_precheck: REJECT (periodic canonicalize is hard gauge fixing in
  disguise and re-enters the L-005 failure mode; optimizer state and the
  sparse mask would need covector transport before this is even a fair
  ablation)
```

### P-006: Alive-subspace projection in cpaurora

```yaml
proposal_id: P-006
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora_alive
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
skeptic_precheck: REVISE (plausible structural projection from L-003,
  but `cpaurora_alive` is not implemented/registered and the
  dead-column subspace is not a gauge)
```

## Tier 3 — research implementations (multi-session)

Originally this tier carried two off-the-shelf-norm proposals (nuclear,
modular) which on a second pass were optimizer-soup: they swap an LMO
without engaging the BAE's structure. The framework's "math-first" rule
asks *what symmetry is the current optimiser fighting against?* — the
proposals below are derived from that question, anchored on the
post-critique ledger entries L-006..L-010. Some are now pre-run
rejections; keeping them here prevents the same idea from being
rediscovered as a fresh proposal.

### P-007: Antipodal-averaged gradient (rejected)

```yaml
proposal_id: P-007
ideator_anchor: axis-1 (symmetry diagnostic only)
hydra_overrides:
  optimizer: aurora
ledger_refs: [L-2026-05-27-006]
framework_position:
  axis_1_level: 1 (per-matrix, unchanged; no optimizer change)
  axis_2_norm: spectral (unchanged)
  symmetry_exploit: antipodal input sign
framework_justification: |
  L-006 was corrected: the implemented Composite encoder already
  satisfies encode(x) = encode(-x). Antipodal averaging should
  therefore duplicate the same gradient up to numerical noise.
  This is a diagnostic, not a proposal.
predicted_direction: |
  mse: no change expected
  density: no change expected
implementation_effort: no training run. Optional tiny check:
  compare gradients from x and -x on one batch and assert relative
  difference is numerical noise.
skeptic_precheck: REJECT (false premise; doubled-compute no-op)
```

### P-008: Gauge-quotient projection inside Aurora (exploits L-007)

```yaml
proposal_id: P-008
ideator_anchor: axis-1 (geometry — soft gauge-aware)
hydra_overrides:
  optimizer: aurora_gauge_quot
ledger_refs: [L-2026-05-26-001, L-2026-05-27-007]
framework_position:
  axis_1_level: 3 (gauge-aware), SOFT and INSTANTANEOUS
  axis_2_norm: spectral
framework_justification: |
  L-001: the gauge `(L_j, R_j) → (s L_j, R_j/s)` is a continuous
  symmetry of every represented form B_j.
  L-007: this is the narrow two-factor fibre, not the full
  `(L, R, C)` storage gauge. Aurora's per-matrix polar step does
  not project it out. The structural move:
    α_j = (g_L_j · L_j - g_R_j · R_j) / (‖L_j‖² + ‖R_j‖²)
    g_L_j ← g_L_j - α_j · L_j
    g_R_j ← g_R_j + α_j · R_j
  THEN apply polar to the projected gradient. This is the
  Riemannian projection onto the tangent space of the quotient
  `(L, R) / GL(1)`, before applying the LMO.
  Distinct from L-005 (hard gauge fixing across steps): this is
  a per-step gradient projection, not a constraint on the
  iterates. The model can drift along the gauge fibre freely;
  the optimiser just doesn't waste step-magnitude on it.
  MSE: should improve because *every* per-step update has more
  signal-direction motion at fixed step magnitude. Predict modest
  improvement.
  Density: the represented atom B_j is gauge-invariant (L-001);
  the projection doesn't move it. Density should track baseline.
predicted_direction: |
  mse: lower than baseline; effect compounds over training
  density: ≈ baseline (gauge-invariant by L-001)
implementation_effort: paired optimizer or train-loop gradient hook.
  This cannot live inside `bae.aurora.aurora()`, which only sees one
  matrix at a time. First diagnostic: log the fraction of (g_L, g_R)
  norm removed by the projection under the baseline.
skeptic_precheck: REVISE (best structural proposal, but not runnable as
  written; implementation surface must be paired L/R gradient projection)
```

### P-009: Closed-form K-Gram preconditioning (rejected)

```yaml
proposal_id: P-009
ideator_anchor: axis-1 (geometry, latent-magnitude metric)
hydra_overrides:
  optimizer: aurora_k_gram
  k_gram_alpha: 0.5
ledger_refs: [L-2026-05-27-008]
framework_position:
  axis_1_level: 2 (per-factor or per-latent scale, unresolved)
  axis_2_norm: spectral
  symmetry_exploit: analytic latent magnitude (closed-form Gram diagonal)
framework_justification: |
  L-008: the model's own latent kernel
  `K = C(LLᵀ ⊙ RRᵀ)Cᵀ` has diagonal `K_kk = ‖B_k‖²_F`, the
  analytic per-latent magnitude. No empirical statistic; no per-
  element state. A per-latent scale might equalise represented-form
  step sizes.
  α=0 recovers plain Aurora. α=1/2 was proposed as a natural scale,
  but the proposal has not specified which parameter axis receives it.
  MSE: unknown until the axis and blocked contraction are specified.
  Density: unknown for the same reason.
predicted_direction: |
  mse: no run
  density: no run
implementation_effort: not specified enough. A runnable proposal must
  give a blocked diagonal contraction that never forms full K or the
  full rank Gram at production scale, and it must name whether the
  scale acts on latent rows of C, hidden-rank columns of C, or L/R rows.
skeptic_precheck: REJECT (dimensionally and computationally
  under-specified; keep L-008 as a ledger identity, not a run)
```

### P-010: k-permutation-symmetric initialisation (exploits L-009)

```yaml
proposal_id: P-010
ideator_anchor: axis-1 (initialisation discipline; affects every
                        optimiser downstream)
hydra_overrides:
  init: permutation_symmetric
ledger_refs: [L-2026-05-27-009]
framework_position:
  axis_1_level: not optimiser-level — initialisation-level
  axis_2_norm: spectral (unchanged)
  symmetry_exploit: k-permutation
framework_justification: |
  L-009: the loss is k-permutation-symmetric. Random
  initialisation breaks this symmetry non-uniformly; different
  atoms get different starting gradients per seed; some training
  time is spent on saddle navigation between equivalent basins.
  The structural move: at init, sample every atom's (L_j, R_j)
  from the SAME distribution AND enforce that all (L_j, R_j)
  pairs have the same singular-value spectrum (e.g., all
  unit-norm, all orthogonal initialisations from the same
  rotation group). Then the only seed-dependent symmetry break
  is the rotation, and the rotation is genuinely random rather
  than rank-ordered.
  This is the same kind of "initialise on a symmetry-respecting
  manifold" move that orthogonal init makes for the spectral
  norm — but for the k-axis specifically.
  MSE: should reduce seed-to-seed variance and possibly improve
  the mean (less wasted saddle navigation). The mean effect is
  uncertain; the variance effect is the high-confidence
  prediction.
  Density: at init the Hoyer regulariser doesn't care about
  k-symmetry; predict no effect on density trajectory.
predicted_direction: |
  mse: mean slightly lower OR ≈ baseline; std-over-seeds lower
  density: ≈ baseline
implementation_effort: ~30 LOC in Composite.__init__ (or a new
  init module). Need to think carefully about the C-init too —
  the permutation symmetry includes C, so the init must be
  k-uniform there as well.
  Validation: the existing `vision-tensor-algorithms` skill
  carries the canonical init forms; check whether the current
  UNTF init already satisfies this. If yes, this proposal
  reduces to "verify that UNTF init is k-symmetric" — a small
  test, not a code change.
skeptic_precheck: REJECT (not an optimizer proposal and fails the
  axis-position check; first action is a verification of current UNTF
  and C init, not a training run)
```

### P-011: Masked-support LMO for C (exploits L-010)

```yaml
proposal_id: P-011
ideator_anchor: axis-1 (mask-aware composition update)
hydra_overrides:
  optimizer: aurora_masked_c
ledger_refs: [L-2026-05-27-010]
framework_position:
  axis_1_level: 2 (per-factor, mask-aware)
  axis_2_norm: masked spectral or max-row
framework_justification: |
  L-010: the sparse mask defines the live tangent subspace for C.
  Aurora currently computes a dense polar update and lets the
  Sparsifier erase dead-support components afterward. A masked LMO
  would project C momentum and gradients into the live support before
  the norm-bounded step.
  MSE: should improve if baseline spends substantial update norm on
  dead C entries during or after anneal.
  Density: should be flat to lower because the live support receives a
  cleaner update and the mask churns less.
predicted_direction: |
  mse: lower than baseline only if wasted-update fraction is large
  density: ≈ baseline to lower
implementation_effort: diagnostic first. Log
  `||(1-mask) * aurora_project(g_C)||² / ||aurora_project(g_C)||²`
  under P-000 before implementing a masked optimizer.
skeptic_precheck: REVISE (ledger-backed and promising, but the norm
  choice must be fixed after the wasted-update diagnostic)
```

## Notes on queue coverage

**What's math-inspired vs optimizer-soup.** Round-1 of this queue
(P-001 through P-006, original P-007/P-008) was largely optimizer-soup:
toggle existing `optimizer:` choices, swap NS coefficients, call
canonicalize periodically, project onto an alive subspace. The revised
queue is stricter: P-008 and P-011 are the live structural threads,
P-007/P-009/P-010 are rejected or diagnostic-only records, and P-001..P-003
are code-path ablations.

**Coverage by symmetry exploit** (the right metric for math-inspired
queues, replacing the original 2-axis coverage table):

| Symmetry | Status | Proposal |
| --- | --- | --- |
| CP gauge per atom (L-001/L-007) | revise | P-008; P-005 rejected |
| Antipodal of xxᵀ (L-006) | exploited already | P-007 rejected |
| Analytic latent-Gram diagonal (L-008) | ledger only | P-009 rejected until blocked contraction exists |
| k-permutation (L-009) | diagnostic only | P-010 rejected as optimizer run |
| Sparse C support tangent (L-010) | revise | P-011 diagnostic first |
| Per-atom sign symmetry | unproposed | — |
| Sphere geometry on x (L2-normalised input) | unproposed | — |
| Polarisation identity on the kernel backward (L-002 dual) | unproposed | — |

**Next round's ideators** should be anchored on the unproposed rows of
the table above, not on more axis-1 optimizer variants. The TN-first rule
is the load-bearing one: every proposal must be expressible as an
algebraic tensor contraction on the BAE's structure. Optimizer-internals
proposals that do not engage the structure are out.

**Implementation order from here.** First run P-000 as the Aurora
baseline anchor. Then P-001 can validate the CP-Aurora harness path. The
first math-inspired implementation should be a revised P-008 diagnostic:
measure gauge-fibre gradient fraction under baseline, then implement the
paired L/R projection only if the fraction is nontrivial. P-011 is the
second diagnostic: measure wasted masked-support C update before building
`aurora_masked_c`.

**Honesty about Tier 1.** The cpaurora variants (P-001/P-002/P-003)
remain in the queue because they validate existing code paths. They are
not the math-inspired proposals. P-007, P-009, and P-010 are pre-run
rejections, not sleeping experiments.
