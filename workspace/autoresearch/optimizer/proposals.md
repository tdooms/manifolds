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

Originally this tier carried two off-the-shelf-norm proposals (nuclear,
modular) which on a second pass were optimizer-soup: they swap an LMO
without engaging the BAE's structure. The framework's "math-first" rule
asks *what symmetry is the current optimiser fighting against?* — the
proposals below are derived from that question, anchored on the
post-critique ledger entries L-006..L-009.

### P-007: Antipodal-averaged gradient (exploits L-006)

```yaml
proposal_id: P-007
ideator_anchor: axis-1 (the projection lives in gradient space, but
                        the operation is a symmetry-based correction,
                        not a geometry-level move)
hydra_overrides:
  optimizer: aurora
  antipodal_average: true              # new flag; needs train.py support
ledger_refs: [L-2026-05-27-006]
framework_position:
  axis_1_level: 1 (per-matrix, unchanged)
  axis_2_norm: spectral (unchanged)
  symmetry_exploit: antipodal (NEW DIMENSION — not in the original 2-axis taxonomy)
framework_justification: |
  L-006: the loss is even in x; the odd-in-x component of any
  gradient is orthogonal to the loss surface in expectation —
  pure noise. The fix is the structural projection onto the
  signal subspace: average the gradient at x and at -x. One
  extra forward+backward per batch (~2× per-step cost in
  exchange for halving the per-step gradient variance from this
  source).
  MSE: should improve via variance reduction, particularly in
  early training where the encoder is closer to rotation-
  symmetric and the odd-in-x component is largest. Late training
  the encoder has specialised — the odd component shrinks
  naturally — and the gain is smaller; the experiment will
  measure where the inflection sits.
  Density: the Hoyer regulariser is computed on per-token latents,
  unaffected by gradient averaging on the encoder side. Predict
  density flat to baseline.
predicted_direction: |
  mse: lower than baseline at fixed step count; possibly higher
       at fixed wall-clock (2× per-step cost). Net win depends on
       the variance-reduction magnitude.
  density: ≈ baseline
implementation_effort: ~15 LOC in train.py: second forward+backward
  with negated input, average gradients before opt.step(). Test
  via the gradient-variance log: log `‖g(x) - (g(x) + g(-x))/2‖`
  vs `‖(g(x) + g(-x))/2‖` to quantify the noise reduction.
skeptic_precheck: APPROVE (cites L-006; addresses both signals;
  names which symmetry is exploited; structural not algorithmic)
```

### P-008: Gauge-quotient projection inside Aurora (exploits L-007)

```yaml
proposal_id: P-008
ideator_anchor: axis-1 (geometry — soft gauge-aware)
hydra_overrides:
  optimizer: aurora_gauge_quot          # new optimizer variant
ledger_refs: [L-2026-05-26-001, L-2026-05-27-007]
framework_position:
  axis_1_level: 3 (gauge-aware), SOFT and INSTANTANEOUS
  axis_2_norm: spectral
framework_justification: |
  L-001: the gauge `(L_j, R_j) → (s L_j, R_j/s)` is a continuous
  symmetry of every represented form B_j.
  L-007: the infinitesimal gauge direction at (L, R) is
  `(L_j, -R_j)`. Aurora's polar step on (L, R) doesn't project
  this out; the update has a wasted component along the fibre.
  The structural move (closed-form, per-atom, ~5 LOC):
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
implementation_effort: ~5–10 LOC inside `bae.aurora.aurora()`:
  insert the projection between `nesterov` momentum and the
  `polar()` call. The Aurora pp-loop (row-leverage uniformity)
  still applies, on the projected gradient.
skeptic_precheck: APPROVE (cites two ledger entries; names which
  gauge is being projected; addresses both signals; closed-form,
  no hyperparameter)
```

### P-009: Closed-form K-Gram preconditioning (exploits L-008)

```yaml
proposal_id: P-009
ideator_anchor: axis-1 (geometry — atom-importance metric)
hydra_overrides:
  optimizer: aurora_k_gram                # new variant
  k_gram_alpha: 0.5                       # power of K_kk^{-α}; α=0 ⇒ Aurora
ledger_refs: [L-2026-05-27-008]
framework_position:
  axis_1_level: 2 (per-factor — per-atom learning rate)
  axis_2_norm: spectral
  symmetry_exploit: analytic atom magnitude (closed-form Gram diagonal)
framework_justification: |
  L-008: the model's own kernel
  `K = Cᵀ(LLᵀ ⊙ RRᵀ)C` has diagonal `K_kk = ‖B_k‖²_F` — the
  analytic per-atom magnitude. No empirical statistic; no per-
  element state. Aurora treats every k uniformly; but atoms with
  larger ‖B_k‖² have larger gauge-orbit volume, so a unit step in
  C_·k traverses more represented-form distance than a unit step
  in C_·k' for ‖B_k‖² > ‖B_k'‖². Preconditioning by K_kk^{-α}
  equalises this.
  α=0 recovers plain Aurora. α=1/2 is the natural Riemannian
  scale on the atom-orbit volume (matches the magnitude of the
  symmetry group acting on each atom). α=1 over-compensates and
  would shrink the dominant atoms relatively too much.
  MSE: should improve by equalising per-atom convergence rates;
  smaller atoms get more update, dominant atoms stop being
  over-stepped.
  Density: the precondition is per-k (the latent axis), not
  per-element of any matrix. The Hoyer regulariser sees the same
  latents; predict density flat to slightly improved (less
  domination by the top atoms might give the regulariser a
  cleaner sparsifier signal).
predicted_direction: |
  mse: lower than baseline; magnitude TBD by α
  density: ≈ baseline to slightly improved (Hoyer benefits when
       atom magnitude is more uniform)
implementation_effort: ~20 LOC: compute `K_diag = (C @ ((L@L.T) * (R@R.T)) @ C.T).diag()`
  once per step (cheap — just five matmuls at the right shapes),
  rescale the C-row gradient by `K_diag^{-α}` and the (L, R)
  gradient by the relevant slice. Implementation note: the
  K_diag computation is already a forward-pass primitive; expose
  it as a method on Composite.
skeptic_precheck: APPROVE (cites L-008; satisfies the no-
  empirical-Gram invariant via the model's own analytic kernel;
  addresses both signals; one hyperparameter α with a derived
  natural value of 1/2)
```

### P-010: k-permutation-symmetric initialisation (exploits L-009)

```yaml
proposal_id: P-010
ideator_anchor: axis-1 (initialisation discipline; affects every
                        optimiser downstream)
hydra_overrides:
  init: permutation_symmetric              # new init mode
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
skeptic_precheck: REVISE — needs check 9 satisfied explicitly:
  the proposal exploits L-009 but the implementation might
  reduce to a verification of UNTF init's existing properties.
  Ask the ideator to (a) confirm whether UNTF is k-symmetric and
  (b) if yes, mark this proposal as "verify UNTF, not a new
  init" or drop. If no, the proposal stands.
```

## Notes on queue coverage

**What's math-inspired vs optimizer-soup.** Round-1 of this queue
(P-001 through P-006, original P-007/P-008) was largely optimizer-
soup: toggle existing `optimizer:` choices, swap NS coefficients,
call canonicalize periodically, project onto an alive subspace.
Round-2 (P-007 antipodal / P-008 gauge-quotient / P-009 K-Gram
preconditioning / P-010 k-symmetric init) is structural: each starts
from a named BAE symmetry the current optimiser is blind to, then
derives the operation that exploits it. The framework's "math-first"
rule asks specifically for the latter shape; round-1 didn't pass it
even though every proposal had a `framework_justification` field.

**Coverage by symmetry exploit** (the right metric for math-inspired
queues, replacing the original 2-axis coverage table):

| Symmetry | Status | Proposal |
| --- | --- | --- |
| CP gauge per atom (L-001) | proposed | P-005 (periodic; brute-force), P-008 (instantaneous; structural) |
| Antipodal of xxᵀ (L-006) | proposed | P-007 |
| Analytic atom-Gram diagonal (L-008) | proposed | P-009 |
| k-permutation (L-009) | proposed | P-010 |
| Per-atom sign symmetry | unproposed | — |
| Sphere geometry on x (L2-normalised input) | unproposed | — |
| Polarisation identity on the kernel backward (L-002 dual) | unproposed | — |

**Next round's ideators** should be anchored on the "unproposed"
rows of the table above, not on yet more axis-1 optimizer variants.
The TN-first rule is the load-bearing one — every proposal must be
expressible as a tensor-network operation on the BAE's structure;
optimizer-internals proposals that don't engage the structure are
exactly what the framework excludes.

**Implementation order from here.** P-008 (gauge-quotient) is the
cheapest math-inspired move — ~5 LOC inside `aurora()`, closed
form, no hyperparameter. Land it first as a probe. P-007 (antipodal)
is the next — ~15 LOC in train.py, one hyperparameter (the toggle),
predicts a measurable variance reduction. P-009 (K-Gram) is the
heaviest at ~20 LOC + one continuous hyperparameter. P-010 reduces
to verifying UNTF init's existing properties before anything else.

**Honesty about Tier 1.** The cpaurora variants (P-001/P-002/P-003)
remain in the queue because they validate the harness on existing
code — but they should NOT be cited as the math-inspired proposals;
they're code-path enumeration. The real round-1 of the autoresearch
loop fires P-007 or P-008 as the ideator-A proposal.
