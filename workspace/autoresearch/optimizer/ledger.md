# Ledger: tensor-aware optimisers for BAE

The durable artefact of this autoresearch run. Identities, symmetries,
and exploitable structural observations about the BAE optimisation
landscape.

A ledger entry is a *statement about the problem*, not a tweak. A
hyperparameter that worked is NOT a ledger entry. A symmetry the loss
exhibits IS a ledger entry. The distinction is whether the observation
generalises beyond this specific run.

## Entry schema

```markdown
## L-YYYY-MM-DD-NNN: <one-line name>

**Observed**: <what was noticed, in framework primitives>
**Context**: <attempt id, file:line if applicable, derivation if applicable>
**Why it might matter**: <what it would unlock if exploited>
**Status**: unexploited | partial | exploited
**Linked attempts**: <list of attempt ids that used or attempted to use this>
```

## Entries

### Phase-0 seeds (surveyor)

These are pre-loaded so round 1's ideator has structure to cite.
Sourced from the existing experiment logs under
[../../artifacts/experiments/](../../../artifacts/experiments/) and from the
surveyor's lit review.

## L-2026-05-26-001: BAE atoms are CP-gauge invariant

**Observed**: The bilinear atom `B_j = (L_j ⊗ R_j + R_j ⊗ L_j) / 2` is
invariant under `L_j → s·L_j, R_j → R_j/s` for any `s ∈ ℝ \ {0}`. The
composition matrix `C_jk` absorbs no residual; the represented form is
unchanged. The forward pass `f = (Lx) ⊙ (Rx)` is *not* gauge-invariant
(it scales as `s · s^{-1} = 1` only after the Hadamard), but `B_j` and
the recon target are.

**Context**: `vision-tensor-algorithms`; the `canonicalize()` routine in
[../../src/bae/analysis/forms.py](../../../src/bae/analysis/forms.py) is the
explicit gauge fix.

**Why it might matter**: any update that doesn't sit in the gauge
quotient is doing wasted motion along the gauge fibre. A geometry-level-3
proposal that projects out the `L_j, R_j` co-scaling direction before
applying its norm-bound is a natural axis-1 move.

**Status**: partial (`cp_gauge_init=true` exploits at init; no
optimiser exploits it per-step)

**Linked attempts**: —

## L-2026-05-26-002: Composite-AE Hessian has irreducibly non-Kron data-axis structure

**Observed**: The closed-form GN Hessian
`H_L = E[T1ᵀT1] + 2·sym(E[T1ᵀT2]) + E[T2ᵀT2]` contains
`R_{W,p,c} R_{W,q,c'}` outer-product terms that no Kronecker
factorisation captures. Empirical cosine envelope: every
Kron-implementable preconditioner caps at ~0.91 vs true `H_L`.

**Context**: derived from first principles, every term verified
against `torch.autograd.functional.jacobian` to sampling-noise residual.
See [../../artifacts/experiments/2026-05-18-composite-ae-hessian.md](../../../artifacts/experiments/2026-05-18-composite-ae-hessian.md).

**Why it might matter**: rules out "find the best Kronecker
preconditioner" as a fruitful axis-1 direction. A genuinely better
direction either (a) accepts the Kron ceiling and explores axis-2
norm choices on top of a Kron base, or (b) exploits some symmetry
(L-001, L-003) to reduce the non-Kron mass before approximating.

**Status**: unexploited (negative result; bounds the search)

**Linked attempts**: —

## L-2026-05-26-003: M-metric is exactly singular under sparsifier mask

**Observed**: For Composite at production sparsifier `support=0.001`,
the Khatri-Rao Gram `M = (BᵀB) ⊙ (CᵀC)` has hundreds of zero columns
(corresponding to fully-masked C-columns) and is therefore
exactly singular. Chebyshev approximation of `M^{−½}` is 99.6%
relative error at `κ = λ_max / eps_M = 10⁷` (yaml default
`eps_M = 1e-7`).

**Context**: empirical, `support ∈ {1.0, 0.5, 0.1, 0.01, 0.001}`
sweep; numerical conditioning measured per regime. See
[../../artifacts/experiments/2026-05-18-muon-cpd-stability.md](../../../artifacts/experiments/2026-05-18-muon-cpd-stability.md).

**Why it might matter**: any geometry-level-2 (per-factor) proposal
that depends on a clean `M^{−½}` is broken in the sparsified Composite
regime. Either project onto the alive subspace (`M_alive = P·M·P`,
`P = diag(column-alive indicator)`) — natural axis-1 move — or
abandon Kron preconditioning in this regime and choose a different
axis-2 norm.

**Status**: unexploited

**Linked attempts**: —

## L-2026-05-26-004: M-metric is not the AE-loss Hessian

**Observed**: The Khatri-Rao Gram `M = (BᵀB) ⊙ (CᵀC)` is the
Gauss-Newton Hessian of *pure CPD reconstruction* `‖T − T*‖²_F`. The
Composite AE optimises `‖xxᵀ − Σ_k h_k B_k‖²_F`, whose Hessian
`H_AE` involves activation-correlation expectations and the bilinear
preprocessing path. `M ≠ H_AE` even in the well-conditioned regime
where the Chebyshev approximation is accurate.

**Context**: derivation against the closed-form `H_L` of L-002;
empirical fact: MuonCPD on Quadratic descends to mse 0.314 (same as
Aurora on Quadratic), MuonCPD on Composite shows per-step noise.

**Why it might matter**: the source of MuonCPD's "bouncing" failure
mode is structural, not numerical. The right framing of any
"intrinsic Muon for BAE" proposal must address whether the chosen
metric is the AE-loss curvature or just the CPD reconstruction
curvature. A geometry-level-2 proposal that pulls back the *AE-loss*
Jacobian (not the CPD-loss Jacobian) is a different and legitimate
move that hasn't been tried.

**Status**: unexploited

**Linked attempts**: —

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

## L-2026-05-27-006: Antipodal symmetry is already quotiented

**Observed**: `xxᵀ = (-x)(-x)ᵀ`, and the implemented Composite encoder
also satisfies `encode(x) = encode(-x)` because `(Lx) ⊙ (Rx)` is
unchanged when both factors flip sign. The loss and parameter gradients
are therefore already even in `x`.

**Context**: structural; verified against the code path in
`Autoencoder.loss_fn` and `Composite.encode`. This corrects the earlier
Phase-0.5 claim that the gradient contains a removable odd-in-`x` noise
component.

**Why it might matter**: any proposal that averages gradients at
`(x, -x)` is a doubled-compute no-op unless a future architecture adds
an odd path. The right use of this identity is as a diagnostic: gradients
at `x` and `-x` should match up to numerical noise. If they do not, the
model or loss broke sign blindness.

**Status**: exploited (the architecture already quotients antipodal input
sign)

**Linked attempts**: P-007 rejected pre-run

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

## L-2026-05-27-008: Analytic latent Gram diagonal is structural but not free

**Observed**: `K = C(LLᵀ ⊙ RRᵀ)Cᵀ` is the model's analytic latent
kernel. Its diagonal `K_kk = ‖B_k‖²_F` is a closed-form per-latent
magnitude: no empirical Gram, no running statistics, no per-element
optimizer state.

**Context**: structural; identity from `vision-tensor-algorithms` and
the Composite reconstruction formula. The earlier proposal wrote the
orientation as `Cᵀ(LLᵀ ⊙ RRᵀ)C`, which is the wrong shape for the
latent Gram in this codebase.

**Why it might matter**: per-latent scaling by `K_kk^{-α}` might equalise
represented-form step sizes. The catch is computational: forming
`LLᵀ ⊙ RRᵀ` at production rank is a large rank-by-rank object, and
forming full `K` is worse. Any proposal exploiting this identity must
name a blocked diagonal contraction and explain which parameter axis it
rescales. Otherwise it is structurally interesting but not runnable.

**Status**: unexploited

**Linked attempts**: —

## L-2026-05-27-009: k-permutation symmetry creates landscape plateaus

**Observed**: the loss `‖xxᵀ - Σ_k h_k B_k‖²_F` is invariant under
any permutation `π` of the k index (with corresponding permutation
of C-rows and h-entries). The dictionary atoms come from a *set*,
not a sequence.

**Context**: structural; group-theoretic.

**Why it might matter**: the loss landscape has `d_latent!` equivalent
basins related by permutation. Saddle points connect them; gradient
flow can spend time navigating between basins. Random initialisation
breaks the symmetry but does so *non-uniformly* — different atoms
get different initial gradients per seed, so seed-to-seed variance
includes the contribution of which atom gets "the easy direction"
first. An optimizer that respects k-permutation equivariance (every
operation commutes with permutation of k) would have lower seed-to-
seed variance and might avoid the saddle navigation.

**Status**: unexploited (every existing optimizer happens to be
k-equivariant in its update rule, but the *initialisation* breaks
it; the saddle navigation cost is real)

**Linked attempts**: —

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
