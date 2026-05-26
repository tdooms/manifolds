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
prior experiments; these L-006..L-009 catalogue exploitable *symmetries*
of the BAE the current optimisers don't see.

## L-2026-05-27-006: Antipodal symmetry of the loss; odd-in-x gradient is noise

**Observed**: `xxᵀ = (-x)(-x)ᵀ`. The reconstruction target is even in
x, hence the loss `‖xxᵀ - Σ_k h_k B_k‖²_F` is even in x. The gradient
`∇_θ loss(x)` decomposes into an even-in-x component (the signal —
contributes to learning the dictionary atoms in expectation) and an
odd-in-x component (orthogonal to the loss surface in expectation,
pure gradient noise).

**Context**: structural — derives directly from the target being a
symmetric outer product. Same identity makes the model ignore sign:
`f(x)` and `f(-x)` produce the same represented form (the model is
sign-blind).

**Why it might matter**: Aurora computes one gradient at x and uses
the whole vector — including the odd component. The variance of the
per-step update has an unnecessary contribution from this odd noise.
Averaging gradients at `(x, -x)` is the *projection onto the
signal subspace* — exact in expectation, cheap in compute (one extra
forward+backward per batch).

**Status**: unexploited

**Linked attempts**: —

## L-2026-05-27-007: Gauge fibre is a direction Aurora moves along without effect

**Observed**: L-001 says `(L_j, R_j) → (s·L_j, R_j/s)` is a symmetry.
At any point `(L, R)`, the *infinitesimal* gauge direction is
`(L_j, -R_j)` (the generator of the `s = e^t` flow). Aurora's polar
step on (L, R) does not project out this direction; the (L, R)
update has a component along `(L_j, -R_j)` that, by L-001, does
zero work on the represented form B_j.

**Context**: structural; one-line derivation from L-001. Distinct
from L-005 (which says hard-fixing the gauge across optimizer
steps is bad): this is a *per-step instantaneous projection*, not a
constraint across steps.

**Why it might matter**: the gauge-fibre component is wasted per-
step gradient magnitude. Projecting it out before applying the polar
LMO recovers exactly that magnitude as signal-direction motion.
Closed form: `α_j = (g_L · L_j - g_R · R_j) / (‖L_j‖² + ‖R_j‖²)`,
then `g_L ← g_L - α_j · L_j`, `g_R ← g_R + α_j · R_j`. One inner
product per atom, ~5 LOC inside `aurora()`.

**Status**: unexploited

**Linked attempts**: —

## L-2026-05-27-008: Analytic atom Gram `K_kk = ‖B_k‖²_F` is closed-form atom importance

**Observed**: `K = Cᵀ(LLᵀ ⊙ RRᵀ)C` is the model's own analytic
kernel (vision-tensor-algorithms, five-matmul polarisation). Its
diagonal `K_kk = ‖B_k‖²_F` is the closed-form per-atom magnitude
— no empirical Gram, no per-element state, no running statistics.

**Context**: structural; identity from `vision-tensor-algorithms`
"the kernel trick" section. The K diagonal is already trivially
computable in any forward pass (`(C @ ((L @ L.T) * (R @ R.T)) @ C.T).diag()`),
but no current optimizer reads it.

**Why it might matter**: per-atom learning rate
`η_k = η · K_kk^{-α}` with α ∈ [0, 1/2] is a natural-gradient-
flavoured preconditioner that uses only the model's own structure
— satisfies the framework's "no empirical Gram" invariant. α=0
recovers plain Aurora; α=1/2 is the natural Riemannian scale on
the atom orbit volume.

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

### Round-by-round entries

(empty; populated by the curator role per round)
