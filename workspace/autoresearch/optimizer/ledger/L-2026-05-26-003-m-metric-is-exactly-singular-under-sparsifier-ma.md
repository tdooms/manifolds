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
