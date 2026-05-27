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
