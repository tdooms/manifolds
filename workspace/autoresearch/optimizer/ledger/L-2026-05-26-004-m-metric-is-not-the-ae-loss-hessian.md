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
