# MuonCPD — stability assessment

**Status**: inconclusive (working in one regime, fails in the target regime)
**Date**: 2026-05-18 &nbsp; **Git**: `b022ed2` &nbsp; **Branch**: `cp-aurora`

## Hypothesis

MuonCPD's intrinsic-CPD update — `ΔA = polar(g · M^{−½}) · M^{−½}` with
`M = (BᵀB) ⊙ (CᵀC)` the Khatri-Rao Gram — is the principled spectral-LMO
under the natural M-metric on the factor fibre. The expectation was that
it would beat plain Muon across the bilinear AE training surface, including
the sparsified Composite regime.

## Method

Compared MuonCPD and its row-leverage-uniform variant AuroraCPD against
the Muon / Aurora baselines on Quadratic (sparsifier off) and Composite
(sparsifier on, support ≈ 0.001). Ran the κ(M) numerical-conditioning
diagnostic on synthetic factors with random masks at varying support.
Cross-checked Chebyshev relative error against κ at degrees k ∈ {3, 5, 10, 20}.
Full numerical detail and tables in
[muon_cpd_stability.md](../reports/muon_cpd_stability.md).

## Result

Three regimes, one method:

| setup | κ(M) | outcome |
| --- | --- | --- |
| MuonCPD-k5 on Quadratic α=0 | 1–2 | ✅ stable, fast (mse 0.314 @ 1024) |
| MuonCPD on Composite α=0.3 | → 10⁷ as anneal | ⚠️ mse bouncing 0.46–0.62, not diverging |
| AuroraCPD on Composite α=0.3 | → 10⁷ | ❌ loss climbing 0.7 → 0.8 in 30 steps |

The Chebyshev approximation of `M^{−½}` is a 99.6% relative-error noise
source at κ ≈ 10⁷ regardless of degree. At the production sparsity
(`support = 0.001`), Composite's `M` is exactly singular — hundreds of
`C`-columns fully zeroed — and the `eps_M = 1e-7` yaml default pushes
κ_design straight to 10⁷.

The deeper diagnosis is upstream of sparsity: `M = (BᵀB) ⊙ (CᵀC)` is the
**Gauss-Newton Hessian of pure CPD reconstruction**, *not* of the AE's
`‖xxᵀ − Σ h_k B_k‖²_F` loss. MuonCPD treats `M` as if it were the
curvature of the loss it's optimising — and it isn't. The mismatch grows
when factors specialise; Aurora's pp-loop amplifies the wrong-curvature
step.

## Learning

Three transferable claims, ranked by load:

1. **An LMO is only as good as its metric pullback matches the actual
   loss curvature.** "Intrinsic Muon" for CPD is principled for pure
   tensor decomposition. The AE objective is not pure CPD, so the
   intrinsic step is an approximation whose error is structural, not
   numerical.
2. **Singularity-of-M is sufficient but not necessary for the bug.** The
   visible failure mode is the κ → 10⁷ + Chebyshev noise interaction
   under the sparsifier, but the underlying `M ≠ H_AE` mismatch is
   present on Quadratic too — it just doesn't dominate there.
3. **Polar-on-the-composition-matrix is wrong.** Composition is an
   output projection, not a bilinear factor of `xxᵀ`; the CPD geometry
   doesn't apply. Composition routes through AdamW; `(left, right)`
   route through MuonCPD/AuroraCPD with composition as a read-only
   context Gram.

## Follow-ups

Theoretical, ordered:

- **(M1)** Derive `H_AE` for Composite on a small case, eigendecompose,
  compute angle to `M`. Quantifies the per-step misdirection. Pre-requisite
  for any further intrinsic-curvature work — see
  [2026-05-18-composite-ae-hessian.md](2026-05-18-composite-ae-hessian.md)
  for the closed-form derivation that landed shortly after.
- **(M3)** Spectral radius of the Jacobi iteration matrix on a 3-factor
  toy: does the cross-factor coupling cause the residual oscillation in
  the working regime?

Empirical, deferred (needs GPU + instrumented run):

- **(A)** `eps_M` sensitivity on Quadratic α=0 — re-run at
  `{1e-7, 1e-4, 1e-2, 1e-1}`; the working regime should be insensitive,
  and if it isn't, something else is going on.
- **(B)** `CHEB_DEGREE ∈ {3, 5, 10}` on Quadratic α=0.
- **(C)** Log κ(M) every step in real runs — `eigvalsh` per factor every
  N steps, cheap.
- **(D)** MuonCPD on Composite with sparsifier off — isolates whether
  the M-metric breaks on the composite architecture independent of the
  mask.
- **(E)** Projection-onto-alive-subspace MuonCPD — `M_alive = P · M · P`
  with `P = diag(column-alive indicator)`. ~10 LOC, tests whether the
  conditioning fix is the whole story or whether the sparsifier's
  discrete decisions are fundamentally incompatible with continuous
  preconditioning.

## Surprises

- **Three "obvious" fixes were all empirically refuted.** Sparsifier
  zeroing the underlying weight, `mask_fn` on the optimizer update, and
  `effective_weights_fn` (M from parametrize-wrapped weight) all *worsened*
  the failure mode. The first diverged faster (1.078 → 1.803 in ~70 steps);
  the third made small-scale 5-seed runs decisively worse (final loss
  0.28 → 0.94 on structured low-rank data). Theoretical prediction was
  the opposite in every case.
- **AuroraCPD diverges where MuonCPD bounces.** Same root cause
  (`M^{−½}` noise), different amplitudes — Aurora's pp loop forcibly
  spreads update mass uniformly across all R-columns including dead
  ones, while plain polar leaves row leverages non-uniform so the noise
  self-attenuates somewhat.
- **The user's reframe**: "It's just a convergence and stability thing,
  not necessarily sparsity related." Three sessions of treating the
  sparsifier as the disease; sparsity is the lens, the `M ≠ H_AE`
  mismatch is the disease.
