# Composite-AE Gauss-Newton Hessian — closed form, Kronecker ceiling

**Status**: succeeded (derivation), negative (preconditioner search)
**Date**: 2026-05-18 &nbsp; **Git**: `b022ed2` &nbsp; **Branch**: `cp-aurora`

## Hypothesis

The Khatri-Rao Gram `M = (LLᵀ ⊙ R_W R_Wᵀ)` — MuonCPD's "intrinsic" metric
— is a reasonable approximation to the Composite AE's true Gauss-Newton
Hessian, good enough to act as a structured preconditioner.

A previous training run (`optimizer=muon_cpd muon_cpd_use_data_gram=true`)
diverged immediately, and a quick autograd sanity check showed the
proposed Hessian formula captured only ~10% of the true GN-Hessian mass.
The question this experiment closes: is *any* Kronecker-style
approximation good enough?

## Method

Derived the closed-form GN Hessian of the Composite AE from first
principles, with `H_L = E[T1ᵀT1] + 2·sym(E[T1ᵀT2]) + E[T2ᵀT2]` and
each term given in closed form. The methodological bar: a result is not
established until its closed form matches `torch.autograd.functional.jacobian`
to a sampling-noise-only residual (relative Frobenius ≲ 1/√B for some `B`).

Compared five Kronecker-style preconditioners by **cosine similarity to
the true `H_L`**: MuonCPD, `data_gram` sandwich, Shampoo, K-FAC, and the
analytic "Kron-only" envelope. Full derivation and tables in
[composite_ae_hessian.md](../reports/composite_ae_hessian.md).

## Result

The true `H_L` has **irreducibly non-Kronecker structure** on the data
axis: terms like `R_{W,p,c} R_{W,q,c'}` produce outer-product structure
that no Kronecker factorisation captures. The empirical envelope:

- All Kronecker-implementable approximations cap at **~0.91 cosine**.
- The user's promotion bar was **cosine > 0.95**.
- No Kronecker-implementable approximation reaches the bar.

Full `H_L` requires non-Kronecker memory (infeasible at production scale)
or Pearlmutter HVPs (5–10× per-step cost; explicitly ruled out by user).

The negative result is structural: it survives the sphere-normalisation
of `x` in production (4th-moment Isserlis structure is identical up to
constants) and the GN vs full-Hessian distinction (the dropped term
doesn't change the rank-axis non-Kron structure).

## Learning

Three transferable claims:

1. **The Hessian-preconditioner direction is closed for Composite AE.**
   Don't try to write the true GN Hessian as a clean Kronecker product;
   §4–§5 rule it out on the verified empirical envelope.
2. **Cosine is not convergence rate.** A preconditioner with cosine 0.85
   and magnitude ratio ≈ 1 can outperform one with cosine 0.95 and ratio
   0.3 — the actual decision criterion is "preconditioner improves
   training mse vs MuonCPD by ≥σ", which is downstream of the cosine
   measurement.
3. **Methodological standard worth keeping**: closed form is not "done"
   until autograd confirms it to sampling-noise residual. The 10% claim
   from the original training failure was wrong by an order of magnitude,
   and only autograd cross-check exposed it.

## Follow-ups

Pivot the optimizer line to ablations orthogonal to Hessian
preconditioning, ranked by signal-per-GPU-hour:

- **Run #6 (whitened input)**: changes `E[xxᵀ]` which appears in the
  4-moment Isserlis expansions; could alter the Kronecker ceiling.
  Worth running.
- **Run #11 (spectral-conditions init)**: changes parameter magnitudes,
  alters the cosine alignment between Kron-truncation and true H.
  Cheap to test.
- **Run #8 (Hoyer-only)**: removes the sparsifier discontinuity, smooths
  the loss landscape, may allow current MuonCPD to converge to lower
  mse without needing a better preconditioner.

Closes the [2026-05-18-muon-cpd-stability](2026-05-18-muon-cpd-stability.md)
"M1 — derive H_AE" follow-up.

## Surprises

- **The data_gram formula was off by 10×, not 10%.** The original
  autograd sanity check used a relative-Frobenius bound that's
  permissive at moderate rank; the proper full derivation showed the
  proposed Hessian formula captured ~10% of the true GN mass, not
  ~90%. The methodological lesson: "agrees within tolerance ε" depends
  hard on the chosen norm and rank — always verify against full autograd
  ground truth, not a coarse Frobenius bound.
- **Sphere normalisation doesn't change the structural conclusion.**
  Production L2-normalises `x` (uniform on sphere), and the natural worry
  was that the Isserlis-only Gaussian assumption would break the cosine
  estimates. It doesn't: the rank-axis structure of every piece is
  identical up to scalar constants. The Kron ceiling is robust.
- **The 0.95 cosine bar was a heuristic, not a decision criterion.**
  Going through the derivation made it concrete that cosine alone
  doesn't predict preconditioner performance — magnitude ratio matters
  at least as much. Worth carrying this forward to the next
  preconditioner pitch.
