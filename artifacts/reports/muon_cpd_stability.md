# MuonCPD — stability assessment

Honest read of the intrinsic-CPD optimizer (MuonCPD and its Aurora-row-uniform
variant AuroraCPD) after a session of failed composite training. The TL;DR is
that we have a beautiful idea, a tight implementation, and exactly one regime
where it has been demonstrated to work — and that regime hides the conditioning
question that determines whether the method is fundamentally sound or just lucky.

The numerical evidence here is run-from-scratch on synthetic factors, not lifted
from the partial training traces. Reproducible script: see `tmp/muon_cpd_diag.py`
generated in the same session.

## 1. What the method is

For a CPD `T = Σ_r a_r ⊗ b_r ⊗ c_r`, perturbing factor `A` by `δA` changes the
tensor by `δT = Σ_r δa_r ⊗ b_r ⊗ c_r`. Pulling back the ambient Frobenius norm
onto the `A`-fiber gives a non-Euclidean metric:

    ‖δA‖²_M  =  tr(δAᵀ δA · M)         M = (BᵀB) ⊙ (CᵀC)         (R×R, PSD)

`M` is the **Khatri-Rao Gram** — the local metric on the `A`-fiber. Columns
indexing big `M_{rr}` are stiff (small perturbation produces big `δT`).

The LMO under this metric over the spectral-norm unit ball is one line of algebra:

    ΔA  =  polar(g · M^{−1/2}) · M^{−1/2}

We never form `M^{−1/2}`. Both applications are evaluated implicitly as a
degree-`k` Chebyshev polynomial in `M̂` (spectrum rescaled to [-1, 1]) acting on
g.

## 2. Where this lives in the literature

| paper | what they do | relation |
|---|---|---|
| Carroll-Chang / Harshman 1970 (ALS for CPD) | Normal equations: `(BᵀB ⊙ CᵀC) · A = M₍₁₎ · (C ⊙ B)` | The matrix on the LHS is **exactly** our `M`. ALS = solve the natural-gradient step under the M-metric via Cholesky. |
| Sorber-Van Barel-De Lathauwer 2013 (trust-region CPD) | `min ‖δA‖_M ≤ Δ` Gauss-Newton step | Same M, regularized Newton inside the M-ball. Not LMO. |
| Keller Jordan 2024 (Muon) | `ΔA = -polar(g)` — spectral-LMO | The "outer" Muon step we wrap. |
| Amsel et al. 2024 (Polar Express) | Iteration-dependent NS coefficients tuned for 5 polar iters | What we use inside the polar. |
| Tilde 2024 (Aurora) | Wraps Muon with `pp_iterations` rounds of log-space row-leverage uniformisation | The Aurora variant. |

**Where MuonCPD sits**: it's the spectral-LMO step under ALS's M-metric. ALS
uses the metric to take a full natural-gradient step (Cholesky-solve the normal
equations). Muon uses no metric but constrains to the spectral-norm ball.
MuonCPD does both: M-whitens, then polar-LMO inside the whitened space, then
M-unwhiten. As far as I'm aware this exact combination is new. The closest
predecessor is Sorber et al.'s trust-region CPD which uses the same M but with
Gauss-Newton, not LMO.

The "intrinsic Muon" framing — pull back the spectral-norm constraint along the
factor map — is principled and reusable. The same construction would give an
intrinsic Muon for any layered map whose Jacobian we can compute (CPD is just the
cleanest case).

## 3. The conditioning question is everything

The M-LMO is only as good as our ability to apply `M^{−1/2}`. We compute it via
a degree-`k` Chebyshev polynomial. The classical error bound for a degree-`k`
Chebyshev approximation of `x^{−1/2}` on `[a, b]` is

    error  ≲  qᵏ             q = (√κ − 1)/(√κ + 1)         κ = b/a

The Chebyshev coefficients are designed for `[eps_M, λ_max]` where `eps_M` is
the ridge we add to `M`'s diagonal. So `κ_design = λ_max / eps_M`.

### 3.1 Measured Chebyshev relative error vs κ and degree

(Numerical experiment, R=256, random-rotated PSD M with linear spectrum.)

| κ | k=3 | k=5 | k=10 | k=20 |
|---:|---:|---:|---:|---:|
| 10² | 0.25 | **0.15** | 0.04 | 0.01 |
| 10³ | 0.56 | 0.47 | 0.31 | 0.14 |
| 10⁵ | 0.96 | 0.95 | 0.91 | 0.84 |
| 10⁷ | **0.997** | **0.996** | 0.99 | 0.98 |

The numbers are crisp. **At κ ≥ 10⁵ no practical degree saves you**: degree-20
Chebyshev still has 84% error at κ=10⁵, and at κ=10⁷ the approximation is
effectively the identity — the optimiser is doing `polar(g · I) · I = polar(g)`
plus noise. At κ ≤ 10² any degree from 5 up is fine.

### 3.2 What determines κ in practice

`λ_min(M)` is the load-bearing question. Three regimes from the same numerical
test:

**At orthogonal init** (Composite, R=16k, d_model=1024, d_latent=8192):

| M | λ_min | λ_max | κ |
|---|---:|---:|---:|
| M_A (composition) | 2.8e-3 | 5.2e-3 | **1.84** |
| M_B (left) | 2.6e-2 | 3.7e-2 | **1.42** |
| M_C (right) | 2.6e-2 | 3.7e-2 | **1.44** |

All three are ridiculously well-conditioned. The eps_M ridge is irrelevant.

**With the Sparsifier active** (random mask over C at varying support, M_left =
`G_A ⊙ G_C`):

| support | λ_min | λ_max | κ | dead C-columns |
|---:|---:|---:|---:|---:|
| 1.0 | 1.1e-1 | 1.5e-1 | 1.4 | 0 |
| 0.5 | 5.0e-2 | 7.8e-2 | 1.6 | 0 |
| 0.1 | 7.6e-3 | 1.9e-2 | 2.5 | 0 |
| 0.01 | 1.2e-4 | 3.5e-3 | **30** | 0 |
| 0.001 | 0 (singular) | 1.5e-3 | **κ_design** | **518 / 4096** |

At the target training support of `0.001`, M is **exactly singular** because
hundreds of columns of C are fully zeroed by the per-entry top-k mask. The
ridge `eps_M` is now load-bearing, and it determines κ_design directly:

| eps_M | κ_design when M is singular |
|---:|---:|
| 1e-7 (yaml default) | **10⁷** |
| 1e-4 | 10⁴ |
| 1e-2 (plan-doc default) | **10²** |
| 1e-1 | 10 |

Cross-reference with the Chebyshev table: **the yaml's eps_M=1e-7 puts us at
κ=10⁷ during composite training, where Chebyshev k=5 has 99.6% error.** The
"37% error" claim that appears in the code's comments holds only at eps_M=1e-2
on this κ.

### 3.3 Why MuonCPD nonetheless works on Quadratic

Quadratic disables the Sparsifier (`sparsify` returns `[]`). C never gets
masked; its columns stay rank-full throughout training; `λ_min(M)` stays well
above zero. `eps_M` is never reached; κ stays in the 1-100 range; Chebyshev k=5
gives 15-37% pointwise error which is well within the polar's natural slack.

This explains the apparent success of every existing MuonCPD checkpoint: each
of them was trained on Quadratic. We have **zero evidence** that MuonCPD works
in the regime where M-conditioning becomes load-bearing.

## 4. Empirical map of this session

| setup | sparsifier | κ(M) regime | outcome | mse @ step |
|---|---|---|---|---|
| MuonCPD-k5 Quadratic α=0 (prior) | OFF | 1-2 | ✅ stable, fast | 0.314 @ 1024 |
| AuroraCPD Quadratic α=0 (killed @ 372) | OFF | 1-2 | ✅ stable, descending | 0.337 @ 372 |
| MuonCPD Composite α=0.3 (this session, killed @ 253) | ON | → 10⁷ as anneal progresses | ⚠️ mse bouncing 0.46-0.62, not diverging | 0.465 @ 253 |
| AuroraCPD Composite α=0.3 (this session, killed @ 60) | ON | → 10⁷ | ❌ loss climbing 0.7 → 0.8 in 30 steps | — |
| AuroraCPD Composite + Sparsifier-mask-enforce hack | ON | → 10⁷ | ❌ worse (loss 0.7 → 1.8 in 100 steps) | — |

The reason muon_cpd bounces while aurora_cpd diverges is amplitude: Aurora's pp
loop forcibly spreads update mass uniformly across rows, so the artifacts in
M^{−1/2} produced by bad Chebyshev approximation get *evenly distributed*
across all R-columns of the update — including columns the sparsifier has
declared dead. Plain polar leaves row leverages non-uniform so the artifacts
self-attenuate somewhat. Same root cause, two amplitudes.

## 5. The fundamental conflict, stated cleanly

The M-LMO and the per-entry Sparsifier disagree on the geometry:

* **M-metric says**: "moving in direction r costs `M_{rr}`. If `M_{rr}=0`, you
  can move infinitely far for free." The Chebyshev approximation tries to
  compute the corresponding `(eps_M)^{-1/2}` amplification, fails, produces
  noise of unknown magnitude.
* **Sparsifier says**: "column r is dead — never use it." Operationally this
  means: zero gradient at masked entries, zero contribution to forward.

The two can't be reconciled by tuning eps_M alone. With small eps_M, the
amplification blows up. With large eps_M, the M-metric stops being the M-metric
and starts being `M + eps·I` — equivalent to Tikhonov-regularising the LMO, at
which point most of the M-metric's advantage over plain Muon is gone.

The principled fix is **projection onto the alive subspace**:

  M_alive = P · M · P,    P = diag(column-alive indicator)

Chebyshev applies to `M_alive` (well-conditioned, no fake λ_min from ridge).
Updates only land on `alive` rows of left/right; the rest are frozen this step.
This is what ALS effectively does — deflate dead columns before solving the
normal equations. It costs ~5 lines in the optimizer but couples it to the
sparsifier's mask.

## 6. Stability — what tolerances have we tested?

| knob | range tested | result |
|---|---|---|
| init | orthogonal | works |
| α (Hoyer) | 0 (Quadratic only) | works |
| Sparsifier support | 1.0 (off) | works |
| Sparsifier support | <1.0 | **fails** |
| width R | 4k, 16k | works at both (in the working regime) |
| lr (`muon_lr`) | 0.03 | works |
| momentum | 0.95 | works |
| eps_M | 1e-7 (yaml) | works *because κ stays small in the working regime* |
| eps_M | other values | **untested** |
| Chebyshev k | 5 | works in the working regime |
| k other values | **untested** |
| weight_decay | 0, 1e-3 | both fine on Quadratic; wd=1e-3 not the cause of composite instability (verified by ablation) |

That's a *very* thin tolerance map. The optimizer has been validated in one
corner of its hyperparameter space.

## 7. The test plan I'd want before claiming this works

Ordered by signal-per-GPU-second. **(A)-(C) are cheap (single 1024-step run
each, ~25 min on a 4080)**. (D)-(E) are deeper and design-touching.

**(A) eps_M sensitivity, Quadratic α=0** — re-run the MuonCPD-k5 PoC at
`eps_M ∈ {1e-7, 1e-4, 1e-2, 1e-1}`. The current working regime has κ ≈ 2 so M
should be insensitive to eps_M. **If it isn't, something else is going on that
we don't understand.** Empirical sanity check on the central claim that
"eps_M is just a safety floor."

**(B) Chebyshev degree sensitivity, Quadratic α=0** — sweep
`CHEB_DEGREE ∈ {3, 5, 10}`. Tests whether the polar's natural slack absorbs
even high-error Chebyshev outputs. If k=3 gives the same final mse as k=10,
the method is *very* tolerant; if not, we know which regime drives the
benefit.

**(C) Logging κ(M) every step in a normal training run** — cheap (just an
`eigvalsh` per factor every N steps, or use the already-computed `λ_max` and
add a `λ_min` power-iter-on-`M^{-1}` style estimate). Direct evidence of how
the M-spectrum evolves during real training in *every* regime we run.
Without this we are flying blind.

**(D) MuonCPD on Composite with Sparsifier OFF** — set
`sparsifier.support=1.0` with `kind=composite, α=0.3`. Tests the M-metric on
the composite architecture without the sparsifier interference. If this
diverges too, the M-metric breaks on something other than just the sparsifier;
if it works, the diagnosis is confirmed and the projection fix (§5) is the
right next step.

**(E) Projection-onto-alive-subspace MuonCPD** — implement the `P·M·P`
sparsifier-aware variant. ~10 LOC in `_prepare_msqrt` and the step body. Test
on Composite α=0.3. Pass/fail tells us whether the conditioning fix is the
*whole* story or whether the sparsifier's discrete decisions are fundamentally
incompatible with continuous-optimiser preconditioning.

## 8. Session log: three failed fixes

§5–§7 above were three successive attempts to localise the
problem to the Composite + Sparsifier interaction. All were empirically refuted
at small scale. Tabulated for the record so the next person doesn't retread them:

| attempt | what it tried | outcome |
|---|---|---|
| Sparsifier zeros underlying weight at masked positions | forces `W_under == W_eff` every step | aurora_cpd on Composite α=0.3 *diverged faster* with this on (1.078 → 1.803 over ~70 steps). Monotone mask-shrink killed feature-discovery. Reverted. |
| `mask_fn` on optimizer update | zero composition's update at masked entries | superseded before clean measurement; same conceptual problem as above. |
| `effective_weights_fn` (M built from parametrize-wrapped weight) | makes M's null space agree with the actual forward operator | small-scale 5-seed test, decisively worse: final loss 0.28 → 0.94, tail σ 0.03 → 1.0, on structured low-rank data with both `muon_cpd` and `aurora_cpd`. Theoretical prediction was that this should *help* — empirical disproof. Reverted. |

The user pointed out the deeper framing the entire arc missed:

> "It's just a convergence and stability thing, not necessarily sparsity related."

i.e., MuonCPD's stability problem is intrinsic to *MuonCPD-as-an-optimiser*,
and the Sparsifier just makes it more visible by amplifying whatever the
underlying issue is. So §5–§7 were treating a symptom that happens to surface
under sparsity; the disease itself is upstream of sparsity.

## 9. The actual diagnosis (M-metric ≠ AE-Hessian)

The deep observation. MuonCPD's update step

  `ΔA = -lr · polar(g_A · M_A^{-1/2}) · M_A^{-1/2}`

is the spectral-LMO under the metric `M_A = (BᵀB) ⊙ (CᵀC)`. **`M_A` is exactly
the Gauss-Newton Hessian for the pure-CPD reconstruction loss `‖T − T*‖²_F`** —
the metric is the literal pullback of Frobenius from `T`-space to `A`-space.
For pure CPD, this is the natural Newton-Krylov-style preconditioner; the
LMO is principled.

But our training objective is **not** pure CPD reconstruction. Composite AE
minimises `‖xxᵀ − x̂x̂ᵀ‖²_F` where `x̂x̂ᵀ = Σ_k h_k · B_k` and `h = composition(left(x) · right(x))`.
The Hessian of this loss `H_AE` is *not* the Khatri-Rao Gram. It involves
expectations over activation correlations, the bilinear preprocessing path,
and the per-token weighting that the AE-form-reconstruction loss imposes.

So **MuonCPD treats `M` as if it were the curvature of the loss it's
optimising. It isn't.** The mismatch between `M` and `H_AE`:

- is small when activations are well-explained by the AE's bilinear structure
  (e.g. early in training when factors are isotropic, or in the Quadratic
  setting where the bilinear structure is dominant and no Sparsifier disrupts it);
- grows when factors specialise, when the Sparsifier carves out specific
  composites, or when activation statistics deviate from "uniform low-rank";
- shows up as **per-step over- or under-shoot of the true Newton direction**,
  which the optimiser then has to undo on the next step. Hence: stability noise
  even on Quadratic; outright divergence on Composite where the mismatch is
  largest and Aurora's row-uniform amplifies the wrong-curvature step.

This is consistent with every empirical fact we have:
- Plain Muon trains everything (no curvature assumption, just spectral-norm
  constraint).
- MuonCPD-on-Quadratic descends to mse 0.314, same as Aurora-on-Quadratic
  (close enough to the Newton step that the win is *speed*, not final loss).
- MuonCPD-on-Composite has visible per-step noise; AuroraCPD-on-Composite
  diverges. Both are downstream of the same `M ≠ H_AE` issue, with Aurora's
  pp-loop amplifying the mismatch.

## 10. Five candidate mechanisms for the convergence noise

Even granting §9, several specific mechanisms can deliver "MuonCPD takes
wrong-curvature steps". A proper diagnostic separates these:

**M1 — Wrong-Hessian LMO (the §9 mechanism).** Theoretical work: derive `H_AE`
for the Composite AE loss on a small case, eigendecompose, compute angle to
`M`. Quantifies the per-step misdirection.

**M2 — Two `M^{-1/2}` applications compound Chebyshev error.** The LMO applies
`M^{-1/2}` twice (whiten → polar → unwhiten). Each application has relative
error `ε ≈ q^k` where `q = (√κ − 1)/(√κ + 1)`. At `eps_M=1e-7` and `κ` of any
near-singular `M`, ε is so close to 1 that the update is essentially noise.
Read existing κ trajectories from any prior wandb muon_cpd run — predicted
correlation: κ spikes align with step-magnitude / loss spikes.

**M3 — Jacobi-style update with cross-factor coupling.** All three factor
updates use Grams computed from start-of-step parameters. ALS uses
Gauss-Seidel — each factor sees the latest others. Jacobi can oscillate when
the cross-factor coupling is strong, which is exactly when M is anisotropic
(and MuonCPD has the most to offer over plain Muon). Theoretical: write down
the Jacobi iteration matrix for a 3-factor toy and check spectral radius.

**M4 — Momentum buffer staleness under evolving M.** Buffer accumulates raw
gradients; M is recomputed each step. A direction in the buffer was "right"
under last-step's M, may be wrong under current M. For Muon this is a
non-issue (no M). For MuonCPD, potential source of overshoot when factors
specialise fast. Test: ablate `momentum=0` vs 0.95 on a future GPU run.

**M5 — bf16 polar on extreme-singular-value inputs.** When `M` is
near-singular and ridge binds, `g · M^{-1/2}` can have wildly amplified
singular values. PE NS coefficients were paper-tuned for moderate inputs;
on extreme inputs they may fail to contract. Test: log SV distribution of
`_polar(whitened)` output on a few steps.

## 11. Bottom line

- **The math is correct for pure CPD reconstruction. It's an *approximation*
  for our AE training objective**, and the approximation error is the source
  of the convergence noise. This is structural, not implementation.
- The three fixes attempted this session were *all* symptom treatments. None
  addressed the M-vs-H_AE mismatch.
- The implementation as it currently stands (with `effective_weights_fn`
  reverted, `AuroraCPD` shipped, κ logging in place) reflects the working
  knowledge: MuonCPD on Quadratic is fine; MuonCPD on Composite is unsolved.
- The next move, if anyone returns to this, is the theoretical work on M1
  (derive `H_AE`, quantify the mismatch) and on M3 (Jacobi spectral analysis).
  Both produce concrete predictions. Empirical follow-up — M2's κ
  correlation, M4 momentum ablation, M5 polar SV distribution — needs GPU
  access and instrumented runs.
- Aurora wins where it's been tested (`composite-x16-b8-a3e-1-aurora_pp4`,
  Quadratic + AuroraCPD ran cleanly until killed). That's what we know works.

## 12. Final design (post-discussion)

The user's empirical conclusion: **applying any polar-based Muon variant —
plain Muon or MuonCPD — to the composition matrix is wrong on sparsified
composite AEs**. The bilinear factors `(left, right)` benefit from Muon-like
preconditioning; the composition matrix does not. Composition goes through
AdamW; `(left, right)` go through MuonCPD/AuroraCPD with the composition's
Gram as a read-only **context** for the M-metric.

This is consistent with §9: the M-metric is the right curvature for the
bilinear-form pair, but the composition matrix sits at a different level of
the AE's loss graph (it's an output projection, not a bilinear factor of
`xxᵀ`), so the CPD geometry doesn't apply to it cleanly.

### API shape

`MuonCPD`/`AuroraCPD` now take **two factors** to update (left, right) and
**one context** (composition tensor reference). The context is read fresh
at every `step()` so it tracks AdamW's updates. Construction:

```python
MuonCPD(
    factors=[(left.weight, 0), (right.weight, 0)],
    context=(composition.weight, 1),
    lr=cfg.muon_lr,
    eps_M=cfg.muon_cpd_eps_M,
)
```

### Chebyshev hyperparameter sweet spot

The user's directive: deterministic algorithm (no adaptive κ — works better
with compiled graphs), don't drop passes, stay close to Muon's spirit. The
only knob in play is `eps_M`, which directly controls `κ(M) ≤ λ_max / eps_M`.

Chebyshev convergence: error ≤ `q^k` with `q = (√κ - 1)/(√κ + 1)`. At fixed
`CHEB_DEGREE = 5` (Muon-like — Muon uses 5 NS iterations for its polar):

| eps_M (assuming λ_max ~ 1) | κ | q | error @ k=5 | regime |
|---:|---:|---:|---:|---|
| 1e-7 (prior default) | 10⁷ | 0.9994 | 99.7% | useless — output ≈ identity |
| 1e-4 | 10⁴ | 0.98 | 90% | barely whitens |
| 1e-3 | 10³ | 0.94 | 72% | weak |
| **1e-2 (new default)** | **10²** | **0.82** | **37%** | **Muon polar's slack band** |
| 1e-1 | 10 | 0.52 | 4% | tight, but distorts the metric |
| 1.0 | 1 | 0 | 0 | M ≈ I, the LMO degenerates to plain polar |

`eps_M = 1e-2` is the deterministic-but-fast sweet spot:
- 37% per-application error matches Muon's own polar slack (Muon's NS
  produces singular values in `[0.5, 1.5]` — that's ~50% slack on the
  whitening identity);
- two applications stack to ~74% but in practice composition (their action
  on g) doesn't compound multiplicatively because polar normalisation in
  between bounds intermediate magnitudes;
- bigger `eps_M` distorts the M-metric away from the pure-CPD pullback that
  the LMO was derived under, which is the very thing that makes MuonCPD
  worth more than plain Muon.

### Bumping `CHEB_DEGREE` would be the next dial

If wallclock per training step is acceptable, going to `CHEB_DEGREE = 10`
at `eps_M = 1e-2` drops Chebyshev error from 37% to 14% — tighter than the
polar's slack, so the M^{-1/2} approximation is no longer the bottleneck.
Cost: doubles the Chebyshev GEMM count per factor (still 2 applications per
step, just degree-10 each). Stays deterministic. Reasonable next experiment.

### Out of scope

- Adaptive `k` / adaptive `eps_M` per-step — explicitly ruled out (graph
  determinism for `torch.compile`).
- Dropping one `M^{-1/2}` application — explicitly ruled out (stay close
  to Muon's polar-then-unwhiten geometry).
- Re-introducing the third factor (composition) into MuonCPD's update set
  — disproven empirically.
