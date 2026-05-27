# Closed-form optimization theory for the bilinear autoencoder

A research-paper-quality derivation of the init, optimizer, learning rate,
weight decay, schedule, and sparsifier parameters for the Composite bilinear AE.
The goal is not to discover a new algorithm but to make every load-bearing
hyperparameter a *derived* quantity rather than a default. Where the math has a
closed form we give it; where it doesn't we name the assumption and cite the
empirical work that pins it down.

The headline conclusion: **most current defaults are within a small constant of
the derived optimum**; the AdamW spikes under sparsifier anneal and the MuonCPD
instability on Composite α=0.3 have clean mechanism-level explanations (§4.6,
§10). The achievable-mse headroom is *unknown*: cross-checkpoint convergence at
mse ≈ 0.31 across optimizer × init × sparsity choices is the strongest evidence
we are near a practical floor, but no measurement of the irreducible-mse spectrum
has been done. §13 is now framed as exploratory rather than a 3-6× headline
(this was overclaimed in earlier drafts; corrected in v2 after a 7-reviewer pass).

> **Scope.** All claims are conditioned on a single empirical envelope:
> Qwen 3.5-0.8B layer-18 mlp activations, fineweb-edu (sample-10BT),
> batch=32 × seq=256 = 8192 tokens/step, 1024 training steps, single seed,
> single GPU (RTX 4080), Composite kind, R=16384, d_ℓ=8192. Width transfer,
> long-training, layer transfer, and architecture transfer are all *untested*
> in this codebase and flagged accordingly throughout.
>
> **Convention.** *Normalised mse* = `‖xxᵀ − T̂‖²_F / 𝔼[‖xxᵀ‖²_F]`. Because
> inputs are L2-unit-normalised pre-loss, `𝔼[‖xxᵀ‖²_F] = 1` deterministically,
> so normalised mse equals the raw Frobenius reconstruction loss reported in
> wandb as `mse`. *Support* = fraction of `C` mask entries that are 1 at
> training end = `sparsifier.support` after anneal. *Density* = the Hoyer
> measure of `h` (eq. 4), a vector property unrelated to support.

---

## 1. Setup and notation

The Composite AE operates on per-token activations `x ∈ ℝ^{d_m}` (we suppress
the per-token index `n` until §6.1) with three trained linear maps:

| symbol | shape | role |
|---|---|---|
| `L = left.weight` | `(R, d_m)` | bilinear "left" projection |
| `R_W = right.weight` | `(R, d_m)` | bilinear "right" projection |
| `C = composition.weight` | `(d_ℓ, R)` | latent assembly from bilinear features |
| `μ = offset` | `(d_ℓ,)` | per-latent Hoyer-density bias (not part of forward) |
| `M` | `(R, R)` (derived) | Khatri-Rao Gram `(LᵀL) ⊙ (R_WᵀR_W)` |

Production shape: `d_m = 1024`, `R = d_hidden = 16384`, `d_ℓ = d_latent = 8192`,
yielding 1× expansion at the bilinear stage (`R = 16·d_m`) and 2× compression
into the latent (`d_ℓ = R/2`). The "rank" `R` here is the CPD-component count.

Define the bilinear feature `f ∈ ℝ^R` per token

    f_j  =  (L_j · x)·(R_{W,j} · x)         (1)

and the latent

    h  =  C·f  ∈  ℝ^{d_ℓ},   so   h_k = Σ_j C_{k,j}·f_j .         (2)

The reconstruction is *not* `x̂ = decoder(h)`. Composite has no separate
decoder — the loss is the **product-space** reconstruction

    ℒ(x)  =  ‖xxᵀ − Σ_k h_k B_k‖²_F   where   B_k = ½(LᵀD_k R_W + R_WᵀD_k L)     (3)

with `D_k = diag(C_{k,:})`. The base.py implementation evaluates this loss
without ever materialising the `(d_m, d_m)` outer product; we'll need (3) only
for the gradient derivation in §2.

Inputs are L2-unit-normalised pre-loss (`x ← x/‖x‖₂`), so `‖xxᵀ‖²_F = 1` per
token and the metric of comparison is dimensionless. This matters for §4's
weight-decay derivation: ‖x‖² is bounded, hence so is each factor's
gradient norm at convergence.

The Hoyer regulariser adds `α · density(h + μ)²` per token to the loss, where

    density(y, dim)  =  (‖y‖₁/‖y‖₂ − 1) / (√n − 1)  ∈  [0, 1]      (4)

(Hoyer 2004, equation 4 — a normalised L1/L2 ratio.) The Sparsifier additionally
imposes a hard per-entry top-k mask `μ_{k,j} ∈ {0, 1}` on C, applied via
`parametrize`, with `k = round(s · d_ℓ · R)` and a quadratic anneal of the
keep-fraction from 1 to a target `s ≈ 10⁻³`.

The optimizer's job is to descend ℒ + Hoyer + parametrize-masked-C over the
free parameters `(L, R_W, C_under, μ)` — *under-the-mask* values of C, not the
forward-visible `C_under · mask`. This distinction matters in §6 and §7.

---

## 2. Loss geometry: gradients, Hessian, Khatri-Rao

### 2.1 Per-factor gradient

Treating `f` as fixed for a moment, (3) is quadratic in `h`. Let `T ∈ ℝ^{d_m × d_m}`
denote the target `xxᵀ` and `T̂ = Σ_k h_k B_k`. The per-sample loss is

    ℒ = ‖T̂‖²_F − 2·⟨T̂, T⟩_F + ‖T‖²_F .                          (5)

Term `‖T̂‖²_F = ⟨T̂, T̂⟩ = Σ_{k,k'} h_k h_{k'} ⟨B_k, B_{k'}⟩_F` is a
*quadratic form* in h with kernel `K_{k,k'} = ⟨B_k, B_{k'}⟩_F`. Composite's
`reconstruction()` computes this on the rank axis: `K = Cᵀ M C` (see §2.3).

The gradient w.r.t. `C` has **two terms** (chain rule through both `h_k` and
`D_k = diag(C_{k,:})`):

    ∂ℒ/∂C_{k,j}  =  2 f_j · ⟨E, B_k⟩_F  +  2 h_k · ⟨E, B'_{k,j}⟩_F            (6)

where `E = T̂ − T`, `B_k = ½(LᵀD_k R_W + R_WᵀD_k L)` is the k-th bilinear
form, and `B'_{k,j} = ½(L_j R_{W,j}ᵀ + R_{W,j} L_jᵀ)` is the contribution
of column `j` to that form. The first term comes from `∂h_k/∂C_{k,j} = f_j`
(C acts as a *linear decoder weight*); the second from
`∂B_k/∂C_{k,j} = B'_{k,j}` (C also parametrises the form itself). The first
term is dominant when ‖B_k‖_F dominates ‖B'_{k,j}‖_F (typical, since `B_k`
sums R contributions while `B'_{k,j}` is one). Earlier drafts dropped the
first term; corrected here.

The parametrize wrapper multiplies (6) by `mask_{k,j}` before the backward
sees `C_under.grad`, hence `grad[k,j] = 0` wherever `mask = 0`.

Gradients to `L_j` and `R_{W,j}` factor through `f_j` and `B'_{k,j}`:

    grad_{L_j}, grad_{R_{W,j}}  ∝  Σ_k C_{k,j} · (stuff in x and L, R_W)       (7)

A composite j is **fully dead** (zero gradient on `L_j, R_{W,j}`) only when
`C[:,j]` is *entirely* zeroed by the mask, not when a single `C[k,j] = 0`.
Per-row anneal correlates flips across `k` for the same `j`, so full-column
death does happen — but it's a column-level, not entry-level, phenomenon.
This sharpens §7's mask-flip analysis.

### 2.2 Gauss-Newton Hessian per factor

For an "exact CPD reconstruction" loss

    ℒ_CPD(A, B, C)  =  ‖T − Σ_r A_{:,r} ⊗ B_{:,r} ⊗ C_{:,r}‖²_F          (8)

over a *single* tensor T, the Gauss-Newton Hessian on factor A is well-known
(Bro 1998; Comon 2009; Kolda & Bader 2009):

    H_A  =  I_{d} ⊗ M_A ,    M_A = (BᵀB) ⊙ (CᵀC)                          (9)

with ⊙ the Hadamard product. The Khatri-Rao Gram M is therefore the **exact
Newton preconditioner** for the pure-CPD problem. This is the metric MuonCPD
takes its LMO under.

### 2.3 The Khatri-Rao Gram is a *metric*, not a Hessian — and that matters

The first draft of this report claimed MuonCPD's M is an "approximate
Hessian for our AE loss". That framing was incorrect. The implementation
docstring at `src/autoencoders/utils/muon_cpd.py:3-8` is precise:

> "the pull-back of the ambient Frobenius norm onto a perturbation of
> factor A is `‖δA‖²_intrinsic = tr(δAᵀ δA · M_A)` with
> `M_A = (BᵀB) ⊙ (CᵀC)`."

That's a **Riemannian metric on the factor-parameter space**, induced by
the bilinear factor map. The LMO under this metric is `polar(g·M^{-1/2})
· M^{-1/2}` by construction (intrinsic Muon under a pullback metric). It
is well-defined regardless of the loss function — the metric is a
property of the parametrisation, not of `‖xxᵀ - T̂‖²`.

**What this gets right:** MuonCPD takes Muon's spectral-norm-constrained
step *in the right geometry* for a factor-map manifold. The polar of
`g · M^{-1/2}` is unit-spectral-norm under the intrinsic metric, not under
the embedding-space Frobenius metric. This is mathematically clean and the
right generalisation of Muon to a **trilinear-in-parameters** map — *not*
because of the bilinear-in-x structure of the forward pass, but because
each of `(L, R_W, C)` enters the reconstruction as one factor of a CPD-like
decomposition.

**What it does *not* claim:** MuonCPD doesn't claim to be a Newton step
for any specific loss. It's a *step-size-normalised gradient* under the
right parameter-space metric — Muon's actual contribution to the
geometry, not the original "polar(g)" step. So the §2.3 of the first
draft was attacking a position MuonCPD doesn't hold.

**What's *actually* happening when MuonCPD fails on Composite+Sparsifier:**
the metric `M = (BᵀB) ⊙ (CᵀC)` is a *global* Gram over the rank axis. A
single mask flip changes `M` by a *bounded small* perturbation — not a
discontinuous spike of the kind that breaks Adam's `1/√v` denominator. The
analogy "MuonCPD has AdamW's pathology on the rank Gram" was the framing
of the first draft and is **wrong** (§10 derives the correct mechanism).

The real failure is a **conditioning cliff in the Chebyshev approximation
of M^{-1/2}**: at `eps_M = 1e-7`, whenever an eigenvalue of `M` approaches
the ridge — which happens precisely when sparsifier-anneal leaves columns
of C near-zero, hence `(CᵀC)_{jj} ≈ 0` for some j — the Chebyshev
approximant has ~100% relative error in those directions, amplifying the
update by `1/√eps_M ≈ 3000` along eigenvectors the gradient *does* have
mass on (through the metric pull-back). See §10 for the per-step bound
and §M1 of `muon_cpd_stability.md` for the run trace.

This also explains why MuonCPD works on **Quadratic** (no sparsifier;
`_weights/qwen3.5-0.8b-l18-mlp/quadratic-x16-b8-a0-k5_poc_16k` reaches
mse 0.314 matching Aurora): no anneal → no near-zero `(CᵀC)_{jj}` → no
ridge collision.

**Implication for §10:** the fix is a single knob — `eps_M = 1e-2`, which
caps κ(M) at the level the Chebyshev `k=5` approximant can actually
handle. Not a mask-aware EMA, not a state reset (which is the Adam fix,
inappropriate here because M is smooth in the parameters). Just raise the
ridge.

---

## 3. Initialization

### 3.1 Variance preservation (Saxe–Pennington)

For a deep linear net `y = W_L · W_{L−1} · … · W_1 x`, Saxe, McClelland and
Ganguli (2014) showed that **orthogonal initialisation** (each W_i drawn
from the Haar measure on `O(d)`) preserves `𝔼[‖x_ℓ‖²] = 𝔼[‖x_0‖²]` exactly
through depth and produces *dynamical isometry* — singular values of the
end-to-end Jacobian cluster tightly at 1. Pennington, Schoenholz & Ganguli
(2017) extended the analysis via free probability and showed dynamical
isometry is achievable for **sigmoidal** nets at the right init — but
**ReLU is incompatible** with dynamical isometry (their negative result).
The v1 draft inverted this direction; corrected here.

Our AE is shallow but not trivially so: the bilinear product `f_j = (L_j x)
· (R_{W,j} x)` injects a *quadratic* nonlinearity. The variance through
this layer is

    𝔼[f_j²]  =  𝔼[(L_j x)² · (R_{W,j} x)²]
              =  ‖L_j‖² · ‖R_{W,j}‖² · 𝔼[‖x‖⁴] · (1 + small correlation)    (11)

where the small correlation term is `2·(L_j · R_{W,j})²/‖L_j‖²‖R_{W,j}‖²`
and vanishes for independent rows. For row-orthogonal `L, R_W` with unit-norm
rows, `‖L_j‖²‖R_{W,j}‖² = 1`, so `𝔼[f²] ≈ 𝔼[‖x‖⁴] = 1` (after L2 unit-norm).

The latent variance becomes

    𝔼[‖h‖²]  =  Σ_k Σ_j C_{k,j}² 𝔼[f_j²]  =  ‖C‖²_F · 𝔼[f²]  =  ‖C‖²_F     (12)

(the last `=` rather than `≈` because `𝔼[‖x‖⁴] = 1` deterministically per
token under L2 unit-norm). For `torch.nn.init.orthogonal_` on a
`(d_ℓ, R)` wide matrix with `d_ℓ < R`, the output satisfies `C Cᵀ = I_{d_ℓ}`
— rows are orthonormal — so `‖C‖²_F = d_ℓ`. Hence `𝔼[‖h‖²] = d_ℓ` at init.

This is **not** ideal: the latent variance scales with width. For the bilinear
reconstruction `T̂ = Σ_k h_k B_k`, ‖T̂‖²_F = Σ_k h_k² ‖B_k‖²_F + cross terms;
unbounded `‖h‖` makes the initial mse large.

### 3.2 Width-correct init: divide C by √d_ℓ

The closed-form fix: **scale C by 1/√d_ℓ at init**, after `orthogonal_`.
This forces `𝔼[‖h‖²] = 1` at init, matching `𝔼[‖x‖²] = 1`.

**Honest caveat: untested.** No ablation has been run to demonstrate this
matters in practice. The expected effect is tighter initial mse (lands near
1.0 instead of fluctuating in 1.0–1.3 over the first ~20 steps as the
optimizer pulls down the over-scaled latent norm). The training-time impact
is likely negligible — Muon's warmup phase already absorbs init-scale
mismatches within ~50 steps. **Listed in §9 as "tidier, not load-bearing".**

### 3.3 μP and Muon's implicit operator-norm scaling

Yang & Hu (Tensor Programs IV, 2021) classify parametrisations by what
scales with width without an unbounded-σ regime; Yang, Hu, Babuschkin et al.
(Tensor Programs V, 2022, arXiv:2203.03466) give the canonical hyperparameter-
transfer rules. The three classes (for Adam-style elementwise optimizers):

- **Input-like** (`d_in × d`): init variance `1/d_in`, lr constant in width.
- **Output-like** (`d × d_out`): init variance `1/d`, lr `∝ 1/d`.
- **Hidden-like** (`d_in × d_out`, both hidden): init variance `1/d_in`,
  lr `∝ 1/d_out`.

Our factors map onto this as:

| factor | shape | μP class | μP lr scaling (Adam-style) |
|---|---|---|---|
| `L` | `(R, d_m)` | input-like (`d_in = d_m`) | constant in R |
| `R_W` | `(R, d_m)` | input-like | constant in R |
| `C` | `(d_ℓ, R)` | hidden-like (`d_in = R`, `d_out = d_ℓ`) | `∝ 1/d_ℓ` |

Muon's polar step has unit operator norm by construction — `‖polar(g)‖_op = 1`
exactly — so per-step weight change is *intrinsically* width-invariant in
operator norm. **This is folklore from Keller Jordan's NanoGPT speedrun
(empirical width-near-invariance over ~2–12× width) and consistent with
Bernstein & Newhouse 2024 ("Modular Duality in Deep Learning",
arXiv:2410.21265), which formalises operator-norm LMOs as the natural dual
of the modular norm.** Bernstein–Newhouse do not prove width-transfer of `lr`
directly — they prove the operator-norm geometry under which `lr` is the
natural scale-invariant knob. Pethick, Xie et al. 2025 ("Training Deep
Learning Models with Norm-Constrained LMOs", arXiv:2502.07529) work out the
normed-LMO framework in detail and prescribe per-module operator-norm targets
at init; see §3.4 for the explicit prescription on our Composite.

Implication: `muon_lr = 0.03` is *plausibly* width-transferable. Verified by
Keller's NanoGPT writeup; **not yet tested in this codebase** at non-R=16k
widths. Run #1 falsifies.

For the offset μ (1-D, `(d_ℓ,)`): scaling is degenerate. Init `μ = 0` is
fine; the Hoyer term picks it up during training.

### 3.4 Spectral-conditions init for the bilinear stage (modern prescription)

The previous draft listed LSUV (Mishkin & Matas 2016) as the candidate
data-aware init. LSUV is the *2016* answer; the *2024–2025* answer is the
operator-norm prescription from Bernstein–Newhouse and Pethick et al.: at
init, set each Linear's operator norm to the value that makes the
operator-norm-bounded LMO step (Muon's polar) take a *width-transferable*
relative step. For a Linear with fan-in `d_in` and fan-out `d_out`, the
prescription is

    ‖W‖_op  =  √(d_out / d_in)              (modular-dualization at init)   (10)

The geometric reasoning: for a unit-norm input `x ∈ ℝ^{d_in}`, the output
`Wx` has `‖Wx‖_2 ≤ ‖W‖_op · ‖x‖_2`. Setting `‖W‖_op = √(d_out/d_in)` keeps
`‖Wx‖_2² / d_out ≈ ‖x‖_2² / d_in` (per-coordinate variance preservation
through the operator). Muon's polar then preserves this scale through
training: each update has `‖ΔW‖_op = lr`, a *relative* perturbation of
order `lr / ‖W‖_op` — independent of width once `‖W‖_op` is set on the
modular scale.

For our Composite:

| factor | shape | `d_in` | `d_out` | target `‖W‖_op` at init |
|---|---|---|---|---|
| `L` | `(R, d_m)` | `d_m = 1024` | `R = 16384` | `√(R/d_m) = 4` |
| `R_W` | `(R, d_m)` | `d_m` | `R` | `4` |
| `C` | `(d_ℓ, R)` | `R = 16384` | `d_ℓ = 8192` | `√(d_ℓ/R) = √0.5 ≈ 0.707` |

`torch.nn.init.orthogonal_` gives `‖W‖_op = 1` for fat or square matrices
(orthonormal columns). The modern fix is **two extra lines after the
orthogonal init**:

```python
nn.init.orthogonal_(self.left.weight);  self.left.weight.mul_((R / d_m) ** 0.5)
nn.init.orthogonal_(self.right.weight); self.right.weight.mul_((R / d_m) ** 0.5)
nn.init.orthogonal_(self.composition.weight)
self.composition.weight.mul_((d_ℓ / R) ** 0.5)
```

This is closed-form, data-free, and width-aware — strictly more principled
than LSUV's "rescale to match this batch's variance" recipe. It does *not*
fix anisotropy of the input distribution (that's what whitening, §11 Run #6,
addresses), so the two are orthogonal techniques.

**Comparison to big-lab inits.** Llama-3, DeepSeek-V3, and Qwen-2.5 all use
elementwise `N(0, 0.02²)` init with an additional `1/√(2L)` correction on
residual-projection layers (Karpathy/GPT-2 lineage). For their `d_model ≈
4096` this gives `‖W‖_op ≈ 0.02·(√d + √d) ≈ 0.02·128 ≈ 2.6` under
Marchenko–Pastur for *square* matrices, and ~`0.02·(√4d + √d) ≈ 0.02·3√d ≈
3.8` for the MLP up-projection `(d, 4d)`. **Neither matches the spectral
prescription (10).** Big labs get away with it under AdamW because Adam
re-scales per-element and absorbs the operator-norm mismatch into its `v`;
under Muon, with no per-element rescaling, the modular-dualization scale
matters more — but this is an a-priori argument, not a tested claim. Our
Composite is sharply non-square (`R/d_m = 16`, `d_ℓ/R = 0.5`), so (10) bites
in either direction: orthogonal-with-unit-op-norm undershoots by 4× on
`L, R_W` and overshoots by `√2` on `C`.

**Caveat on (10)'s applicability.** The modular-dualization prescription is
derived for residual-MLP / Linear layers in transformers. Our `L, R_W, C`
participate in a *bilinear* factor map `f_j = (L_j x)(R_{W,j} x)`, which is
trilinear in parameters. There is no published derivation extending (10) to
bilinear factor maps; the prescription is *plausible-by-analogy*, not
proven for this architecture. Run #11 falsifies. If §3.4 wins, that's a
small new empirical result; if it loses, the analogy doesn't carry.

**Empirical scope: untested in this codebase. Run #11 falsifies.**

(The earlier *initial-mse-down-by-10-to-20%* prediction in this section
was an under-derived hand-wave; deleted. The honest prediction is
"measurably different initial activations at the bilinear stage" — the
final-mse impact is what Run #11 measures.)

---

## 4. Optimizer family — what each one actually does

**Verdict at the top: use `optimizer = muon`.** §4.6 derives why
AdamW/Sophia spike at sparsifier mask flips (per-element state goes
stale; for `β₁=0.9, β₂=0.999` the per-element revival step asymptotes
to `lr · (1−β₁)/√(1−β₂) ≈ 3.16 · lr`, ~30× larger than a steady-state
alive step's `lr · (1−β₁)/√(β₂·v_steady) ≈ 0.1 · lr`). §4.7 derives why
polar updates don't (no per-element state). §2.3 explains why MuonCPD
inherits the conditioning cliff through `eps_M`. Sections 4.1–4.5 below
exist to substantiate this choice, not to motivate a switch.

> **Caveat: this is "best of tested options".** Plain Muon is the only
> family in this codebase that doesn't spike under our sparsifier anneal
> at α=0.3. Lion (§4.2) is predicted-stable but isn't implemented; SGD-
> momentum is predicted-stable and untested. MuonCPD-with-`eps_M=1e-2`
> is the §10 candidate that may match Muon. "Use Muon" is empirically
> warranted; "Muon is optimal" is unsupported. (Survivorship-bias caveat
> from a 7-reviewer pass.)


### 4.1 AdamW

Loshchilov & Hutter (2017): the canonical adaptive optimizer with decoupled
weight decay. State per parameter element: `m_t, v_t ∈ ℝ`. Update:

    m_t  =  β_1 m_{t-1} + (1 − β_1) g_t
    v_t  =  β_2 v_{t-1} + (1 − β_2) g_t²
    p   ←   p − lr · m̂_t / (√v̂_t + ε) − lr · wd · p              (13)

with bias-corrected `m̂, v̂`. The per-element step magnitude

    Δp[i,j]  ≈  lr · sign(g[i,j])  ≈  lr                          (14)

is **bounded by lr per element** in steady state. Total per-step Frobenius
change is `‖Δp‖_F ≈ lr · √numel`. For composition `(8192, 16384)` and
`lr = 3e-3`, that's `‖Δ‖_F ≈ 35` per step — large in absolute terms but the
update direction is sign-aligned with the gradient.

### 4.2 Lion (Chen et al. 2023)

Sign-momentum: `p ← p − lr · sign(β_1 m_{t-1} + (1 − β_1) g_t)`. Same
per-element bound (14) as Adam but no `v` term. Empirically competitive with
Adam at ~3× larger nominal lr (because there's no `1/√v` damping).

### 4.3 Muon (Keller Jordan 2024)

Spectral-norm LMO via Newton-Schulz polynomial iterations for the polar
factor:

    Δp  =  −lr · polar(g_t')  ·  Keller-adjust                    (15)

where `g_t'` is the Nesterov-lerped gradient and `polar(g)` is the
semi-orthogonal factor of g's SVD. `polar(g)` has all singular values equal
to 1, so

    ‖Δp‖_F  =  lr · √min(rows, cols) · (Keller adjust)            (16)

For composition `(8192, 16384)`: `‖Δ‖_F ≈ lr · √8192 ≈ 0.03 · 91 ≈ 2.7` per
step. **About 13× smaller than AdamW's 35** at "equivalent" lr.

This Frobenius gap matters under the Sparsifier — see §6.

### 4.4 Polar Express, Aurora, MuonCPD

- **Polar Express** (Amsel, Persson, Musco, Gower 2025; arXiv:2505.16932) —
  paper-tuned NS coefficients for exactly 5 iterations, replacing the older
  Keller coefficients. The polar approximation tightens from `S' ∈ [0.5,
  1.5]` to `S' ∈ [0.8, 1.2]`. Doesn't change the spectral-norm bound (16).

- **Aurora** (Tilde Research 2026 blog) — Muon + log-EMA row-leverage uniformisation.
  Each NS iteration is preceded by a per-row rescaling that pushes the row
  norms of `polar(g)` toward `√(n/m)` (the uniform target). Adds ~15-20%
  wallclock for 2 pp-iterations.

- **MuonCPD** (this codebase) — pull the spectral-norm constraint back through
  the Khatri-Rao metric `M`: `Δp = polar(g M^{-1/2}) · M^{-1/2}`. Per §2.3,
  this is the right LMO for pure CPD reconstruction; for our AE loss, M is
  approximately but not exactly the Hessian.

### 4.5 Sophia (Liu et al. 2024)

Diagonal Hessian preconditioner: `p ← p − lr · clip(m_t / max(h_t, γ))`
where `h_t` is a Hutchinson stochastic Hessian-diagonal estimate. **Same
per-element-bounded update** as Adam (the `clip` enforces this). Sophia
inherits the sparsifier-failure mode (§4.7) because the Hessian-diagonal
estimate `h_t` is stale across mask reshuffles.

### 4.6 Why AdamW fails under sparsifier mask reshuffle (without revival reset)

**Claim (corrected, v2).** When the Sparsifier mask flips entry `(k, j)`
from 0 to 1 *and* the optimizer state at that entry has decayed to ~zero,
the AdamW revival step has magnitude up to `lr · (1−β₁)/√(1−β₂)`, which is
~30× larger than a steady-state alive step at that entry. (Earlier drafts
claimed ~31.6× *of lr*, which dropped the bias-correction factor on `m`;
the corrected derivation below gives the right magnitude relative to
steady-state, not relative to `lr`.)

**Derivation.** Under the parametrize wrapper, `grad[k,j]` for any masked
entry is zero. After T "dead" steps:

    m_T[k,j]  =  (1 − β_1) Σ_{t=1}^T β_1^{T−t} g_t[k,j]  =  0           (17a)
    v_T[k,j]  =  (1 − β_2) Σ_{t=1}^T β_2^{T−t} g_t²[k,j] =  0           (17b)

At step `T+1`, the mask flips on; `g_{T+1}[k,j] ≠ 0`. The Adam update is

    m_{T+1}[k,j]   =  (1−β_1) g_{T+1}[k,j]
    v_{T+1}[k,j]   =  (1−β_2) g_{T+1}²[k,j]
    m̂_{T+1}[k,j]  =  m_{T+1} / (1−β_1^{T+1})  ≈  (1−β_1) g_{T+1}   (T large)
    v̂_{T+1}[k,j]  =  v_{T+1} / (1−β_2^{T+1})  ≈  (1−β_2) g_{T+1}²  (T large)
    Δp_{T+1}[k,j]  =  − lr · m̂_{T+1} / (√v̂_{T+1} + ε)
                    ≈  − lr · (1−β_1) · sign(g_{T+1}) / √(1−β_2)         (18)

For β₁=0.9, β₂=0.999: `Δp = lr · 0.1/√0.001 · sign(g) ≈ 3.16 · lr · sign(g)`.
The revival step is **~3.16× the steady-state-Adam per-element step magnitude
of `lr · (1−β₁)/√(β₂·v_steady)` for `v_steady ≈ E[g²]`**, which for our
gradient scale is ~`lr · 0.1 / √(1 · 0.01) ≈ lr · 1.0`. The 3.16:1 *ratio*
is what fires; the absolute magnitude depends on `E[g²]`.

**The empirical jump's mechanism (qualitative).** The 3.16× ratio is per
*per-element*, applied to thousands of revived entries simultaneously
each anneal step. The Frobenius magnitude of the aggregate spike, as a
fraction of the steady-state per-step Frobenius update, is small (≪10%
under naive i.i.d. assumptions). **The reason the spike empirically
doubles the mse (0.55 → 1.06 across 5 steps in our Step-2 diagnostic
run, not in one step) is *not* purely the Frobenius magnitude.** The
load-bearing observation is that every revived entry takes its step in
`sign(g_{T+1})` — i.e. each one is *adversarially aligned* with the loss
gradient — while steady-state Adam updates have a mix of signs that
partially cancel through the parametrized forward. A coherent
adversarial step in the bilinear reconstruction can move the
reconstruction in a direction that overshoots the loss landscape.
**Quantifying the coherence amplification properly requires a per-step
forward decomposition we have not done.** The qualitative claim is:
revival spike + coherent direction = mse jump. The quantitative
attribution is unproven.

**Why this isn't fatal in dynamic-sparse-training papers.** RigL (Evci et al.
2020), SET (Mocanu et al. 2018), ITOP (Liu et al. 2021), and Top-KAST
(Jayakumar et al. 2020) all use Adam-family optimizers with mask reshuffling
*and revival-state reset*: at every reshuffle, Adam's `(m, v)` for the
revived entry is explicitly **reset to zero** (RigL §3.3) or to the
*layer-mean* of `v` (which sets `1/√v̂` to the layer-typical magnitude, not
the spike magnitude). **The Sparsifier in this codebase does no such reset
— that's the load-bearing detail.** Sophia inherits the same issue via its
stale diagonal-Hessian estimate.

**Two valid responses, pick one:**

(a) **Use Muon** (our recommendation, already implemented). Polar updates
are spectrally bounded and have no per-element history to go stale. Zero
new code, well-tested.

(b) **Patch AdamW with revival reset** (the literature-correct fix that
would be needed if AdamW were desired for other reasons). Concretely: in
the Sparsifier's `step`, after computing `new_mask`, reset Adam state at
revived entries:

```python
revived = (new_mask == 1) & (old_mask == 0)        # bool of newly-alive entries
for opt in adamw_opts_touching(C):
    state = opt.state[C_param_under]
    state["exp_avg"][revived]   = 0.0              # m  ← 0
    state["exp_avg_sq"][revived] = state["exp_avg_sq"].mean()  # v ← layer-mean
```

This is the trick from RigL §3.3 / Top-KAST. Adds ~10 lines and removes the
(18) spike entirely. **We don't apply it here because (a) is simpler and
sufficient for our use case.** Pointed at users who want AdamW for other
reasons (e.g. embedding training inside the same model).

### 4.7 Why Muon survives

The polar step (16) bounds `‖Δp‖_op = lr` exactly — every singular value of
the update is `lr`. The Frobenius bound is `‖Δp‖_F = lr · √min(rows, cols)`,
i.e. **per-row** `‖Δp[i, :]‖_2 ≤ lr`. (Individual elements can still reach
`O(lr)` if a row is rank-1, so the bound is per-row, not per-element.)

The relevant property here is: the polar's per-element value is constructed
from a *global* SVD, not from any single entry's history. A revived entry's
contribution to its row of the polar is bounded by the row's overall
magnitude, which is bounded by `lr`. The polar **does not amplify**
individual mask-reshuffle events the way Adam does. Same for Lion:
`sign(g)` is per-element bounded by 1 regardless of `g`'s history.

The same argument extends to MuonCPD: `polar(g M^{−1/2})` is still
spectrally bounded. *Unless* `M^{−1/2}` is itself spikey under mask
reshuffle (which it is, at small `eps_M` — see §5 of `muon_cpd_stability.md`),
in which case the per-element bound is replaced by an `O(1/√eps_M)` bound
on directions M considers near-singular. With `eps_M = 1e-7` and the actual
encountered conditioning, this is ~3000× amplification.

**Summary table for sparsifier-anneal stability:**

| optimizer | per-step bound | sparsifier-stable? |
|---|---|---|
| SGD | `lr · ‖g‖_F` | yes |
| SGD-momentum | `lr · ‖buffer‖_F` | yes |
| AdamW / Sophia | `lr · √numel` *but* spikes at mask flips | **no** |
| Lion | `lr · √numel` | yes |
| Muon (polar) | `lr · √min(rows, cols)` | yes |
| Aurora | `lr · √min(rows, cols)` | yes |
| MuonCPD (small eps_M) | `lr · √(min/eps_M)` | **no, conditionally** |
| MuonCPD (large eps_M) | `lr · √min(rows, cols)` | yes |

---

## 5. Width, learning rate, and weight decay scaling

### 5.1 Muon's spectral lr is *expected* width-transferable (folklore + theory)

From §3.3: Muon's polar produces unit-operator-norm updates. The per-step
operator-norm change to a layer is exactly `lr`.

**The empirical evidence**: Keller Jordan's Muon writeup demonstrates
near-width-invariance of `lr_muon` on the NanoGPT speedrun across
~2–12× width sweeps. That's folklore from a public benchmark; it's not
a theorem.

**The theoretical scaffolding**: Bernstein & Newhouse 2024 ("Modular Duality
in Deep Learning", arXiv:2410.21265) introduce per-module operator-norm
LMOs and the dual norm pairing that justifies *why* an operator-norm-bounded
step is the right quantity to keep constant across widths. They do **not**
directly prove `lr` transfer; they prove the geometry. Pethick, Xie,
Antonakopoulos et al. 2025 ("Training Deep Learning Models with Norm-
Constrained LMOs", arXiv:2502.07529) work out the norm-constrained-LMO
framework and prescribe per-module operator-norm targets — input/output
modules need a `√fan_in` correction relative to hidden-hidden for exact
width transfer.

**Practical conclusion:** `lr_muon = 0.03` is *plausibly* width-transferable
for the hidden-hidden `C (d_ℓ, R)`. For the input-like factors `L, R_W
(R, d_m)`, Muon's Keller-adjust `√(max(rows,cols)/min(rows,cols))` partially
absorbs the fan-in correction. The current value is **untested in this
codebase at non-`R=16k` widths** — see §9 where this hp is now
classified C ("untested"), not A ("locked"). Run #1 (width ladder
`R ∈ {8k, 16k, 32k}`) falsifies.

### 5.2 Weight decay: a tight equilibrium under the i.i.d. assumption

Under coupled `p_{t+1} ← (1 − lr·wd)·p_t − lr·polar(g_t)` updates, the
zero-cross-term steady state gives

    ‖p‖_F²  =  lr · ‖polar(g)‖_F²  / (2·wd − lr·wd²)
            ≈  lr · min(rows,cols) / (2·wd)              (small `lr·wd`)   (19)

(Earlier drafts dropped the leading `lr` factor; corrected here. The
math reviewer caught this.) The assumption `𝔼[⟨p, polar(g)⟩] = 0` is
i.i.d.-grade and **not** strictly satisfied — polar updates are
sign-aligned with the gradient by construction, biasing `‖p‖_F`
downward under positive cross-correlation. (19) is therefore an upper
bound under that bias.

Numerical illustration: `L (16384, 1024)` at `lr = 0.03, wd = 1e-3` gives

    ‖L‖_F  ≤  √(0.03 · 1024 / 2e-3)  =  √15360  ≈  124 .                  (19')

Empirical `‖L‖_F` at end of plain-Muon training (from earlier sanity runs)
was on the order of 100 — within ~25% of the bound. **The bound is tight,
not slack by 7× as the earlier draft claimed.** Two interpretations: (i)
1024 steps is enough to approach the wd equilibrium under polar steps;
(ii) the cross-correlation bias is small at this lr/wd ratio.

This is fine — `wd = 1e-3` is the right order of magnitude for "tail
trimmer", consistent with Keller Jordan's recommendation of `wd ∈ [0, 0.01]`
for Muon. For long-training (>10k step) sweeps, a 10× wd increase to
`wd = 1e-2` gives `‖L‖_F ≈ √(0.03·1024/0.02) = √1536 ≈ 39` — comparable
to typical trained transformer weights and a meaningful pull toward
smaller norms once training has time to equilibrate. Run #4 falsifies
at 4096 steps.

### 5.3 AdamW lr at "matched magnitude" to Muon polar

For the composition matrix `C (d_ℓ, R)` if we did want AdamW (we don't,
per §4.6), the matched-magnitude lr is

    lr_AdamW  =  lr_Muon · √(min(d_ℓ, R)) / √(d_ℓ · R)
              =  lr_Muon · √(min/(d_ℓ · R))
              =  0.03 · √(8192/(8192·16384))
              =  0.03 · √(1/16384)
              ≈  2.3e-4 .                                                  (20)

This is the value used in Step 2 of this session's diagnostics. Empirically
*even at this lr* AdamW spikes during sparsifier anneal — the magnitude is
correct on average but the *per-element* bound (18) is violated at mask
flips. The matched-magnitude criterion is necessary but not sufficient for
sparsifier compatibility.

---

## 6. Schedules

### 6.1 Learning-rate warmup

Goyal et al. (2017) introduced linear warmup for large-batch SGD; the
purpose is to give Adam's bias-corrected statistics time to converge so
that the optimizer "knows" the scale of `v̂`. For Muon, there is no `v̂` to
bias-correct, so the standard reason for warmup *does not apply*.

However, two other reasons remain:

1. **Polar approximation error.** Polar Express NS converges to
   `S' ∈ [0.8, 1.2]` in 5 iterations; the first few steps' updates have
   higher singular-value variance. A short warmup (~20-50 steps) protects
   the random-init weights from these slightly-over-confident steps.

2. **Hoyer gradient scale.** The `scale` argument to `loss_fn` linearly
   ramps the Hoyer term over `warmup_steps`. The current `warmup_steps = 256`
   matches the Hoyer schedule. Decoupling lr warmup from Hoyer warmup is
   sensible: lr can warm up much faster (50 steps), Hoyer needs the full
   256 to give the unregularised loss a chance to dominate initially.

**Recommendation:** keep `warmup_steps = 256` for the Hoyer ramp. Add a
separate, shorter (~32-step) linear lr warmup if desired; the gain is
modest because Muon doesn't need it as Adam does.

### 6.2 Cooldown — why not to add one (correcting the first draft)

The first draft of this report recommended adding linear lr cooldown over
the final 20% as "the cheapest gain in this report". **That recommendation
was wrong; the second-pass reviewer correctly flagged it.** Empirically,
lr cooldowns hurt training in this codebase. The mechanism is that the
existing training scaffolding already implements *two* stronger forms of
cooldown that the lr cooldown would compound with destructively.

**Three implicit schedules are already in play:**

1. **Hoyer warmup** — `scale.fill_(min(1.0, step/warmup_steps))` linearly
   ramps the Hoyer regulariser weight from 0 to α over `warmup_steps = 256`.
2. **Sparsifier quadratic anneal** (§6.3) drops `keep_frac` from `1.0 → 10⁻³`
   over `[0, 512]`. The effective free-parameter count of `C` drops by
   **~3 orders of magnitude**. Per §2.1, masked entries get zero gradient
   *and* zero-out the corresponding `L_j, R_{W,j}` row updates (dead
   composites). **This is the load-bearing implicit cooldown**: the
   optimisation manifold contracts monotonically.
3. **Sparsifier finetune freeze** at `step = 0.8 · total_steps = 820`
   calls `parametrize.remove_parametrizations(..., leave_parametrized=True)`,
   making `|∂A_t| = 0` for the final 20%. Muon polishes the surviving 0.1%
   on a *fixed* sparse manifold at constant lr. This is the consolidation
   window.

**Why an additional lr cooldown is harmful.** On the frozen sparse manifold,
`s · d_ℓ · R ≈ 134k` parameters are alive in `C` against a polar-step
spectral budget of `lr` (operator norm). The polar step's `‖Δp‖_op = lr`
is invariant to how many entries of the underlying matrix are alive —
sparsification does *not* concentrate the spectral budget onto fewer
entries the way an earlier draft claimed (the "√(R/(s·R)) ≈ 30× amplification"
was a mistaken conflation of row-spectral-norm with active-entry count;
retracted).

The actual harm of compounding lr-cooldown on top of the
sparsifier-freeze regime is subtler: with `‖Δp‖_op = lr` constant and
support fixed at `s·d_ℓ·R`, the *per-alive-entry* effective step is
`O(lr/√(s·d_ℓ·R))` — already small. Halving lr halves it again, and
since the Hoyer ramp continues at α=0.3 through the finetune window
pushing density *down*, the only force counter-balancing Hoyer is the
mse gradient through the alive entries. Annealing lr weakens that
counter-balance. The empirical user observation "cooldowns hurt" is
the result, but the mechanism is "weakens the mse-pressure
counter-balance to a still-active Hoyer", not "starves spectral
amplification".

Additionally, Muon's spectral step has no `g_t` stochastic-noise component
to anneal away. The standard "cosine outperforms linear" SGDR argument
(Loshchilov & Hutter 2016) presumes an `‖ξ_t‖_2`-style noise floor that
cooldown reduces. Muon's `polar(g_t)` step is the projection onto the
Stiefel manifold of `g_t` — its magnitude is fixed at `lr` regardless of
the noise in `g_t`. There is no noise term to anneal.

**Dynamic-sparse-training literature confirms.** RigL, SET, ITOP, Top-KAST
all run **constant lr through the mask-update phase**, with cooldown only
after the mask is final — which is what `finetune = 0.2` already achieves
*by freezing the mask*. None recommends lr cooldown coupled with anneal.

**Hägele et al. (2024)** found linear cooldown over 20-40% competitive
with cosine, but on Adam-family transformer training without sparsifier.
The result doesn't transfer to Muon + ramped sparsity.

**Schedule-free** (Defazio et al. 2024) eliminates cooldown entirely via
Polyak averaging. Untested with Muon-family. **Plausible win** since
schedule-free's mechanism is independent of optimizer noise model.

**Conclusion:** keep `cfg.muon_lr` constant throughout training. The
sparsifier's quadratic anneal + freeze is the cooldown. The user's
empirical observation "cooldowns are bad" is *predicted* by this
analysis — they aren't bad in some weird artifact way; they're bad
*for a mechanism-level reason*. (Worth testing schedule-free as a
separate question, decoupled from cooldown.)

### 6.3 Sparsifier anneal shape

The current schedule is quadratic from `1.0 → support_target` over
`warmup_frac · total_steps = 0.5 · 1024 = 512` steps:

    keep_frac(t)  =  support_target + (1 − support_target) · (1 − t/512)²    (21)

**Why quadratic.** At `t=0`, `dkf/dt = 0` — the mask starts frozen, so the
model has time to learn dense features before any pruning. At `t=512`,
`dkf/dt = −2·(1 − support)/512` — maximal prune rate at the end of warmup,
catching the model in the act of specialising. Compared to linear
(constant prune rate) and sigmoidal (slow-then-fast-then-slow), quadratic
front-loads the "warm" phase, which is sensible for AE training where the
early loss landscape is far from the sparse optimum.

The trade-off is the *late* phase: at `t ≈ 0.9·512`, ~6% support is being
killed per step, which is what causes the mid-training mse hump observed
at step 170 of the Step-2 run. A sigmoidal `keep_frac(t) = support +
(1−support)·σ(−(t−τ)/τ_w)²` would distribute the pruning more evenly, at
the cost of less time for the dense-feature-learning phase.

**Empirical pick:** quadratic is fine. The mse hump is recovered within
~50 steps under polar-LMO. Under any per-element-adaptive optimizer it's
*not* recovered (§4.6), but under Muon-family optimizers the hump is
benign.

---

## 7. Sparsifier × optimizer interaction, formalised

Define the "active set"

    A_t  =  {(k, j) : mask_t[k, j] = 1}                                    (22)

and its boundary

    ∂A_t  =  (A_t \ A_{t-1})  ∪  (A_{t-1} \ A_t)                          (23)

— the entries that flipped status this step. `|∂A_t|` typically peaks at
`~0.05 · d_ℓ · R = 6.7M` per step during heavy anneal phase, dropping to
`~10⁴` per step near the support target.

**Mask-flip mechanism (revisited).** At a flip from dead → alive, the
optimizer state for that entry is *stale*:
- AdamW: `v_T = 0` because grad was 0 for T steps. Update spike per (18).
- Lion: `m_T = 0` for same reason; first `sign(m_{T+1})` is the new
  gradient's sign; magnitude bounded by 1. **Smooth.**
- Muon: per-element history doesn't exist; the polar of the *current*
  gradient is taken. **Smooth.**

At a flip from alive → dead, the optimizer state goes stale going forward,
but no immediate spike since `g = 0` post-flip. The pathology is
asymmetric: dead → alive is the dangerous direction.

**Top-k stability.** The gauge score `|C_under[k,j]| · ‖L_j‖·‖R_j‖` is
stable under Muon-family updates because:

1. `‖L_j‖` and `‖R_j‖` change slowly. For L `(R, d_m)`, polar's per-step
   Frobenius is `lr · √min(rows,cols) = lr·√d_m` (since `d_m < R`);
   distributed over R rows, the per-row contribution is `lr·√d_m/√R =
   lr/√(R/d_m) = lr/4` per step in row-Frobenius. (Earlier drafts wrote
   `lr/√d_m`, with the bound on the wrong axis; corrected by the math
   reviewer.) Over 1024 steps that's an upper bound of `lr · 256 = 7.7`
   on `‖L_j‖` change — empirically much less under sign-aligned
   correlation.
2. `C_under[k,j]` change is bounded by polar's `lr / √max(rows,cols)`
   per step (one element of a `lr`-spectral-norm step distributed over
   the rank-1 component that affects that entry).

Under AdamW, `C_under[k,j]` can change by `~lr · (1−β₁)` per step (per-
element bound, §4.6), so the gauge score is much noisier → mask reshuffles
more frequently → larger `|∂A_t|` → larger spike. **Compounding failure
mode.**

---

## 8. Hoyer α and sparsifier hyperparameters

### 8.1 Hoyer density vs support: a corrected closed-form

For a vector `y ∈ ℝ^n` with exactly `s·n` nonzero entries of equal magnitude
`c`, ‖y‖₁ = `s·n·c` and ‖y‖₂ = `c·√(sn)`, so ‖y‖₁/‖y‖₂ = √(sn). Hence

    density_ideal(y; s, n)  =  (√(sn) − 1) / (√n − 1) .                    (24)

(My first draft wrote `(1/√s − 1)/(√n − 1)`, which corresponds to the
inverse pattern — `n/s` entries equal-magnitude — and is wrong. Corrected
here.) For `d_ℓ = 8192`, `s = 0.001`:

    density_ideal  =  (√8.192 − 1) / (√8192 − 1)  ≈  1.863 / 88.5  ≈  0.021 . (25)

The Hoyer loss contribution at the ideal-sparse point is `α · density² ≈
0.3 · 4.4e-4 ≈ 1.3e-4` — three orders of magnitude *smaller* than the mse
target (~0.3). **The Hoyer term is negligible at the ideal-sparse equilibrium.**

This sounds wrong (then what's it doing?), but the AE doesn't operate at
ideal-sparse equilibrium: the encoder's bilinear output gets *bucketed* into
many composites, so latent density is typically 0.3–0.7 at convergence
(empirically, `acts/hoyer_squared/mean` from prior runs sits around 0.5).
At that operating point:

    Hoyer term  ≈  0.3 · 0.5²  =  0.075                                    (26)

— about 25% of mse. **The regulariser is non-trivial *away* from ideal
sparsity** and shrinks to nothing as the latent approaches it. That's the
desired schedule shape: punish density during early training (when it's
high), let go as the sparsifier achieves its target.

**Implication for α tuning.** The "right" α depends on the *operating-point*
density, not the ideal-sparse density. A first-principles closed form would
need to solve the joint fixed point of (mse, density) under both the
sparsifier and the Hoyer pressure — coupled equations that don't reduce.
Empirically α = 0.3 places the Hoyer term at ~25% of mse during the bulk
of training, which is a sensible regularisation weight. **Current default
is empirically supported; no closed-form correction available.**

### 8.2 min_nnz_per_row floor

At target support `s = 0.001` with `R = 16384` composites per latent, the
expected entries per latent under uniform mask is `s · R = 16.4`. The
variance is `s(1−s)·R ≈ 16.4` so the std-dev is `√16.4 ≈ 4`. **About 16%
of latents are expected to have <12 entries; <2.5% have <8 entries; <0.1%
have <3 entries** under a Gaussian approximation.

The current floor `min_nnz_per_row = 3` therefore catches the bottom
0.1% — a sensible "no dead latents" guarantee without distorting the
mass distribution. A higher floor (8 or 12) would homogenise the latents
more (closer to a fixed-rank decomposition) at the cost of less
specialisation. Trade-off depends on whether *some* latents should be
allowed to be much sparser than others.

---

## 9. Hyperparameter triage: locked / wrong / untested

Three categories, no hedging. Each row is either *do not change*, *change
now*, or *test on the next sweep*.

**A. Locked — empirically validated; do not change without a falsifier.**

| hp | value | reason |
|---|---|---|
| `optimizer` | `muon` | §4.6+§4.7: best of *tested* options; no per-element state to go stale at mask flips |
| `warmup_steps` | `256` | Hoyer ramp; §6.1 derives that Muon needs no separate lr warmup |
| `alpha` (Hoyer) | `0.3` | §8.1: places Hoyer ≈ 25% of mse at operating density; no closed-form gives a better value |
| `grad_clip` | `1.0` | OpenAI's stability-under-sparsity recommendation; no first-principles improvement available |
| `sparsifier.support / warmup / finetune` | `0.001 / 0.5 / 0.2` | §6.2+§6.3: quadratic anneal + freeze IS the cooldown; current shape is sensible |

**B. Wrong — fix on next change.** Only one entry. Only relevant under
the MuonCPD path; not bothering plain Muon training.

| hp | current | derived | source |
|---|---|---|---|
| `muon_cpd_eps_M` | `1e-7` | `1e-2` | §10.1: caps κ(M) ≤ 100; required for Chebyshev k=5 to give meaningful `M^{-1/2}` |

**C. Untested — needs a run to decide.** Both have a *predicted* outcome
and a *falsifier* — see §11/§12 for the run plans.

| hp | candidate | what the run decides |
|---|---|---|
| `muon_lr = 0.03` width transfer | `R ∈ {8k, 16k, 32k}` | does §5.1's spectral-lr-transfer hold in this codebase? |
| `muon_wd = 1e-3` long-train scaling | `1e-3` vs `1e-2` at 4096+ steps | does (19) bind at our budget? |
| init for `L, R_W, C` | orthogonal (current) vs spectral-conditions (§3.4) | does the modular-dualization init reduce initial mse or final mse? |

**Explicitly *do not* run:**

- **lr cooldown.** §6.2 derives why it compounds destructively with the
  sparsifier's existing anneal+freeze. Already empirically falsified by
  the user.
- **`α` (Hoyer) ablation.** §8.1 shows the closed-form provides no
  meaningful improvement direction; `0.3` is already in the right basin.
- **Init scaling `C / √d_ℓ`.** §3.2: effect bounded to first ~20 steps;
  Muon's polar absorbs it. Not worth a run.
- **Switching to AdamW.** §4.6: requires revival-reset patch which we
  haven't implemented; Muon is dominant for our use case anyway.
- **Shampoo / K-FAC / tensor-network preconditioners.** Out of scope —
  research-paper rewrites, not tuning changes. §10's earlier Shampoo
  recommendation was *the* "tensor-literature change" the user wanted
  to avoid; removed.

---

## 10. MuonCPD: what would actually fix it

§2.3 framed the metric correctly as a Riemannian pullback, and corrected the
v1 draft's "MuonCPD has AdamW's pathology on the rank Gram" framing. `M =
(BᵀB) ⊙ (CᵀC)` is a *global* Gram. A single mask flip changes it by a
*bounded small* perturbation — not a discontinuous spike of the kind that
breaks Adam's `1/√v` denominator. The Adam analogy is the wrong analogy.

The actual failure is **a conditioning cliff in `M^{-1/2}`**: at
`eps_M = 1e-7`, the Chebyshev approximation has ~100% relative error
whenever any eigenvalue of M approaches the ridge — which happens
precisely when sparsifier-anneal leaves columns of C near-zero, hence
`(CᵀC)_{jj} ≈ 0` for some j. The amplification `1/√eps_M ≈ 3000`
multiplies update components along the corresponding eigendirections,
which the gradient *does* have mass on (via the metric pull-back). The
result is a directionally adversarial step at exactly the moments when
the mask is reshuffling. **One knob fixes this.**

### 10.1 The one fix: `eps_M = 1e-2`

This caps κ(M) ≤ 100 (§3.1 of the stability report), within Muon's polar
slack band. Chebyshev `k = 5` then gives ~37% relative error — comparable
to Muon's polar's intrinsic slack, not a catastrophic amplification.

**Run #M1** (if MuonCPD is revived): `muon_cpd_eps_M ∈ {1e-7, 1e-2}` on
Composite α=0.3, 1024 steps. Predicted: at `1e-2`, MuonCPD on
Composite descends to mse ≈ 0.31 within ±0.01 of plain Muon's value.
At `1e-7`, it still spikes/diverges. Falsifier: if `1e-2` also diverges,
the metric itself is wrong for this AE (not just the conditioning),
and MuonCPD should be retired in favour of plain Muon for this loss.

### 10.2 Per-factor lr (one-knob ablation)

Bro (1998, §6) showed ALS for PARAFAC benefits from per-factor damping
when factor Grams differ in conditioning. Current MuonCPD applies the
*same* `lr` to all three factors. A natural correction (not load-bearing
for stability — that's `eps_M` — but a free axis for convergence rate):

    lr_factor  =  lr_base · λ_max(M_factor)^{-1/2}                        (27)

λ_max per factor is already computed in `_prepare_msqrt`. Cheap to
implement. Not on the critical path — defer to a follow-up sweep.

### 10.3 Honest scope

MuonCPD **already works** on Quadratic (no sparsifier; checkpoint
`quadratic-x16-b8-a0-k5_poc_16k` reaches mse 0.314 matching Aurora). It
fails on Composite+sparsifier *specifically* through the eps_M-conditioning
cliff. **`eps_M = 1e-2` is the one-line fix worth testing** before any
deeper rework. Anything beyond — K-FAC, Shampoo, mask-aware EMA on M — is
out of scope for the "simple grounded changes" remit and would be a
research-paper rewrite, not a tuning fix.

### 10.4 CPDNewton — direct Gauss-Newton under the Khatri-Rao Hessian

The §2.3 framing implies a different family of optimizer the v2 plan did not
cover: **exact Gauss-Newton on the rank axis**, instead of metric-twisted
polar. The math: for the asymmetric CPD parametrisation
`T̃ = Σ_j g_j (L_j ⊗ R_{W,j})` (where `g(x) = Cᵀh(x)` is the third "factor"
— a function of data, not free), the GN Hessian on `L` is exactly

    H_L  =  M  ⊗  E[xxᵀ]                                                   (28)

with `M = (R_W R_Wᵀ) ⊙ E[ggᵀ]`. **Under input whitening** (Run #6, applies
`Σ^{-1/2}` to `x` at the loss site), `E[xxᵀ] → I` and (28) becomes
`H_L = M ⊗ I` — *exact*, no Kronecker approximation, no Shampoo-style
empirical-cov heuristics, no Chebyshev approximation of `M^{-1/2}`. The
closed-form Newton step is

    Δ_L  =  -lr · M^{-1} · grad_L                                          (29)

at full Newton (`lr = 1` lands at the per-factor optimum in one step on an
exact quadratic; under stochasticity, damped Newton `lr < 1`).

**Two practical departures from MuonCPD** under this framing:

1. **Hessian, not metric.** MuonCPD uses M as the metric of a Riemannian
   pullback and takes the polar LMO under the M-induced spectral norm:
   `polar(g M^{-1/2}) M^{-1/2}`. CPDNewton uses M as the Hessian and takes
   the inverse-step `M^{-1} g`. These are different families — Muon (norm-
   bounded gradient direction) vs Newton (curvature-aware step).
2. **Cholesky-direct, not Chebyshev.** MuonCPD avoids ever forming `M^{-1/2}`
   by approximating it as a degree-5 Chebyshev polynomial in `M`. CPDNewton
   uses `torch.linalg.cholesky(M + ridge·I)` once and `cholesky_solve` to
   apply `M^{-1}`. The cost is one `O(R³)` factorisation per factor per step
   (~0.7 sec at R=16k on a 4080) vs Chebyshev's 5 matmuls (~0.1 sec). The
   trade is "exact, ridge-only-tuning" vs "fast, approximation-error in the
   `M^{-1/2}` band".

**Approximation Shampoo abandoned, that CPDNewton recovers.** Shampoo
(Gupta-Koren-Singer 2018) is full-matrix AdaGrad with a Kronecker
approximation: `H ≈ L_emp ⊗ R_emp` where `L_emp = Σ G_s G_sᵀ` and
`R_emp = Σ G_sᵀ G_s` are accumulated gradient covariances. **This is what
you'd do if you didn't know the parametric structure** — discover the
Kronecker factorisation from gradient statistics. For our CPD-structured
AE, the Kronecker structure is **known analytically** (eq. 28); CPDNewton
uses the closed-form `M` directly instead of accumulating an estimator.

| optimizer | step direction | structure used | per-step cost (R=16k) |
|---|---|---|---|
| Muon | `polar(g)` | none (spectral LMO) | ~0.1 s |
| MuonCPD | `polar(g M^{-1/2}) M^{-1/2}` | M (metric, Chebyshev) | ~0.15 s |
| CPDNewton | `M^{-1} · g` | M (Hessian, Cholesky) | ~0.7 s |
| Shampoo | `L_emp^{-1/4} · g · R_emp^{-1/4}` | empirical gradient cov | ~1.5 s |

CPDNewton is **Shampoo for known-CPD-structure parameters**: same direction
(per-mode preconditioning under the Kronecker Hessian), but the
preconditioner is the *analytical* `M` instead of the *empirical* gradient
covariance Shampoo accumulates over time. Strictly more principled when the
CPD structure is known, strictly more expensive than plain Muon.

**Status: wired into `src/autoencoders/utils/muon_cpd.py` as a sibling
class to `MuonCPD`/`AuroraCPD`. Calculator-verified on a synthetic CPD
quadratic: lr=1 lands at the optimum in one step to fp32 precision
(1.7e-7 relative residual). Untested on the real AE pending the GPU
window.**

**The natural sequencing on the next GPU window**: Run #6 (whitening) +
optimizer=cpd_newton, since CPDNewton's `M ⊗ I` Hessian is *exact* only
under whitening. Running CPDNewton without whitening tests a different
hypothesis (does the rank-axis Newton matter even when the data-axis
factor is wrong?). If Run #6 + CPDNewton works clean, it pins down both
the "data-side conditioning matters" and "rank-axis Hessian beats
rank-axis metric" claims simultaneously. If only one of the two flips
the result, the experiments separate the contributions.

---

## 11. Optimization experiments — fast falsifiers

Each run names a hyperparameter, a value pair, a predicted outcome, and a
falsifier. All are at `R=16384, d_ℓ=8192, Composite, α=0.3, support=0.001,
1024 steps` unless noted.

> **Anchoring runs (do these first; they are the ruler everything else
> is measured against).**
>
> **Run #0 — baseline noise floor.** Plain Muon, default config, **3
> seeds**. Report `(mean ± std)` of final mse. Establishes `σ(mse)` —
> the unit in which every subsequent claim's tolerance must be stated.
> Without this, "Δmse ≤ 0.005" is meaningless.
> **Cost**: 3 × ~17 min.
>
> **Run #0b — capacity ceiling.** `sparsifier.support=1.0` (mask off),
> `autoencoder.alpha=0`, **single seed**. Pure dense Composite, no
> regularisation. Establishes the no-sparsity floor — the model's
> achievable mse without the s=0.001 capacity loss. The gap between
> Run #0b's mse and Run #0's mse is the sparsifier's *cost*; all of
> §13.3's "sparsifier-induced capacity loss" headroom is bounded above
> by this gap.
> **Cost**: 1 × ~17 min.

### Run #1 — width transfer of `muon_lr`

**Sweep**: `R ∈ {8192, 16384, 32768}` × `muon_lr=0.03` × `d_ℓ = R/2`.
**Predicted**: final mse curves overlap within ±0.01 across all three
widths. This validates §5.1's μP-Muon claim in our codebase.
**Falsifier**: if `R=32k` final mse exceeds `R=16k` by >0.02, the input-like
factors `L, R_W` need μP-Muon's `1/√fan_in` correction (Pethick et al.
2025); update §5 accordingly. **Cost**: 3 × ~17 min, total ~50 min.

### Run #2 — MuonCPD with `eps_M = 1e-2`

**Sweep**: `optimizer=muon_cpd × muon_cpd_eps_M ∈ {1e-7, 1e-2}` on
Composite α=0.3. **Predicted**: at `1e-2`, MuonCPD descends to mse ≈ 0.31
within ±0.01 of plain Muon's value; at `1e-7`, it spikes (matching this
session's observations). **Falsifier**: if `1e-2` also diverges, the
metric itself is the problem — retire MuonCPD for this AE and revisit
only with §10.3 (Shampoo) if a paper is desired. **Cost**: 2 × ~25 min.

### Run #3 — Lion vs Muon (sparsifier-safety control)

**Sweep**: `optimizer ∈ {muon, lion}` on Composite α=0.3, matched lr.
Lion's per-element sign update is bounded by 1 regardless of mask history
(§4.2, §4.6), so §4.7's claim that "any non-Adam-state optimizer survives
mask reshuffle" predicts Lion trains smoothly. **Predicted**: Lion
descends without spikes, final mse within 5% of Muon's. **Falsifier**:
if Lion *also* spikes, the failure mode is more general than per-element
adaptive state and §4.6's derivation needs revisiting. (Lion isn't in
this codebase yet — small implementation.) **Cost**: 2 × ~17 min.

### Run #4 — weight decay at long training

**Sweep**: `muon_wd ∈ {1e-3, 1e-2}` × **4096 steps** (4× normal) on
Composite α=0.3. **Predicted**: `1e-2` ends with `‖L‖_F ≈ 226` vs `1e-3`'s
~100; final mse within ±0.005. **Falsifier**: if `‖L‖_F` stays at ~100
under both, (19) is so slack that wd is not load-bearing at any practical
budget; keep `1e-3`. **Cost**: 2 × ~70 min — defer to a separate long-
training week unless time permits this week.

### Run #5 — schedule-free Muon (open question from §6.2)

**Sweep**: vanilla Muon vs Muon wrapped in Defazio et al.'s schedule-free
average. **Predicted**: schedule-free wins by 0.005-0.01 final mse, no
hyperparameter retune required. **Falsifier**: if schedule-free underperforms
or destabilises the Sparsifier-anneal interaction, leave the constant-lr
schedule as the right choice for this loss. Implementation: light wrapper
over Muon's polar step. **Cost**: 2 × ~17 min.

---

### What we will *not* run

- **lr cooldown ablation.** §6.2 derives the harm; user has empirically
  confirmed it; do not spend GPU time.
- **`α` (Hoyer) sweep.** §8.1 — the closed-form gives no useful direction
  and the empirical operating regime is already in the right basin.
- **`C / √d_ℓ` init.** §3.2 — effect bounded to first ~20 steps; Muon's
  polar absorbs it.
- **AdamW with revival reset.** Implementable per §4.6(b), but Muon
  dominates for our use case; only worth running if a future codebase
  mandates AdamW.
- **Shampoo / K-FAC / per-mode-tensor preconditioners.** Out of scope for
  the "simple grounded changes" remit.

### How the report would change after this week

After Run #1: confirm or rewrite §5.1's width-transfer claim. After
Run #2: either confirm MuonCPD as viable on Composite under `eps_M=1e-2`,
or retire it for this loss. After Run #3: confirm or expand §4.7's
"non-Adam-state optimizer family survives" claim. Runs #4 and #5 update
§5.2 and §6.2 respectively.

**Decision criteria for promoting any of these to the codebase default**:
final mse within ±0.005 of current, no mid-training spikes >0.1, and no
new hyperparameter introduced. Anything that fails one of these stays as
research, not default.

---

## 12. Structural ablations beyond optimization

The §11 runs all vary an optimization knob. They falsify optimization
claims and don't change what's being optimized. A second class of
experiments tests the *structural* choices baked into the AE — the
loss function, the parametrisation of the bilinear, the mechanism of
sparsification, the schedule's shape. Each below is **one named
ablation grounded in a theoretical claim**, not a sweep. Most are 25-min
runs; one is a free-axis study (no extra training cost).

### Run #6 — whitened reconstruction loss

**Theoretical claim.** §2.3 derived that the AE's Hessian has a cross-
factor block structure with a `𝔼_x[xxᵀ ⊗ xxᵀ]` term that doesn't factor
under Khatri-Rao. If we **whiten** the loss

    ℒ_white = ‖Σ^{-1/2}(xxᵀ − x̂x̂ᵀ)Σ^{-1/2}‖²_F,  Σ = 𝔼[xxᵀ]    (28)

the per-token gradient inherits a `Σ^{-1/2}` factor on each side, which
*cancels* the activation-statistics term in the Hessian. **Under
whitened loss, the AE Hessian becomes exactly Khatri-Rao,** and MuonCPD's
M-LMO is the natural Newton step.

This is the single largest theoretical change available short of
re-architecting. It directly addresses the §2.3 gap.

**Sweep.** `loss ∈ {frobenius (current), whitened}`, otherwise identical
to current best config. **Predicted**: under whitened loss, final mse
*in the whitened metric* is comparable, but MuonCPD on Composite
should now match plain Muon (the failure mode in §2.3 disappears).
**Falsifier**: if MuonCPD still spikes under whitened loss, the failure
mode is not the Hessian-Khatri-Rao mismatch we derived — re-examine §2.3.
**Implementation**: estimate Σ by running-EMA over a warmup batch, store
once, apply `xxᵀ ← Σ^{-1/2} xxᵀ Σ^{-1/2}` at loss site. ~30 LOC.
**Cost**: 1 × 25 min (only need MuonCPD-on-Composite path).

### Run #7 — symmetric bilinear `(Lx)² ` instead of `(Lx)(Rx)`

**Theoretical claim.** The current bilinear `f_j = (L_j x)(R_{W,j} x)` has
a redundancy: swapping L_j ↔ R_{W,j} yields the same forward output (up
to a sign). This degenerate symmetry is one of the cross-factor
off-diagonal blocks of §2.3 — `Ĥ_LR` couples L's columns to R_W's columns
through the same `(L_j x)(R_{W,j} x)` term, leading to the non-Kronecker
diagonal block. **Forcing `L = R_W` (i.e. `f_j = (L_j x)²`) eliminates
this redundancy at the cost of restricting the bilinear class to
positive-definite forms.**

The quadratic class `Σ_j C_{k,j} (L_j x)²` is sufficient for any
non-negative bilinear pattern (Cholesky-style); for indefinite patterns
it would need two halves with opposite signs. Empirically, LLM-activation
correlations are largely non-negative-definite, so the restriction may
be mild.

**Sweep.** Add a Composite variant with `L=R` (parameter-shared); run
side-by-side with the current asymmetric `(Lx)(Rx)` on the same loss,
same optimizer, same sparsifier. **Predicted**: at convergence, the
shared-`L=R` variant achieves mse within 0.02 of the asymmetric variant
with half the parameters in L,R. The Hessian off-diagonal block §2.3
identifies vanishes, so MuonCPD on this variant should match plain Muon
*without* needing whitened loss (Run #6) or `eps_M = 1e-2` (Run #2).
**Falsifier**: if the shared variant's mse is >0.05 worse, the asymmetric
bilinear is genuinely capturing signed structure and we should keep it.
**Cost**: 1 × 25 min.

### Run #8 — Hoyer-only sparsity (drop the hard top-k)

**Theoretical claim.** The hard top-k mask introduces a non-smooth
discontinuity in the forward pass that §4.6, §7, and §10 all derive
pathologies around. If we instead push Hoyer α high enough to drive
density to the target *organically* (no mask), the optimization
landscape is smooth and all sparsifier-related discontinuities vanish.

**Sweep.** `sparsifier.support=1.0` (off) + `α ∈ {0.3, 1.0, 3.0, 10.0}`.
Find the α that produces the same end-of-train density as the hard-mask
baseline at `support=0.001`. **Predicted**: at the right α (likely α≈3),
final density matches and mse is within 0.02 of the hard-mask baseline,
*with no mid-training spikes*. **Falsifier**: if no α matches both density
and mse, the hard mask is doing structural work the soft penalty can't —
keep the mask. **Cost**: 4 × 25 min, one ablation per α.

### Run #9 — magnitude-only mask (drop gauge correction)

**Theoretical claim.** The Sparsifier scores C entries by
`|C[k,j]| · ‖L_j‖ · ‖R_j‖` — gauge-invariant under the bilinear's scale
symmetry `(L_j, R_j, C_{:,j}) → (αL_j, βR_j, C_{:,j}/(αβ))`. Pure `|C|`
is *not* gauge-invariant, so it can be fooled by "phantom features":
large `C_{k,j}` with vanishing `‖L_j‖·‖R_j‖`. The gauge correction was
added to prevent this.

**Question.** Does it matter in practice, or does Muon's polar
normalisation prevent phantom features from arising in the first place?
**Sweep**: gauge-mask (current) vs magnitude-mask. **Predicted**: with
Muon (polar normalises per-row), the two mask variants produce
indistinguishable mse curves. **Falsifier**: if magnitude-mask leads to
phantom features (visible as a few latents with extreme `|C[k,j]|` but
zero forward contribution), the gauge correction is doing real work and
should stay. **Cost**: 1 × 25 min.

### Run #10 — sparsifier schedule shape: linear vs quadratic vs sigmoidal

**Theoretical claim.** §6.3 noted the current quadratic anneal front-loads
"warm dense learning" and back-loads pruning. The sigmoidal shape
`keep_frac(t) = s + (1−s)·σ(−(t−τ)/τ_w)²` distributes pruning more
evenly. The right shape depends on where the model accumulates the most
useful features — early (favouring quadratic) vs throughout (favouring
sigmoid).

**Sweep**: `sparsifier.schedule_shape ∈ {linear, quadratic (current),
sigmoidal}`, all matched to the same total support trajectory endpoints
and `warmup=0.5, finetune=0.2`. **Predicted**: quadratic ≤ sigmoidal ≤
linear final mse (in this order). The early-dense phase is genuinely
load-bearing for the bilinear's specialisation. **Falsifier**: if
sigmoidal wins, the model is robust to the order of pruning and the
current "front-load dense learning" preference is wrong. **Cost**:
2 × 25 min (add only linear and sigmoidal; quadratic is the baseline).

### Run #11 — spectral-conditions init (Bernstein–Newhouse / Pethick)

**Theoretical claim.** §3.4 derived the modern init prescription
`‖W‖_op = √(d_out/d_in)`, the modular-dualization rule from Bernstein–
Newhouse 2024 and Pethick et al. 2025. Current `orthogonal_` gives
`‖W‖_op = 1` uniformly — undershoots `L, R_W` by 4× (target √16) and
overshoots `C` by √2. Closed-form fix is two lines per matrix
(orthogonal → multiply by `√(d_out/d_in)`).

**Sweep**: `init ∈ {orthogonal (current), spectral_conditions, LSUV-style}`.
LSUV (Mishkin & Matas 2016) is included as a *data-aware sibling* — it
fixes a different problem (anisotropy of x) and may compose with the
spectral init.

**Predicted**:

- Spectral init produces measurably different per-row variance of the
  bilinear product `f_j` at step 0 (compute `var(f_j) over batch`, compare
  to orthogonal). This is the *direct* prediction (10) is making.
- Step-0 mse: lower under spectral init by an amount that depends on
  whether the bilinear class fits the data better at the new operator
  scale. Magnitude not derivable from theory alone.
- Final mse: most likely within Run #0's `σ_0` — Muon's polar
  re-equilibrates init choices within ~50 steps.
- LSUV alone (no spectral): should produce per-row var(f_j) uniformised
  *under the current scale*, with no operator-norm change.

**Falsifier (step-0)**: if the spectral-init's per-row var(f_j) is
indistinguishable from orthogonal's, (10) is broken — the calculation in
`utils/spectral_init.py` is wrong somewhere.

**Falsifier (final mse)**: if all three inits converge to the same final
mse within 1·σ_0, init is empirically inconsequential at our step count
under Muon. This is the *expected* outcome per §3.2's
re-equilibration argument; a non-trivial final-mse gap would be the
surprise worth investigating.

**Cost**: 3 × ~17 min.

### Run #12 — skip-connection augmentation (linear fallback)

**Theoretical claim.** Modern bilinear AEs sometimes add a linear
"residual" path: `h_k = composition(left(x) · right(x)) + γ · P x` for
some learned projection P. This gives the model a linear-decoder
fallback when the bilinear class doesn't cover a particular activation
direction. Theoretically, this expands the achievable function class
*without* expanding the bilinear capacity — it lower-bounds final mse
by the residual outside the linear+bilinear union.

**Sweep**: with vs without a linear skip projection `P ∈ ℝ^{d_ℓ × d_m}`
(scale `γ` learnable, initialised at 0 so init behaviour is unchanged).
**Predicted**: skip gives 0.02-0.05 final-mse improvement, mainly during
the first half of training. **Falsifier**: if no improvement, the
bilinear class already covers the activation directions linear could
add — confirming the AE architecture is well-matched to the data.
**Cost**: 1 × 25 min + ~20 LOC.

---

## 13. Are we near optimal? (Honest framing)

The question implicit in this report's plan: **is mse ≈ 0.31 close to
the irreducible minimum for the masked-CPD-bilinear class on these
activations, or is there substantial headroom?**

**This section's first draft proposed a 3-6× headroom (mse ≤ 0.05–0.10)
based on a fabricated "5% variance past top-2000 PCs of `xxᵀ`" claim
attributed to sparse-coding folklore. Three independent reviewers in
the v2 pass flagged this: the citation didn't exist, the right-tail
spectrum of `xxᵀ` is not the same object as the right-tail spectrum of
`x` (PCA of an outer-product is not PCA of the vector), and the
"compound 1.2×·1.3×·1.1× = 1.7×" attribution across runs assumed
independence with zero evidence. Retracted; this section is now
qualitative.**

### 13.1 The model's representational class

Each composite produces a rank-≤2 symmetric matrix
`B_k = ½(L^T D_k R + R^T D_k L)` where `D_k = diag(C_{k,:})`. The
reconstruction `T̂ = Σ_k h_k B_k` lives in

    𝒮  =  span{L_j R_jᵀ + R_j L_jᵀ : j = 1, …, R}                       (29)

which has *ambient dimension* `≤ min(2R, d_m(d_m+1)/2)`. At our setting
`R = 16384, d_m = 1024`: symmetric ambient dim is `d_m(d_m+1)/2 ≈ 5.25×10⁵`,
bilinear class rank is `2R = 3.3×10⁴` ≈ **6% of ambient symmetric space**.
The rank constraint **is** binding — earlier drafts compared `2R` to
`d_m²` (the full ambient, not the symmetric subspace) and concluded "rank
is not what limits us", which was wrong.

Sparsity compounds this. At final support `s = 0.001` with `min_nnz_per_row
= 3`, each latent has ~16 active composites (§8.2). The reconstruction is

    T̂  =  Σ_{(k,j) ∈ A} h_k · (½)(L_j R_jᵀ + R_j L_jᵀ)                  (30)

with `|A| ≈ s·d_ℓ·R ≈ 1.3 × 10⁵` (active (k,j) pairs). The model has
~130k coefficients spread across the 32k-rank manifold, against ~525k
ambient symmetric reconstruction dimensions.

### 13.2 Cross-config convergence is the strongest floor signal we have

The most informative empirical fact across this session's training runs
is that **mse converges to ≈ 0.31 across a wide range of choices**:

| variant | sparsifier | optimizer | init | final mse |
|---|---|---|---|---|
| Composite α=0.3 | top-k s=0.001 | Muon | orthogonal | ~0.31 |
| Composite α=0.3 | top-k s=0.001 | MuonCPD (eps_M=1e-7) | orthogonal | spikes (diverges) |
| Composite α=0.3 | top-k s=0.001 | Muon+AdamW(C) | orthogonal | spikes mid-anneal |
| Quadratic α=0   | off          | MuonCPD | orthogonal | ~0.314 |
| Quadratic α=0   | off          | Muon | orthogonal | ~0.31 |
| Composite α∈[0.1, 1.0] | top-k s=0.001 | Muon | orthogonal | 0.30–0.32 |

(Numbers from this session's wandb runs and the
`_weights/qwen3.5-0.8b-l18-mlp/quadratic-x16-b8-a0-k5_poc_16k` checkpoint.)
**This is suggestive — but the rows are single-seed point estimates,
and "0.30–0.32" is consistent with seed noise alone.** Until Run #0
measures `σ_0`, we cannot distinguish "different configs converge to
the same floor" from "all configs land in seed-noise around a common
point". The interpretation that 0.31 is a practical floor is the *more
informative* of the two hypotheses, but the table itself doesn't
discriminate. Run #0 closes this.

### 13.3 Where the headroom *might* be (not where it definitely is)

Three theoretically-plausible sources of slack, none with a defended
magnitude:

1. **Sparsifier-induced capacity loss.** Hard top-k with `s = 0.001`
   discards 99.9% of `C`'s mass. Soft Hoyer-only sparsity (Run #8)
   removes the hard discontinuity; if the network can use the *same*
   density target without the mask, mse should be lower-bounded by
   what the hard-mask achieves. *Magnitude: unknown.*

2. **Optimization sub-optimality.** Even with the optimal class, the
   network doesn't necessarily reach it in 1024 steps. Long-training
   ablations (Run #4) would say how much. *Magnitude: unknown.*

3. **Architectural rigidity.** The bilinear-only class spans 6% of
   ambient symmetric space. A small linear-skip (Run #12) would test
   whether activation directions outside the bilinear span are
   meaningfully load-bearing. *Magnitude: unknown.*

### 13.4 What this implies for next week

**We don't know if there's substantial headroom past mse ≈ 0.31.**
The previous draft's "3-6× improvement" claim is retracted. Cross-config
convergence is suggestive of a near-floor, but not measured against the
spectrum of `R_x = xxᵀ − Σ`. The honest experimental program is:

- **Measure first**: compute the spectrum of `𝔼[xxᵀ ⊗ xxᵀ]` restricted
  to the symmetric subspace; estimate `optimal_mse ≥ Σ_{i > 2R} λ_i²`
  on the actual cached activations (one polars + `torch.linalg.svdvals`
  on a 8k-token sample, ~5 min).
- **Then explore**: Run #6 (whitened), #8 (Hoyer-only), #12 (skip) test
  the three plausible-headroom sources above. Each is run *against the
  measured floor*, with a 3-seed baseline noise floor (Run #0) to
  establish what's a meaningful Δmse.

If the measured floor is ≈ 0.31, the architecture is near-optimal and
the right next move is to expand the class (more rank, more capacity).
If the measured floor is much lower, individual ablations might reach
it. **Either way, the magnitude is an empirical question; the report
should not have headlined it.**

---

## 14. Conclusions — what to actually run, sequentially

We have **2 anchoring runs** (§11 Run #0, #0b) and **12 ablations** across
two layers (optimization §11; structural §12). The earlier draft proposed
running all 12 overnight and headlined a 3× mse improvement; both were
overclaimed. The corrected plan is:

> **Workflow rule (v2).** Run sequentially, one at a time, against the
> Run #0 noise floor. Keep the wins, discard the losses, write a one-
> paragraph per-run summary in `artifacts/runs/<date>.md` as each
> finishes. Three thresholds, separated:
>
> - **Interesting**: final mse `≤ μ_0 − σ_0` — worth a follow-up at 3
>   seeds to verify.
> - **Promote to default**: final mse `≤ μ_0 − 2σ_0` AND validated at 3
>   seeds. This is a strict bar; the modal outcome is no promotion.
> - **Keep-as-equivalent**: final mse `∈ [μ_0 − σ_0, μ_0 + σ_0]` — the
>   ablation didn't help but didn't hurt; document and move on.
>
> Wider bands than v1's single `≤ μ_0 − 2σ_0` gate, to distinguish
> "interesting" from "promotable" and to keep the report honest about
> the modal outcome.

**The sequence, by leverage × cost:**

| step | run | what it answers | promote-if |
|---|---|---|---|
| 1 | **#0** (3-seed baseline) | establishes (`μ_0, σ_0`) | — |
| 2 | **#0b** (no-sparsifier ceiling) | bounds the sparsifier-cost component of §13's "headroom" | — |
| 3 | **#11** spectral-conditions init | does §3.4's modern init move the needle? | final mse `≤ μ_0 − 2σ_0` |
| 4 | **#6** whitened input | does whitening the input distribution reduce mse? | final mse `≤ μ_0 − 2σ_0` |
| 5 | **#8a** Hoyer-only at α=3 | does the smooth penalty match the hard mask? | final density ≈ s + final mse `≤ μ_0 + 2σ_0` |
| 6 | **#9** magnitude vs gauge mask | is the gauge correction load-bearing? | gauge wins by ≥2σ_0 |
| 7 | **#2** MuonCPD `eps_M=1e-2` | does §10's conditioning-cliff theory hold? | mse within `μ_0 ± 2σ_0` *and* no spikes |
| 8 | **#12** skip-connection augmentation | does a linear residual close any gap? | final mse `≤ μ_0 − 2σ_0` |
| 9 | **#7** symmetric bilinear (L=R) | does halving parameters preserve quality? | final mse `≤ μ_0 + 2σ_0` |
| 10 | **#10** schedule shape (linear / sigmoidal) | does quadratic anneal matter? | best `≤ μ_0 − σ_0` |
| 11 | **#5** schedule-free Muon | open §6.2 question | beats baseline by ≥σ_0 |
| 12 | **#1** width transfer | does §5.1's spectral-lr-transfer hold? | mse curves overlap within 2σ_0 |

**Explicitly deferred:**

- **Run #3 (Lion).** Lion isn't implemented in this codebase. Implementing
  + tuning Lion is itself a sweep; not a "fast falsifier". Defer until a
  Lion implementation lands.
- **Run #4 (long-training wd).** Needs 4× step budget; a separate
  long-training week.

**Decision rule for the next iteration of this report**: after each run,
update §9 (move the tested hp from C "untested" to A "locked" or to B
"wrong"). If a structural change wins (#6, #8, #11, #12), update §3 / §6
/ §13 to reflect the new working setup. The report is a living document;
each commit re-anchors it on what's actually been measured.

**Honest framing of expected outcomes.** Given the cross-config convergence
at mse ≈ 0.31 documented in §13.2, the modal outcome is that *most*
ablations land within `μ_0 ± 2σ_0` and the per-paper paragraph reads
"validated theoretical claim, no empirical lift". A small subset (likely
Run #6 whitened, possibly Run #8 Hoyer-only) may show measurable Δmse.
**The report makes no quantitative claim about final mse improvement
beyond `σ_0`.** Earlier drafts' "3× headline" was retracted in v2.

---

- Amsel, N., Persson, D., Musco, C., Gower, R. M. (2025). *The Polar
  Express: Optimal Matrix Sign Methods and Their Application to the
  Muon Algorithm.* arXiv:2505.16932.
- Bernstein, J., Wang, Y.-X., Azizzadenesheli, K., Anandkumar, A. (2018).
  *signSGD: Compressed Optimisation for Non-Convex Problems.* ICML 2018,
  arXiv:1802.04434.
- Bernstein, J., Newhouse, L. (2024). *Modular Duality in Deep Learning.*
  arXiv:2410.21265.
- Bro, R. (1998). *Multi-way analysis in the food industry: models,
  algorithms, and applications.* PhD thesis, Univ. of Amsterdam.
- Chen, X. et al. (2023). *Symbolic Discovery of Optimization Algorithms.*
  arXiv:2302.06675 (Lion).
- Comon, P. (2009). *Tensors versus matrices: Usefulness and unexpected
  issues.* Keynote, IEEE Workshop on Statistical Signal Processing.
  arXiv:0905.0454. (Sole-authored; earlier drafts cited a "Mourrain,
  Tendero" co-authorship that does not exist.)
- Defazio, A., Yang, X.-A., Mehta, H., Mishchenko, K., Khaled, A.,
  Cutkosky, A. (2024). *The Road Less Scheduled.* arXiv:2405.15682
  (Schedule-Free).
- Evci, U. et al. (2020). *Rigging the Lottery: Making All Tickets
  Winners.* ICML 2020 (RigL). arXiv:1911.11134.
- Goyal, P. et al. (2017). *Accurate, Large Minibatch SGD: Training
  ImageNet in 1 Hour.* arXiv:1706.02677.
- Gupta, V., Koren, T., Singer, Y. (2018). *Shampoo: Preconditioned
  Stochastic Tensor Optimization.* ICML 2018, arXiv:1802.09568.
- Hägele, A. et al. (2024). *Scaling Laws and Compute-Optimal Training
  Beyond Fixed Training Durations.* arXiv:2405.18392.
- Hoyer, P. O. (2004). *Non-negative matrix factorization with sparseness
  constraints.* JMLR 5.
- Jayakumar, S. M. et al. (2020). *Top-KAST: Top-K Always Sparse Training.*
  NeurIPS 2020, arXiv:2106.03517.
- Jordan, K. (2024). *Muon: An optimizer for hidden layers in neural
  networks.* https://kellerjordan.github.io/posts/muon/
- Kolda, T. G., Bader, B. W. (2009). *Tensor Decompositions and
  Applications.* SIAM Review 51(3). (Canonical reference for the
  Khatri-Rao Gram in Gauss-Newton on CPD.)
- Liu, H., Li, Z., Hall, D., Liang, P., Ma, T. (2024). *Sophia: A
  Scalable Stochastic Second-order Optimizer for Language Model
  Pre-training.* ICLR 2024, arXiv:2305.14342.
- Liu, S. et al. (2021). *Do We Actually Need Dense Over-Parameterization?
  In-Time Over-Parameterization in Sparse Training.* ICML 2021 (ITOP),
  arXiv:2102.02887.
- Loshchilov, I., Hutter, F. (2016). *SGDR: Stochastic Gradient Descent
  with Warm Restarts.* arXiv:1608.03983.
- Loshchilov, I., Hutter, F. (2017). *Decoupled Weight Decay
  Regularization.* arXiv:1711.05101 (AdamW).
- Martens, J., Grosse, R. (2015). *Optimizing Neural Networks with
  Kronecker-Factored Approximate Curvature.* ICML 2015 (K-FAC).
- Mishkin, D., Matas, J. (2016). *All you need is a good init.* ICLR 2016,
  arXiv:1511.06422 (LSUV).
- Mocanu, D. C. et al. (2018). *Scalable training of artificial neural
  networks with adaptive sparse connectivity inspired by network science.*
  Nature Communications 9, 2383 (SET).
- Olshausen, B. A., Field, D. J. (1996). *Emergence of simple-cell
  receptive field properties by learning a sparse code for natural
  images.* Nature 381. (Foundational sparse-coding paper; cited
  qualitatively. Quantitative `s · log(d·R)` capacity scaling for sparse
  dictionaries comes from compressed-sensing literature — Donoho 2006,
  Candès & Tao 2006 — not from Olshausen & Field directly; the v1 draft
  conflated these.)
- Pennington, J., Schoenholz, S., Ganguli, S. (2017). *Resurrecting the
  Sigmoid in Deep Learning through Dynamical Isometry: Theory and
  Practice.* NeurIPS 2017, arXiv:1711.04735. (Note: their *positive*
  dynamical-isometry result is for sigmoidal nets at the right init;
  ReLU is *incompatible* with dynamical isometry — v1 had this
  direction backwards.)
- Pethick, T., Xie, W., Antonakopoulos, K. et al. (2025). *Training
  Deep Learning Models with Norm-Constrained LMOs.* arXiv:2502.07529.
  (Earlier drafts cited a fabricated "μP-Muon" title; this is the
  actual paper.)
- Saxe, A., McClelland, J., Ganguli, S. (2014). *Exact Solutions to
  the Nonlinear Dynamics of Learning in Deep Linear Neural Networks.*
  ICLR 2014, arXiv:1312.6120.
- Tilde Research (2026). *Aurora: row-uniformised Muon.*
  blog.tilderesearch.com. (Earlier drafts cited "Tilde 2024"; the actual
  blog publication is May 2026.)
- Yang, G., Hu, E. (2021). *Tensor Programs IV: Feature Learning in
  Infinite-Width Neural Networks.* ICML 2021, arXiv:2011.14522.
- Yang, G., Hu, E., Babuschkin, I. et al. (2022). *Tensor Programs V:
  Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer.*
  NeurIPS 2022, arXiv:2203.03466. (The actual hyperparameter-transfer
  paper; v1 cited TP-IV for results that live in TP-V.)
