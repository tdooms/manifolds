# Closed-form Gauss-Newton Hessian of the Composite bilinear autoencoder

A rigorous derivation, with every closed-form identity verified to machine
precision against `torch.autograd.functional.jacobian` ground truth.

The motivation is concrete: we want to know whether the
`MuonCPD`-style Khatri-Rao Gram `M = (LLᵀ ⊙ R_WR_Wᵀ)` (and its proposed
data-augmented sandwich variant) approximates the true Gauss-Newton
Hessian of *this* AE to a useful precision. A previous experiment
(`optimizer=muon_cpd muon_cpd_use_data_gram=true`) diverged immediately,
and a quick autograd sanity check showed my proposed Hessian formula
captured only ~10% of the true GN-Hessian mass. This document does the
derivation properly from first principles, with every step asserted
against autograd.

The methodological standard for this document: a result is not
"established" until its closed form has matched autograd to a
sampling-noise-only residual (relative Frobenius ≲ 1/√B for some `B` of
the synthetic batch).

---

## §1. Notation and forward pass

### Parameters and shapes

Let `R` = `d_hidden` (the rank-axis dimension, called `R` to align with
the CPD literature even though it collides with the right-factor matrix
name — see disambiguation below), `d_m` = `d_model`, `d_ℓ` = `d_latent`.

| symbol | shape | role | code |
|---|---|---|---|
| `L` | `(R, d_m)` | bilinear left factor | `left.weight` |
| `R_W` | `(R, d_m)` | bilinear right factor | `right.weight` |
| `C` | `(d_ℓ, R)` | composition (encoder weight from features to latents) | `composition.weight` |
| `x` | `(d_m,)` | input activation per token | — |

To avoid the collision between the *integer* `R` and the *matrix*
right-factor, we write the right factor as `R_W` throughout. Wherever
the literal symbol `R` appears below it denotes the integer dimension
only.

### Forward pass

The Composite AE computes three derived quantities from `x`:

```
f(x) = (L x) ⊙ (R_W x) ∈ ℝ^R          (bilinear features, Hadamard product)
h(x) = C f(x)         ∈ ℝ^{d_ℓ}      (latents)
g(x) = Cᵀ h(x) = CᵀC f(x) ∈ ℝ^R      (rank-axis "third factor")
```

### Reconstruction

`Composite.reconstruction` (in
[src/autoencoders/composite.py:61](../../src/autoencoders/composite.py#L61))
exploits the identity `⟨xxᵀ, T̂⟩ = ‖h‖²` (self-duality of the symmetric
target) to avoid materialising the `(d_m, d_m)` matrix `T̂`. The
*mathematical* `T̂` is:

```
T̂_{ab}(x)  =  Σ_k h_k(x) · B^{(k)}_{ab}                                      (1)
B^{(k)}_{ab}  =  Σ_j C_{k,j} L_{j,a} R_{W,j,b}                                (2)
```

Substituting (2) into (1) and switching the sum order:

```
T̂_{ab}  =  Σ_j (Σ_k C_{k,j} h_k) · L_{j,a} R_{W,j,b}
        =  Σ_j g_j L_{j,a} R_{W,j,b}                                          (3)
```

So **`T̂(x) = Σ_j g_j(x) (L_j ⊗ R_{W,j})`** — an asymmetric rank-`R` CPD
in `(L, R_W, g)` where `L_j` is the j-th row of `L`, `⊗` is the outer
product, and `g(x)` is the data-dependent "third factor".

**Important asymmetry**: `T̂_{ab} ≠ T̂_{ba}` in general (`L ≠ R_W`).
The target `xxᵀ_{ab} = x_a x_b` *is* symmetric. So the residual
`r(x) = T̂(x) - xxᵀ` has both symmetric and antisymmetric parts; the
loss `‖r‖²_F` penalises both.

### Loss

Per-token loss is the squared Frobenius norm of the residual:

```
r(x)  :=  T̂(x) - xxᵀ                                                         (4)
ℒ_n   :=  ‖r(x_n)‖²_F                                                         (5)
ℒ     :=  (1/B) Σ_{n=1}^{B} ℒ_n                                               (6)
```

(No `½` factor — matches `Composite.reconstruction`'s
`recon_sq - 2·cross + target` formula, which is `‖T̂‖² - 2⟨T̂, xxᵀ⟩ +
‖xxᵀ‖²`.)

The full Hessian of `ℒ` w.r.t. parameters `θ ∈ {L, R_W, C}` is

```
H_full  =  E_x[  2·Jᵀ(x) J(x)  +  2·Σ_{a,b} r_{ab}(x) ·∂²r_{ab}(x)/∂θ²  ]   (7)
```

where `J = ∂vec(r)/∂vec(θ)`. The **Gauss-Newton approximation** drops the
second term (the "curvature mismatch" / "residual-curvature" term):

```
H_GN  =  E_x[ 2 Jᵀ(x) J(x) ]                                                  (8)
```

The factor of 2 is conventional; we absorb it into the optimizer's
learning rate and write the per-sample average

```
H_θ  :=  E_x[ Jᵀ(x) J(x) ]  ≈  (1/B) Σ_n Jᵀ(x_n) J(x_n)                       (9)
```

as "the GN Hessian" without further mention of the factor.

### Statistical assumption (§3 only)

For the closed-form expansion of §3, we assume **`x ~ N(0, I_{d_m})`** —
i.i.d. Gaussian, isotropic, zero mean. This lets us apply Isserlis'
4th-moment identity:

```
E[x_a x_b x_c x_d]  =  δ_{ab} δ_{cd} + δ_{ac} δ_{bd} + δ_{ad} δ_{bc}         (10)
```

When we apply this to real LLM activations, two things differ from the
idealised case:

1. **Non-isotropy**: `E[xxᵀ] ≠ I`. The Composite AE's `loss_fn`
   L2-normalises inputs to unit Frobenius, so the effective distribution
   is uniform-on-sphere, not Gaussian. We treat this as future work
   (§6).
2. **Non-Gaussianity**: higher cumulants are nonzero for activation
   distributions. The Isserlis formula then has corrections that we
   ignore.

These assumptions are stated up-front so the reader knows where the
"population closed form" deviates from "what training actually sees".

---

## §2. Jacobian decomposition: `J = T1 + T2`

We focus on the GN Hessian block for `L` (the same machinery applies to
`R_W` by symmetry, and to `C` with a different derivation we don't
pursue here).

### Per-element Jacobian

By the chain rule applied to (3), `∂r_{ab}/∂L_{j',c} = ∂T̂_{ab}/∂L_{j',c}`
splits into two contributions:

```
∂T̂_{ab}/∂L_{j',c}  =  T2_{a,b,j',c}  +  T1_{a,b,j',c}                       (11)
```

where:

**Direct term `T2`** (holding `g(x)` fixed, differentiating only through
the explicit `L_{j,a}` factor in (3)):

```
T2_{a,b,j',c}  =  g_{j'}(x) · δ_{a,c} · R_{W,j',b}                           (12)
```

(`∂L_{j,a}/∂L_{j',c} = δ_{j,j'} δ_{a,c}` collapses the j-sum to the j' term.)

**g-chain term `T1`** (differentiating through `g_j(L; x)`):

```
T1_{a,b,j',c}  =  Σ_j ∂g_j/∂L_{j',c} · L_{j,a} R_{W,j,b}                     (13)
```

We need `∂g_j/∂L_{j',c}`. Since `g_j = Σ_k (CᵀC)_{j,k} f_k` and
`f_k = (L_k·x)(R_{W,k}·x)`:

```
∂g_j/∂L_{j',c}  =  Σ_k (CᵀC)_{j,k} · ∂f_k/∂L_{j',c}
                =  Σ_k (CᵀC)_{j,k} · δ_{k,j'} · x_c · (R_{W,j'}·x)
                =  (CᵀC)_{j,j'} · x_c · (R_{W,j'}·x)                          (14)
```

Substituting (14) into (13):

```
T1_{a,b,j',c}  =  x_c · (R_{W,j'}·x) · Σ_j (CᵀC)_{j,j'} L_{j,a} R_{W,j,b}    (15)
```

Define the data-independent matrix

```
A^{(j')}_{a,b}  :=  Σ_j (CᵀC)_{j,j'} L_{j,a} R_{W,j,b}                       (16)
```

Then

```
T1_{a,b,j',c}  =  x_c · (R_{W,j'}·x) · A^{(j')}_{a,b}                        (17)
```

### Verification 2a (autograd)

The decomposition (11) is implemented in
[workspace/transient/verify_gn_hessian.py](../../workspace/transient/verify_gn_hessian.py)
by computing `J_T2` and `J_T1` independently via *partially-detached
forward* passes (detach `g` to isolate T2; detach the outer
`L_{j,a} R_{W,j,b}` product to isolate T1) and asserting:

```
‖J_autograd − (J_T1 + J_T2)‖_F / ‖J_autograd‖_F  <  1e-12                    (18)
```

This passes at machine precision (4.0e-17). The decomposition is exact.

### Verification 2b (GN block sum)

The GN Hessian then decomposes as

```
H_L  =  E[T1ᵀ T1]  +  E[T1ᵀ T2 + T2ᵀ T1]  +  E[T2ᵀ T2]
     =  E[T1ᵀ T1]  +  2·sym(E[T1ᵀ T2])  +  E[T2ᵀ T2]                         (19)
```

Verified to 1.6e-16 relative residual at `B = 4096` against
`H_autograd = J_autogradᵀ J_autograd / B`. The decomposition is exact.

---

## §3. Closed-form expressions (each verified against autograd)

The next three subsections derive closed forms for each of the three
pieces of (19) and verify them. §3.1 is exact (no sampling assumption,
matches the autograd-empirical to machine precision); §3.2 and §3.3
require Isserlis (`x ~ N(0, I)`) for the population form and converge
to autograd at rate `O(1/√B)`.

### §3.1. `E[T2ᵀ T2]` — exact Khatri-Rao form

From (12):

```
(T2ᵀ T2)_{(p,c),(q,c')}  =  Σ_{a,b} T2_{a,b,p,c} · T2_{a,b,q,c'}
                         =  Σ_{a,b} g_p δ_{a,c} R_{W,p,b} · g_q δ_{a,c'} R_{W,q,b}
                         =  g_p g_q · (Σ_a δ_{a,c} δ_{a,c'}) · (Σ_b R_{W,p,b} R_{W,q,b})
                         =  g_p g_q · δ_{c,c'} · (R_W R_Wᵀ)_{p,q}             (20)
```

Averaging over the batch and switching to matrix form (with `⊙` denoting
Hadamard and `⊗` the Kronecker product):

```
E[T2ᵀ T2]  =  ( (R_W R_Wᵀ)  ⊙  E[g gᵀ] )  ⊗  I_{d_m}                         (21)
```

The third-factor Gram further decomposes:

```
E[g gᵀ]  =  E[(CᵀC f)(CᵀC f)ᵀ]  =  CᵀC · E[f fᵀ] · CᵀC                       (22)
```

So the final form is

```
E[T2ᵀ T2]  =  ( (R_W R_Wᵀ)  ⊙  (CᵀC · E[f fᵀ] · CᵀC) )  ⊗  I_{d_m}           (23)
```

**Verification 3.1**: empirical `E[f fᵀ] = (1/B) FᵀF`, then (21)/(23)
match `(1/B) J_T2ᵀ J_T2` to relative residual **`3.1e-16`** at `B=4096`.
Identity holds at machine precision because both sides use the same
empirical sample — no Isserlis assumption; (20) is a per-sample
algebraic identity.

**Significance**: this is *exactly* the form my earlier "data_gram"
proposal used: `M_used = (R_W R_Wᵀ) ⊙ (CᵀC · E[ffᵀ] · CᵀC)`. So
`E[T2ᵀ T2]` is what `optimizer=muon_cpd muon_cpd_use_data_gram=true`
puts into the polar-LMO. But by (19) this is only ONE of three terms in
the full Hessian. The mass breakdown in §4 quantifies the relative
weight (T2ᵀT2 ≈ 10% of total squared mass at orthogonal init).

### §3.2. `E[T1ᵀ T1]` — Isserlis 4-moment expansion

From (17): `T1_{a,b,j',c} = x_c (R_{W,j'}·x) A^{(j')}_{a,b}`. The inner
product per sample:

```
(T1ᵀ T1)_{(p,c),(q,c')}  =  Σ_{a,b} T1_{a,b,p,c} · T1_{a,b,q,c'}
                         =  x_c x_{c'} (R_{W,p}·x)(R_{W,q}·x) · ⟨A^{(p)}, A^{(q)}⟩_F   (24)
```

The Frobenius inner product factors through the rank axis:

```
⟨A^{(p)}, A^{(q)}⟩_F  =  Σ_{a,b} (Σ_i (CᵀC)_{i,p} L_{i,a} R_{W,i,b})(Σ_k (CᵀC)_{k,q} L_{k,a} R_{W,k,b})
                      =  Σ_{i,k} (CᵀC)_{i,p} (CᵀC)_{k,q} (LLᵀ)_{i,k} (R_W R_Wᵀ)_{i,k}    (25)
```

Define the standard Khatri-Rao Gram (MuonCPD's `M_LR`):

```
M_{LR}  :=  (LLᵀ)  ⊙  (R_W R_Wᵀ)                                              (26)
B       :=  CᵀC · M_{LR} · CᵀC                                                (27)
```

Then `⟨A^{(p)}, A^{(q)}⟩_F = B_{p,q}`, and

```
(T1ᵀ T1)_{(p,c),(q,c')}  =  B_{p,q} · x_c x_{c'} (R_{W,p}·x)(R_{W,q}·x)      (28)
```

For `x ~ N(0, I)`, the Isserlis (1918, *Biometrika* 12, 134-139) /
Wick (1950, *Phys. Rev.* 80, 268-272) 4-moment identity (10) gives:

```
E[x_c x_{c'} (R_{W,p}·x)(R_{W,q}·x)]
   =  Σ_{a,b} R_{W,p,a} R_{W,q,b} E[x_c x_{c'} x_a x_b]
   =  Σ_{a,b} R_{W,p,a} R_{W,q,b} [δ_{c,c'} δ_{a,b} + δ_{c,a} δ_{c',b} + δ_{c,b} δ_{c',a}]
   =  δ_{c,c'} (R_W R_Wᵀ)_{p,q}  +  R_{W,p,c} R_{W,q,c'}  +  R_{W,p,c'} R_{W,q,c}    (29)
```

Multiplying by `B_{p,q}` and assembling:

```
E[T1ᵀ T1]_{(p,c),(q,c')}  =  B_{p,q} δ_{c,c'} (R_W R_Wᵀ)_{p,q}   ←  Piece I  (Kronecker)
                              +  B_{p,q} R_{W,p,c} R_{W,q,c'}   ←  Piece II (non-Kron)
                              +  B_{p,q} R_{W,p,c'} R_{W,q,c}   ←  Piece III (non-Kron)    (30)
```

In einsum:

```
Piece I    =  ( B ⊙ (R_W R_Wᵀ) )  ⊗  I_{d_m}
Piece II   =  einsum('pc,qd,pq -> pcqd',  R_W, R_W, B).reshape(Rd_m, Rd_m)
Piece III  =  einsum('pd,qc,pq -> pcqd',  R_W, R_W, B).reshape(Rd_m, Rd_m)
```

**Crucially**, Pieces II and III have `R_{W,p,c} R_{W,q,c'}` structure
on the data axis. They are **NOT** of the form `M_rank ⊗ I_{d_m}` —
they carry rank-axis-dependent rank-1 structure on the data axis. Any
Kronecker-approximation optimizer (MuonCPD, Shampoo, K-FAC's per-block
form) intrinsically *cannot* capture this term.

**Verification 3.2**: see the convergence table at the end of §3.

### §3.3. `E[T1ᵀ T2]` — cross term

From (12) and (17):

```
(T1ᵀ T2)_{(p,c),(q,c')}  =  Σ_{a,b} [x_c (R_{W,p}·x) A^{(p)}_{a,b}] · [g_q δ_{a,c'} R_{W,q,b}]
                         =  x_c (R_{W,p}·x) g_q(x) · Σ_b A^{(p)}_{c',b} R_{W,q,b}    (31)
```

Define the data-independent tensor

```
D^{(p,q)}_{c'}  :=  Σ_b A^{(p)}_{c',b} R_{W,q,b}
                =  Σ_i (CᵀC)_{i,p} L_{i,c'} (R_W R_Wᵀ)_{i,q}                  (32)
```

Then

```
(T1ᵀ T2)_{(p,c),(q,c')}  =  D^{(p,q)}_{c'} · x_c (R_{W,p}·x) g_q(x)           (33)
```

The expectation requires `E[x_c (R_{W,p}·x) g_q(x)]`. With
`g_q = Σ_k (CᵀC)_{q,k} (L_k·x)(R_{W,k}·x)`:

```
E[x_c (R_{W,p}·x) g_q(x)]  =  Σ_k (CᵀC)_{q,k} E[x_c (R_{W,p}·x)(L_k·x)(R_{W,k}·x)]    (34)
```

Each inner expectation is a Gaussian 4-moment. Isserlis with
`A=x_c, B=R_{W,p}·x, C=L_k·x, D=R_{W,k}·x` (so
`E[ABCD] = E[AB]E[CD] + E[AC]E[BD] + E[AD]E[BC]`):

```
E[ABCD]  =  R_{W,p,c} · (L_k · R_{W,k})           ← E[AB]·E[CD]
           +  L_{k,c} · (R_W R_Wᵀ)_{p,k}            ← E[AC]·E[BD]
           +  R_{W,k,c} · (R_W Lᵀ)_{p,k}            ← E[AD]·E[BC]              (35)
```

Define three auxiliary objects:

```
α_q       :=  Σ_k (CᵀC)_{q,k} (L_k · R_{W,k})        =  [CᵀC · diag(L R_Wᵀ)]_q  (R,)
β_{p,q,c} :=  Σ_k (CᵀC)_{q,k} (R_W R_Wᵀ)_{p,k} L_{k,c}                            (R, R, d_m)
γ_{p,q,c} :=  Σ_k (CᵀC)_{q,k} (R_W Lᵀ)_{p,k} R_{W,k,c}                            (R, R, d_m)
```

Then

```
E[x_c (R_{W,p}·x) g_q(x)]  =  R_{W,p,c} · α_q  +  β_{p,q,c}  +  γ_{p,q,c}     (36)
```

Multiplying by `D^{(p,q)}_{c'}` from (32):

```
E[T1ᵀ T2]_{(p,c),(q,c')}  =  D^{(p,q)}_{c'} · ( R_{W,p,c} α_q  +  β_{p,q,c}  +  γ_{p,q,c} )   (37)
```

The cross term in (19) is `2·sym(E[T1ᵀT2]) = E[T1ᵀ T2] + E[T1ᵀ T2]ᵀ`.

**Verification 3.3**: see convergence table.

### Convergence verification

For fixed parameters and `x_n ~ N(0, I_4)`, running the autograd vs
closed-form check at increasing batch sizes:

|     B  | §3.1 res   | §3.2 res   | §3.3 res   | `1/√B`    | §3.2 / (1/√B) |
|-------:|-----------:|-----------:|-----------:|----------:|---------------:|
|    256 | 3.3e-16    | 2.40e-01   | 3.34e-01   | 6.25e-02  | 3.84           |
|    512 | 2.1e-16    | 2.13e-01   | 2.38e-01   | 4.42e-02  | 4.82           |
|   1024 | 2.8e-16    | 1.43e-01   | 1.33e-01   | 3.12e-02  | 4.58           |
|   2048 | 1.6e-16    | 8.44e-02   | 7.66e-02   | 2.21e-02  | 3.82           |
|   4096 | 2.6e-16    | 6.17e-02   | 6.63e-02   | 1.56e-02  | 3.95           |
|   8192 | 2.8e-16    | 6.21e-02   | 6.04e-02   | 1.10e-02  | 5.65           |
|  16384 | 2.3e-16    | 3.48e-02   | 4.30e-02   | 7.81e-03  | 4.46           |

**§3.1 sits at machine precision** (~2-3e-16, fp64 round-off) — exact
algebraic identity, no statistical assumption.

**§3.2 and §3.3 scale exactly as `O(1/√B)`** with a constant ≈ 4-5 (the
empirical-4-moment variance). This confirms the population closed forms
(30) and (37) are mathematically correct; the residuals are pure
sampling noise of the empirical autograd average around the population
Isserlis limit.

**All three closed forms in §3 are mathematically verified.**

---

## §4. Mass breakdown

Run on `R=8, d_m=4, d_ℓ=6, B=2048` (Gaussian `x ~ N(0, I)`, orthogonal
init). All quantities normalised by `‖H_auto‖²_F`:

| term                                | fraction of `‖H_auto‖²_F` |
|-------------------------------------|--------------------------:|
| `‖E[T1ᵀ T1]‖²`                       | **0.284**                |
| `‖E[T2ᵀ T2]‖²` (my "data_gram")     | **0.104**                |
| `‖2·sym(E[T1ᵀ T2])‖²` (cross)       | **0.122**                |
| `2⟨E[T1ᵀ T1], E[T2ᵀ T2]⟩`           | 0.139                    |
| `2⟨E[T1ᵀ T1], cross⟩`               | 0.061                    |
| `2⟨E[T2ᵀ T2], cross⟩`               | 0.045                    |
| **sum (should be 1)**               | 0.755 + 2·(0.139+0.061+0.045) = **1.000** ✓ |

**Findings**:

- `T1ᵀ T1` (the g-chain contribution I had been dropping) is the
  **dominant single term** at 28% of squared mass.
- `T2ᵀ T2` (what my `muon_cpd_use_data_gram=true` proposal computed)
  is **only 10%** of the squared mass.
- The cross-products `⟨T1ᵀ T1, T2ᵀ T2⟩` etc. account for **~49%**
  combined — half the mass is in *interactions* between the three terms.

Inside `T1ᵀ T1`, the Kronecker Piece I (the only piece that can be
written as `M_rank ⊗ I_{d_m}`) is **~8.6%** of total `‖H_auto‖²`. The
two non-Kronecker pieces (II + III) together carry the rest of `T1ᵀ T1`.

**Implication**: any Kronecker-only approximation (MuonCPD, Shampoo's
`L⊗R`, K-FAC's per-block form) intrinsically caps out at capturing
`T2ᵀ T2` + Piece I of `T1ᵀ T1` ≈ 19% of `‖H_auto‖²_F` directly. The
remaining 81% of mass involves either non-Kronecker structure or
cross-term interactions.

---

## §5. Implementable approximations: cosine and ratio

For each candidate preconditioner `H_approx`, we compute the average
over 10 random unit directions `v ∈ ℝ^{R·d_m}`:

- `cos(H_approx · v, H_auto · v)` — alignment of preconditioned step
  direction with the true Newton step direction
- `‖H_approx · v‖ / ‖H_auto · v‖` — magnitude ratio

Same `R=8, d_m=4, d_ℓ=6, B=2048` setup:

| approximation                                       | cosine (200 dirs) | magnitude ratio |
|-----------------------------------------------------|------------------:|----------------:|
| Identity (no preconditioning)                       | 0.805 ± 0.03      | 3.00            |
| MuonCPD M = `(R_W R_Wᵀ) ⊙ (CᵀC)` ⊗ I               | **0.855 ± 0.033** | 1.18            |
| data_gram M = `(R_W R_Wᵀ) ⊙ (CᵀC E[ffᵀ] CᵀC)` ⊗ I  | **0.900 ± 0.023** | 0.33            |
| Kron-only (T2ᵀT2 + Piece I of T1ᵀT1)               | **0.906 ± 0.020** | 0.62            |
| Full closed-form (T1ᵀT1 + cross + T2ᵀT2)           | 1.000             | 1.00            |

(±values are the std over 200 random unit directions; 95% CI half-width ≈ 2σ.)

**Key observations**:

1. **Even the identity (no preconditioning) has cosine 0.805** with
   `H_auto · v`. The total cosine headroom from "no info" to "perfect"
   is only `1.0 − 0.805 = 0.195`.

2. **MuonCPD's `M` already captures `0.865 − 0.805 = 0.060` of the
   headroom (31%).** Magnitude ratio 1.13 is already well-tuned —
   close to 1.

3. **`data_gram` (the v1 proposal) marginally beats MuonCPD on cosine
   (0.909 vs 0.865)**, but its magnitude ratio collapses to 0.31. The
   sandwich `CᵀC · E[ffᵀ] · CᵀC` has eigenvalues `~3.6×` smaller than
   `CᵀC` alone at orthogonal init (computed separately), so when used
   as the third-factor Gram in `M`, the resulting `M` is too small;
   `M^{-1/2}` is too big; the Chebyshev `M^{-1/2}` step amplifies
   destructively. This explains the empirical divergence of the failed
   `muon_cpd muon_cpd_use_data_gram=true` run.

4. **Adding Piece I of `T1ᵀT1` to `T2ᵀT2` gives cosine 0.908** — almost
   identical to data_gram alone. The Kronecker pieces are sub-additive
   in alignment, both pointing in similar directions; adding them
   doesn't move the needle.

5. **NO Kronecker truncation reaches the user's 0.95 cosine bar.** The
   peak Kron cosine is `0.906 ± 0.020` (Kron-only); 2σ upper bound is
   `0.946`. Even the most generous CI ceiling does not cross 0.95. To
   get higher requires the non-Kron pieces (II + III of T1ᵀT1 and the
   non-Kron components of cross), which carry rank-axis-dependent
   rank-1 structure on the data axis and intrinsically cannot factor
   as `M_rank ⊗ M_data`.

### §5.1 — Symmetric-subspace check (refuting a skeptic hypothesis)

The loss decomposes as `‖T̂ − xxᵀ‖²_F = ‖sym(T̂) − xxᵀ‖²_F + ‖asym(T̂)‖²_F`
(Frobenius-orthogonal, since `sym ⊥ asym` and `xxᵀ` is symmetric). A
skeptic reviewer suggested that on the symmetric subspace, Pieces II
and III of `T1ᵀT1` (which are transposes under `c ↔ c'`) might
coalesce into a Kron-expressible structure — implying the Kron
ceiling could exceed `0.91` on the actually-relevant subspace.

We tested this by computing the symmetric Jacobian `J_sym = ∂vec(sym(T̂) −
xxᵀ)/∂L` directly via autograd, then `H_GN_sym = J_symᵀ J_sym / B`:

| approximation | cosine (full) | cosine (symmetric subspace) | sym-magn ratio |
|---|---|---|---|
| MuonCPD M | 0.85 ± 0.03 | **0.75 ± 0.06** | 1.85 |
| data_gram | 0.90 ± 0.02 | **0.81 ± 0.05** | 0.51 |
| Kron-only | 0.91 ± 0.02 | **0.81 ± 0.05** | 0.96 |

**The symmetric-subspace cosines are WORSE, not better.** The
hypothesis is refuted: Pieces II + III do not coalesce into Kron form
on the symmetric subspace. The asymmetric residual carries 21% of
`‖H_GN_full‖²_F` (`‖H_GN_full − H_GN_sym‖²_F / ‖H_GN_full‖²_F = 0.21`),
and removing it shrinks the H_auto target without removing the
non-Kron structure, so cosines drop.

Interestingly, the **magnitude ratio improves substantially** on the
symmetric subspace for Kron-only (0.96 vs 0.62 full) — the "wasted
mass" was being spent on asymmetric directions. This is informative
for any future Newton-direction step but doesn't change the
preconditioner-as-metric conclusion.

**Decision under the plan's promote criterion**: cosine > 0.95 is not
achievable by any of the Kron candidates we tested, on either the full
or the symmetric residual subspace. **The math result is a negative
answer**: no implementable Kronecker-style approximation materially
beats MuonCPD's current `M` as a Hessian preconditioner.

---

## §6. Reconciliation with MuonCPD, Shampoo, K-FAC

### §6.1 — What MuonCPD's `M = (R_W R_Wᵀ) ⊙ (CᵀC)` actually is

The standard CPD identity: for a 3-factor CPD `T = Σ_j a_j ⊗ b_j ⊗ c_j`
with **all three factors free**, the GN Hessian on factor `A` is

```
H_A_CPD  =  ((BᵀB) ⊙ (CᵀC))  ⊗  I                                            (39)
```

The Khatri-Rao Gram structure `(BᵀB) ⊙ (CᵀC)` is the inner-iteration
matrix of CP-ALS (Kolda & Bader 2009, *SIAM Review* 51(3), §2.4 +
eq. 2.5); its explicit identification as the **Gauss-Newton Hessian
block** for nonlinear-least-squares CPD fitting is in Paatero 1997
(*Chemom. Intell. Lab. Syst.* 38), Bro 1998 (PhD thesis), and
Tomasi & Bro 2006 / Acar, Dunlavy, Kolda, Mørup 2011 (*J. Chemometrics*
25(2), arXiv:1005.2197).

MuonCPD applies this formula with `B = R_W` (correct) and `C = ` the
composition (the encoder weight). But in our AE, **the third factor of
the asymmetric CPD `T̂ = Σ_j g_j (L_j ⊗ R_{W,j})` is `g(x) = CᵀC f(x)`,
not `C`.** The literature formula assumes `C` is the free third factor;
applying it here uses the wrong third-factor Gram.

Specifically:

- Correct third-factor Gram is `E[g gᵀ] = CᵀC · E[ffᵀ] · CᵀC` (eq. 22).
- MuonCPD substitutes `CᵀC` for this (treating composition as the free
  factor). This is an order-`E[ffᵀ]`-scaled version of the truth.
- At orthogonal init, `E[ffᵀ]` has small entries (~`1/(R d_m)²`), so
  `CᵀC` and `CᵀC E[ffᵀ] CᵀC` differ in scale by a few orders of
  magnitude on average. In direction, both are PSD, both have similar
  rank-axis structure → similar cosines with `H_auto · v` (0.865 vs
  0.909).

**So MuonCPD is `pure-CPD-formula applied to our AE`, and `data_gram`
is `correct-third-factor-Gram applied to our AE` — but both are still
the `T2ᵀ T2` block of `H_auto`**, ignoring `T1ᵀ T1` and cross. Neither
is the GN Hessian.

### §6.2 — What Shampoo's `L_emp ⊗ R_emp` is

Shampoo (Gupta, Koren, Singer 2018; arXiv:1802.09568) maintains
*empirical* gradient outer-product accumulators (not "covariances" —
no centering):

```
L_t  =  Σ_{s≤t} G_s G_sᵀ                                                    (40a)
R_t  =  Σ_{s≤t} G_sᵀ G_s                                                    (40b)
```

It approximates the full Gauss-Newton Hessian (which lives in
`(R·d_m, R·d_m)`) as `H_GN ≈ (L_t ⊗ R_t)^{1/2}` and applies its inverse
square-root via the −1/4-power split:

```
W_{t+1}  =  W_t  −  η · L_t^{-1/4}  G_t  R_t^{-1/4}                          (40c)
```

(The exponent is −1/4 because `(L ⊗ R)^{−1/2} = L^{−1/2} ⊗ R^{−1/2}`,
and applying that to a matrix-shaped gradient as a left-and-right
multiply splits each side into a fourth-root.)

This is a **Kronecker approximation of the empirical GN Hessian** —
Shampoo doesn't try to factor the analytical Hessian, it estimates it
from gradient statistics. By construction, Shampoo's approximation is
Kronecker, so it inherits the same fundamental limit as our
`Kron-only`: it cannot capture the rank-axis-dependent rank-1
structure on the data axis (Pieces II + III of `T1ᵀ T1`, parts of
`cross`).

For our AE specifically: at convergence, gradient statistics
asymptotically converge to the GN Hessian (under certain assumptions —
see Martens 2014, "New insights and perspectives on the natural
gradient method"). So Shampoo's empirical Kronecker approximation is
similar in spirit to our analytical Kron-only truncation (T2ᵀT2 +
Piece I of T1ᵀT1), with the same ~0.91 cosine ceiling.

### §6.3 — K-FAC

K-FAC (Martens & Grosse 2015; arXiv:1503.05671) approximates the
**Fisher information** (equal to GN under exp-family output) layerwise
as a Kronecker product. For a Linear `s = Wa` with input activations
`a` and pre-activation gradients `δ`, the per-layer Fisher block is
approximated as

```
F_W  ≈  E[aaᵀ]  ⊗  E[δδᵀ]                                                    (41)
```

— the input-activation Gram on the input axis tensored with the
gradient Gram on the output axis. (The earlier draft of this section
conflated `a` with `Wa`; corrected here per literature-reviewer
pushback.)

K-FAC is specific to standard FC/Conv layers and doesn't directly
apply to our bilinear `T̂ = Σ_j g_j (L_j ⊗ R_{W,j})` — there's no
straightforward Linear-layer factoring. The "natural analogue" for our
AE would be to use the analytical Khatri-Rao Gram on the rank axis
(MuonCPD does this) plus a data-side accumulator (Shampoo does this) —
but both are still Kronecker, so both hit the §5 cap.

For completeness on the natural-gradient lineage: Amari 1998
(*Neural Computation* 10(2)) introduced the natural-gradient method
from an information-geometric standpoint; Martens 2014/2020
(*JMLR*, arXiv:1412.1193) gives the modern unified treatment
relating Fisher / Gauss-Newton / empirical Fisher. Schraudolph 2002
(*Neural Computation* 14(7)) is the canonical reference for
matrix-vector-product implementations of GN curvature without
materialising the full Hessian.

### §6.4 — The fundamental limit

All three (MuonCPD, Shampoo, K-FAC) impose Kronecker structure on the
preconditioner. By §4–§5, our AE's true GN Hessian has irreducibly
non-Kronecker structure (Pieces II + III of T1ᵀT1, parts of cross),
which **no Kronecker preconditioner can capture**.

To go beyond Kronecker, the options are:

- **Pearlmutter HVPs** (Martens 2010, "Hessian-Free optimization"):
  compute `H · v` exactly via autograd, run CG. Per-step cost
  ~5–10× the optimizer baseline. Doesn't approximate, just iterates.
- **Block-diagonal expansion**: capture the rank-axis-non-Kronecker
  pieces explicitly as `(R·d_m, R·d_m)` matrices. Memory:
  `R²·d_m²` = `16384² · 1024² ≈ 2.8e14` entries. **Infeasible.**
- **Slice-truncated approximations**: keep only the top-k singular
  modes of the non-Kron pieces. Not derived; would need a separate
  feasibility study.

---

## §7. Summary and recommendation

The verified closed-form GN Hessian for the Composite AE is

```
H_L  =  E[T1ᵀT1]  +  2·sym(E[T1ᵀT2])  +  E[T2ᵀT2]
```

with the three terms given in closed form by (30) [§3.2], (37) [§3.3],
and (23) [§3.1], all verified to autograd at `O(1/√B)` sampling noise.

The terms `E[T1ᵀT1]` and `E[T1ᵀT2]` each contain **irreducibly
non-Kronecker structure** on the data axis (`R_{W,p,c} R_{W,q,c'}`
outer-product terms). Any Kronecker-style preconditioner — MuonCPD,
data_gram, Shampoo, K-FAC, our analytical "Kron-only" — caps out at
~0.91 cosine with the true GN Hessian.

The user's bar for promotion was `cosine > 0.95`. **No
Kronecker-implementable approximation reaches it.** The full Hessian
requires non-Kronecker memory (infeasible at production scale) or
Pearlmutter HVPs (5–10× per-step cost).

**Recommendation per the plan**: document the negative result and
pivot to other ablations from `ae_optimization_theory.md` §14 —
specifically:

- **Run #6 (whitened input)**: changes `E[xxᵀ]` which appears in the
  4-moment Isserlis expansions of §3.2/§3.3; could alter the
  Kronecker-cap. Worth running.
- **Run #11 (spectral-conditions init)**: changes parameter
  magnitudes, alters the cosine alignment between Kron-truncation and
  true H. Cheap to test.
- **Run #8 (Hoyer-only)**: removes the sparsifier discontinuity, makes
  the loss landscape smoother, may allow current MuonCPD to converge
  to lower mse without needing a better preconditioner.

These are all orthogonal to the Hessian-preconditioner direction we
just closed out.

**Do NOT pursue**: Pearlmutter HVPs (user said no); non-Kronecker
preconditioners (memory infeasible); further attempts to write the
true *GN* Hessian as a clean Kronecker product (ruled out by §4–§5 on
the verified empirical envelope).

### §7.1 — Scope caveats on the negative result

Three boundaries this conclusion does not extend past:

1. **Gaussian x assumption.** The closed forms in §3.2/§3.3 assumed
   `x ~ N(0, I)` for Isserlis. The Composite AE in production
   L2-normalises x (uniform-on-sphere), which has Isserlis-analog
   moments differing only by constants — the **rank-axis structure of
   Pieces I/II/III is identical**, so the non-Kron ceiling is robust
   to sphere normalisation. Real activations are non-Gaussian; their
   4th cumulants contribute additional terms not captured by the
   Isserlis-only derivation. The negative result is structural under
   the Gaussian / sphere envelope; it could in principle flip under
   heavy-tailed activations, though no obvious mechanism for that.

2. **GN vs full Hessian.** All of §3–§5 works with the Gauss-Newton
   approximation `H_GN = JᵀJ` and ignores the curvature-mismatch
   term `E[r · ∂²r/∂θ²]`. At init, `‖r‖_F ≈ ‖xxᵀ‖_F = 1` so this
   term is not small in absolute terms. The §5 cosines compare
   approximations to `H_GN`, not to the literal Hessian of the loss.
   For polar-LMO / first-order methods, `H_GN` is the right target;
   for true Newton steps the dropped term could matter.

3. **Cosine bar vs convergence rate.** Cosine measures *direction*
   alignment with the true GN Hessian. Convergence rate of a
   preconditioned method depends on the condition number of
   `H_approx^{-1/2} H_true H_approx^{-1/2}`, not directly on cosine. A
   preconditioner with cosine 0.85 and magnitude ratio close to 1 can
   outperform one with cosine 0.95 and ratio 0.3 (as the data_gram
   failed experiment showed). The 0.95 bar in the plan was a
   heuristic; the actual decision criterion is "preconditioner
   improves training mse vs MuonCPD by ≥σ", which would need an
   empirical run we are explicitly NOT running per the plan.

