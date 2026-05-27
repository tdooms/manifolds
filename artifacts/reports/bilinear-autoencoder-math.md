# Mathematical Structure of the Composite Bilinear Autoencoder

This note describes the current `composite` autoencoder in a form that should
be useful to an optimization reviewer. The main point is that the model is not
just "an autoencoder with a bilinear nonlinearity". For the reconstruction MSE,
it is a low-rank positive semidefinite operator on a CP/Khatri-Rao frame of
rank-one matrix atoms. Sparsity and the density regularizer then break several
otherwise-large invariances.

## 1. Implemented Model

Per token, the input activation is normalized:

```text
x <- x / ||x||_2,        x in R^d
T = x x^T
```

The default dimensions are currently:

```text
d = d_model
R = d_hidden = 16384       # number of bilinear atoms
m = d_latent = 8192        # number of latents
```

The trainable parameters are:

```text
L in R^{R x d}
R_w in R^{R x d}
C in R^{m x R}
```

Define rank-one bilinear atoms

```text
A_j = l_j r_j^T
```

where `l_j` and `r_j` are rows of `L` and `R_w`. The atom feature is

```text
f_j(x) = <A_j, x x^T>_F = (l_j^T x)(r_j^T x).
```

The latent vector is

```text
h = C f.
```

The decoder is tied to the same factors. If row `k` of `C` defines

```text
B_k = sum_j C_{k j} A_j,
```

then the reconstructed matrix is

```text
T_hat = sum_k h_k B_k.
```

The implementation does not materialize `B_k` or `T_hat`. It computes the
needed inner products through Khatri-Rao Gram contractions in
`src/bae/primitive.py::tile_recon_sq`.

Tiles are not part of the mathematical model. They only partition the rank
axis `j = 1..R` so the `R x R` Gram does not need to be materialized.

## 2. Loss

The product-space MSE is

```text
||T_hat - T||_F^2
  = ||T_hat||_F^2 - 2 <T_hat, T>_F + ||T||_F^2.
```

Since `h_k = <B_k, T>_F`, the cross term collapses:

```text
<T_hat, T>_F = sum_k h_k <B_k, T>_F = ||h||_2^2.
```

This is why `src/bae/composite.py` uses

```text
cross = latent.square().sum(-1)
target = ||x||_2^4
```

and only needs a special contraction for `||T_hat||_F^2`.

The total training objective is

```text
MSE + alpha * density(h - mean_batch(h))^2.
```

The density term is important: the MSE has large rotation/gauge invariances
that the density term and sparse mask do not share.

## 3. Frame/PSD Operator View

Let `B` be the linear map from atom coefficients to matrices:

```text
B u = sum_j u_j A_j.
```

The atom Gram is

```text
G = B^* B,
G_{i j} = <A_i, A_j>_F = (l_i^T l_j)(r_i^T r_j).
```

The latent matrix enters the reconstruction MSE only through

```text
S = C^T C.
```

Indeed:

```text
h = C f
g = C^T h = C^T C f = S f
T_hat = B g = B S f.
```

So for MSE alone the composite model is:

```text
T_hat = B S B^* T,
S >= 0,
rank(S) <= m.
```

This is the cleanest mathematical description of the architecture. The
composition matrix `C` is a factorization of a low-rank PSD operator `S` on the
atom frame.

Consequences:

1. Any left-orthogonal rotation `C -> Q C`, with `Q^T Q = I`, leaves the MSE
   unchanged.
2. The density penalty is not invariant to that rotation, because it acts on
   individual latent coordinates `h_k`.
3. The sparse mask is not invariant to that rotation, because it acts on entries
   of `C`.
4. Mask churn is therefore not a small implementation detail. It changes the
   factorization of `S`, and the optimizer has to rebuild a useful PSD operator
   while also satisfying row-wise density and entry-wise sparsity pressure.

This explains why loss improves sharply after the mask freezes: the model stops
chasing a moving factorization of `S`.

## 4. Dictionary Learning View

A useful external description is:

```text
This is tied linear dictionary learning in a quadratic feature space.
```

The feature map is the degree-2 Veronese map

```text
phi(x) = x x^T.
```

Equivalently, it is the feature space of the homogeneous quadratic kernel

```text
k(x, z) = <x, z>^2.
```

In that feature space, a standard tied linear autoencoder would learn
dictionary elements `B_k` and use

```text
h_k = <B_k, phi(x)>
phi_hat(x) = sum_k h_k B_k.
```

That is exactly the Composite reconstruction, except the dictionary matrix is
not stored densely in quadratic space. Instead, the dictionary tensor

```text
B in R^{m x d x d}
```

is represented by a CP-style factorization:

```text
B_k = sum_j C_{k j} l_j r_j^T.
```

So the architecture combines three dictionary-learning ideas:

1. **Quadratic lifting.** The samples are `phi(x) = x x^T`, not `x`.
2. **Tied analysis/synthesis dictionary.** The code is the analysis coefficient
   `<B_k, phi(x)>`, not the solution of a separate sparse-coding problem.
3. **Double sparsity / structured dictionary.** Each learned dictionary element
   `B_k` is itself a sparse combination of shared CP atoms `A_j = l_j r_j^T`.

The final sparse regime makes this especially concrete. At support `0.001`,
`C` keeps about

```text
0.001 * (m * R) ~= 134k
```

entries total, or roughly 16 entries per latent row on average. Thus each final
quadratic dictionary element is a sparse mixture of about 16 rank-one matrix
atoms, so it has low effective matrix rank while sharing factors with every
other latent.

This perspective suggests several expert connections:

1. **Frame theory.** If the learned quadratic dictionary were Parseval/tight on
   the data subspace, then tied reconstruction `D D^* phi(x)` would behave like
   an orthogonal projection. The `S = C^T C` derivation is the base-atom version
   of learning that frame operator.
2. **MOD/K-SVD-style dictionary learning.** Classical alternating dictionary
   learning would alternate code inference and dictionary updates. Here the code
   is tied to the dictionary, so we are closer to a frame autoencoder than to
   Lasso sparse coding. A possible research direction is to solve a few relaxed
   quadratic-space dictionary steps offline, then distill the result back into
   tied `L, R_w, C`.
3. **Kernel PCA / Nystrom methods.** Since `phi` corresponds to the quadratic
   kernel, the best unconstrained low-rank quadratic subspace can be studied by
   kernel PCA or randomized eigensolvers. The practical challenge is converting
   those dense quadratic directions into sparse CP-factorized dictionary atoms.
4. **Double-sparsity dictionary learning.** The sparse `C` over learned base
   atoms `A_j` is analogous to dictionaries of the form `D = Phi C^T`, where
   `Phi` is a base dictionary and `C` is sparse. The difference is that our base
   dictionary `Phi` is also learned and factorized as rank-one bilinear atoms.

This is a cleaner way to ask an expert for help: "We are doing tied,
double-sparse dictionary learning after a quadratic feature lift, with the dense
quadratic dictionary represented as a CP tensor network."

## 5. Current Initialization

The current production initialization has two parts.

First, the bilinear factors use a unit-norm tight-frame-style initialization:

```text
||l_j||_2 = 1,
||r_j||_2 = 1,
L^T L ~= (R/d) I,
R_w^T R_w ~= (R/d) I.
```

This gives each atom `A_j` unit Frobenius norm at initialization and keeps the
atom frame from starting with extreme row leverage.

Second, `balance_cp_gauge_` applies a one-shot per-atom gauge balance. The model
is invariant under

```text
l_j -> p_j l_j
r_j -> q_j r_j
C_{:j} -> C_{:j} / (p_j q_j).
```

For each atom, the current gauge initializer minimizes the storage norm

```text
||l_j||^2 + ||r_j||^2 + ||C_{:j}||^2
```

over this scale orbit, which equalizes the three norms to their geometric mean.

This is the best closed-form initializer only within the narrow class "preserve
the represented function exactly and choose a better coordinate gauge." It
cannot improve the initial MSE, because it leaves `B_k`, `h`, `S`, and the
reconstruction unchanged.

So the recent run looking better is almost certainly schedule-driven, not
gauge-init-driven.

## 6. Better Closed-Form Initializers

The stronger question is: for fixed atoms `A_j`, can we initialize `C` so that
`S = C^T C` is near-optimal before SGD/Aurora starts?

Yes, at least for the MSE-only problem.

Let

```text
F = E[f f^T] = E[B^* T T^* B]
```

over the activation distribution. For fixed `L, R_w`, the expected MSE is

```text
J(S) = tr(G S F S) - 2 tr(S F) + const,
S >= 0,
rank(S) <= m.
```

If there were no rank bottleneck and `G` were invertible, the optimum would be

```text
S_* = G^{-1}.
```

This is the canonical dual-frame solution: it reconstructs the orthogonal
projection of `T` onto the span of the atom frame.

With the rank constraint `rank(S) <= m`, define

```text
H = G^{-1/2} F G^{-1/2}.
```

If

```text
H = V diag(lambda) V^T
```

then the MSE-optimal rank-`m` PSD initializer is

```text
S_m = G^{-1/2} V_m V_m^T G^{-1/2},
C_m = V_m^T G^{-1/2}.
```

where `V_m` are the top `m` eigenvectors of `H`.

This is the reviewer-facing "best closed-form" target for the composition
factor, conditional on fixed bilinear atoms and ignoring density/sparsity.

Why we are not already doing this:

```text
G is R x R = 16384 x 16384
```

so materializing it in fp32 is about 1 GB, and a dense eigendecomposition is far
too expensive for normal training. But this gives us a precise north star and
several cheaper approximations.

## 7. Cheap Approximations Worth Trying

### 7.1 Diagonal Dual Init

Approximate `G` and `F` by their diagonals:

```text
G_jj = ||l_j||^2 ||r_j||^2
F_jj = E[f_j^2].
```

With the current UNTF init, `G_jj ~= 1`, so the useful new signal is `F_jj`:
which atoms actually fire with large second moment on real activations.

Possible sparse-compatible init:

```text
pick high F_jj/G_jj atoms;
set selected C entries to 1 / sqrt(G_jj);
optionally allocate multiple atoms per latent row.
```

This is much cheaper than a full eigendecomposition and directly aligns with
the final sparse `C` regime. It is not as expressive as dense `C_m`, but it may
give the mask a much better starting support.

### 7.2 Block Dual Init

Partition atoms into blocks, for example by rank-axis chunks or random blocks.
For each block, compute

```text
G_block, F_block
```

and apply the rank-limited dual-frame formula inside the block. This is a
middle ground between diagonal saliency and the impossible full `R x R`
eigendecomposition.

This resembles tensor-network local environment updates: solve the local normal
equation where it is cheap, do not build the global contraction.

### 7.3 Randomized Matvec Eig Init

Avoid materializing `F`. A matrix-vector product with `F` is

```text
F v = E[f (f^T v)].
```

This can be estimated by streaming activation batches:

```text
u = f @ v
Fv = f.T @ u / batch
```

Then use Lanczos/randomized eigensolvers on an approximate

```text
H v = G^{-1/2} F G^{-1/2} v.
```

The hard part is applying `G^{-1/2}` cheaply. Diagonal, block, or Chebyshev
approximations are possible. This would be more principled than batch LSUV
because it solves the actual frame problem rather than merely rescaling
activations.

### 7.4 Fourth-Moment Operator Init for the Forms

If we do not fix `L, R_w`, the ideal MSE-only quadratic features are the leading
eigenfunctions of the fourth-moment operator

```text
M(A) = E[ <A, x x^T> x x^T ].
```

This is the closed-form target for quadratic-form reconstruction before the CP
factorization constraint is imposed. It can be applied by matvecs without
forming the huge symmetric-space matrix:

```text
A -> E[(x^T A x) x x^T].
```

The remaining problem is factorizing the resulting top quadratic forms into
CP atoms `l_j r_j^T` and sparse rows of `C`. This is closer to classical tensor
network / CP-ALS initialization, and likely more expensive than we want for
routine runs, but it is the right theoretical comparison.

## 8. Sparsification Structure

The sparsifier only masks entries of `C`. Current score:

```text
importance(C_{k j}) = |C_{k j}| ||l_j|| ||r_j||.
```

This is gauge-invariant under per-atom rescaling and is therefore much better
than raw `|C|`.

For the symmetric-quotient autoencoder, the matching score is:

```text
importance_sym(C_{k j}) = |C_{k j}| ||sym(l_j r_j^T)||_F
```

with

```text
||sym(l_j r_j^T)||_F^2
  = 1/2 (||l_j||^2 ||r_j||^2 + (l_j^T r_j)^2).
```

This is the exact one-coefficient perturbation norm in the actual quadratic
feature space.

The projectors also zero masked parameter mass and matching optimizer state
before scoring and after optimizer steps. This matters because Aurora can
produce dense updates even when masked entries are inactive in the forward
pass.

Still, the mask acts on a factor `C`, while MSE depends on `S = C^T C`.
Dropping one entry of `C` changes many effective couplings in `S` through the
row outer product `C_k^T C_k`. This is a likely reason support annealing is
the dominant stability issue.

Diagnostics worth logging:

```text
mask_flip_frac       = fraction of C entries whose mask changed this step
row_flip_mean        = average per-latent mask churn
row_active_min/max   = min/max active entries per latent row
support_by_row_hist  = distribution of active entries per latent
delta_S_diag_proxy   = ||diag(C^T C)_t - diag(C^T C)_{t-1}||
```

These are cheap and would directly test whether the step-40-to-60 gradient
spike is mask churn, not optimizer pathology.

## 9. Symmetric vs Storage Metric

There is one structural ambiguity reviewers may notice.

Training currently uses the storage atoms

```text
A_j = l_j r_j^T
G_ij = (l_i^T l_j)(r_i^T r_j).
```

But the activation score

```text
x^T A_j x
```

only sees the symmetric part

```text
A_j^+ = (l_j r_j^T + r_j l_j^T) / 2.
```

Several analysis utilities materialize or compare the symmetric forms
`A_j^+`, while the training `recon_sq` penalizes the full storage matrix
including antisymmetric components. This is not necessarily wrong: the target
`x x^T` is symmetric, so antisymmetric decoder mass is wasted and should be
discouraged. But it means there are two related geometries:

```text
storage Gram:
G_ij = (l_i^T l_j)(r_i^T r_j)

symmetric Gram:
G^+_ij = 1/2 [(l_i^T l_j)(r_i^T r_j)
              + (l_i^T r_j)(r_i^T l_j)]
```

This has now been implemented as a separate autoencoder:

```text
autoencoder.kind=symcomposite
```

The new kind keeps the same encoder and parameters as `composite`, but:

1. `recon_sq` uses `G^+`, the symmetric quotient Gram.
2. top-k sparsification uses `|C_kj| ||sym(l_j r_j^T)||_F`.
3. W&B logs `train/antisym_mse = storage_recon_sq - sym_recon_sq`, the positive
   storage penalty removed by the quotient objective.
4. Training can apply the exact global line search `C -> sqrt(s*) C` for
   autoencoders that expose it.

If `train/antisym_mse` is nontrivial, the old storage objective was spending
gradient budget on a component that cannot encode or reconstruct `xx^T`.

The first proper eval run on the comparison database made this more concrete:
the saved `symcomposite` checkpoint looked worse than its W&B training curve
until we applied the exact `C` scale solve once at eval time. On 32,768 held-out
tokens:

```text
saved symcomposite NMSE        0.4655
after exact C-scale solve      0.3761
density                       unchanged
```

The loss can in principle learn this scalar amplitude by gradient descent, so
the exact solve is not part of the core optimizer. It is best understood as a
one-dimensional calibration after the sparse support is frozen. The default is
therefore now:

```text
cp_scale_solve: final
```

Per-step scale solving remains available as an ablation (`step` or `both`), but
it is likely to add minibatch amplitude jitter to the already-delicate `C`
dynamics.

## 10. Trace / Affine Quotient

For normalized tokens, the targets are not arbitrary symmetric matrices:

```text
T = xx^T,  ||x|| = 1,  tr(T) = 1.
```

The rank-1 PSD cone is not a linear space, so it does not give another ordinary
linear quotient. But the affine hull of normalized rank-1 projectors does:
subtract a fixed trace-one baseline, simplest `I/d`, and train residuals in
the traceless symmetric subspace.

The new exact projection is

```text
P0(A) = sym(A) - tr(A) I / d.
```

For an atom `A_j = l_j r_j^T` with `tau_j = l_j^T r_j`, the activation feature is

```text
f_j^0(x) = (l_j^T x)(r_j^T x) - tau_j ||x||^2 / d.
```

The Gram changes from the symmetric Gram

```text
G^+_ij = 1/2 [(l_i^T l_j)(r_i^T r_j)
              + (l_i^T r_j)(r_i^T l_j)]
```

to the traceless symmetric Gram

```text
G^0_ij = G^+_ij - tau_i tau_j / d.
```

The top-k score is now the exact one-coefficient perturbation norm in the
traceless quotient:

```text
|C_kj| ||P0 sym(l_j r_j^T)||_F

||P0 sym(l_j r_j^T)||_F^2
  = 1/2 ||l_j||^2 ||r_j||^2 + (1/2 - 1/d) (l_j^T r_j)^2.
```

This is implemented as:

```text
autoencoder.kind=symtr0composite
```

It logs both removed terms:

```text
train/trace_mse   = sym_recon_sq - tr0_recon_sq
train/antisym_mse = storage_recon_sq - sym_recon_sq
```

Empirical covariance centering `mu = E[xx^T]` is mathematically attractive, but
a full dense `l^T mu r` term would be expensive while `L` and `R` are changing.
The cheap exact version is therefore `I/d`; a later `mu` variant should probably
start with diagonal or low-rank covariance structure rather than a dense matrix.

## 11. Batch-Centered Product Residuals

The stronger mean-removal ablation is now implemented as:

```text
autoencoder.kind=symcentercomposite
```

This keeps the successful symmetric quotient but trains on batch-centered
product-space residuals:

```text
Y_n = x_n x_n^T - mean_b(x_b x_b^T).
```

The CP hidden features are centered by the matching batch product mean:

```text
f_j(x_n) = (l_j^T x_n)(r_j^T x_n)
f_j^c(x_n) = f_j(x_n) - mean_b f_j(x_b)
h = C f^c.
```

Therefore `h_k = <B_k, Y_n>` and the tied cross term is still exact:

```text
<sum_k h_k B_k, Y_n> = ||h||^2.
```

The target term is computed without materializing product matrices:

```text
mu = X^T X / N
||x_n x_n^T - mu||_F^2
  = ||x_n||^4 - 2 x_n^T mu x_n + ||mu||_F^2.
```

This is deliberately a research/training model: its encoder is batch-dependent.
That is acceptable for optimizer/search experiments, but it should not be
silently substituted into single-token dashboard workflows without deciding how
to store or approximate the product-space mean.

## 12. Evaluation Database

Evaluation is now a first-class artifact rather than console output:

```text
uv run python -m bae.cli.evaluate <checkpoint-or-root> --scope activation
```

Each checkpoint keeps a local `metrics.json`, and every eval upserts into a
comparison table:

```text
artifacts/evals/comparison.parquet
artifacts/evals/comparison.csv
```

The cache key includes the checkpoint fingerprint, metric schema version,
activation source, token count, and token-normalization setting. This matters
because activation NMSE must be computed on the same unit-normalized product
targets used by training.

The evaluator can recursively scan checkpoint roots, filter by glob, reuse
activation batches across checkpoints with the same source, and report
quotient-specific diagnostics such as `acts/antisym_nmse/mean` and
`acts/trace_nmse/mean`.

## 13. What We Already Have Right

The current production baseline already includes several mathematically sensible
choices:

1. Official Aurora on all parameter matrices.
2. UNTF-style initialization of `L` and `R_w`.
3. One-shot minimum-storage gauge initialization.
4. Gauge-invariant sparsifier scoring.
5. Projection of masked `C` entries and optimizer state.
6. Smooth-log support schedule, which avoids the violent late cliff of the old
   schedule.
7. W&B logging of CP norms, `C` gradient norm, support, update norm, and global
   grad norm.

The weakest part is not the gauge balancing. The weakest part is that `C` is
initialized as an ordinary Euclidean matrix even though its MSE role is to
factor a data-weighted dual-frame operator `S = C^T C`.

## 14. Recommended Optimization Directions

Most promising near-term directions, ordered by expected signal per complexity:

1. Add mask-churn diagnostics. This directly tests whether instability is
   support movement rather than Aurora.
2. Try diagonal data-moment init for `C`, using `F_jj = E[f_j^2]` from a short
   streaming pass. This is cheap and sparse-compatible.
3. Try block-dual init for `C`, solving small generalized frame problems within
   atom blocks.
4. Add an antisymmetric-energy diagnostic:

   ```text
   ||A - A^T||_F^2 / ||A||_F^2
   ```

   in closed form from `L, R_w, C`, to see whether storage geometry is fighting
   symmetric reconstruction.
5. If the above pays off, attempt randomized eig initialization of the
   data-weighted frame operator `H = G^{-1/2} F G^{-1/2}`.

The high-level goal should be: keep Aurora as the robust optimizer, but give it
a much better initial `S` and a less violently moving sparse factorization of
that `S`.
