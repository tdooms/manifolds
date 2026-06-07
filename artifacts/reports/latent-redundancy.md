# Latent redundancy in a bilinear autoencoder

**Finding in one line:** the near-duplicate latents are manufactured by the **sparsity
penalty**. With the penalty off, the dictionary is essentially duplicate-free (22
near-duplicate pairs out of 34M) even with the sparse code matrix; turning the penalty on
takes it to ~12,000. The penalty that exists to make codes sparse is, as a side effect,
destroying their distinctness.

## The model

We train a bilinear (quadratic) autoencoder on language-model activations `x ∈ ℝ^d`
(here `d = 1024`, from the MLP input of one layer of an 0.8B model). The encoder is a
gated/bilinear hidden layer followed by a sparse linear map:

```
f = (Lx) ⊙ (Rx)          L, R ∈ ℝ^{H×d}     (H = 16384, elementwise product)
h = C f                  C ∈ ℝ^{m×H}        (m = 8192 latents)
```

Each latent is a **quadratic form** in `x`: `h_k = xᵀ B_k x`, where the represented
symmetric operator is a `C`-weighted sum of rank-1 dyads,

```
B_k = Σ_j C[k,j] · sym(l_j r_jᵀ),     sym(M) = ½(M + Mᵀ).
```

`C` is held sparse by **magnitude top-k pruning** (here 0.1% of entries kept, ≈16 atoms per
latent out of 16384, annealed over the first half of training). So each `B_k` is a
symmetric combination of ~16 dyads, rank ≤ ~32. The reconstruction target is the rank-1
outer product `xxᵀ`: `recon = Σ_k h_k B_k`.

## The loss

Per token, with `x` L2-normalised so `‖xxᵀ‖²_F = 1`:

```
mse = ‖recon − xxᵀ‖²_F  =  hᵀ G h  −  2‖h‖²  +  1
```

with the **latent Gram** `G_{ij} = ⟨B_i, B_j⟩_F = (C M Cᵀ)_{ij}`,
`M = ½[(LLᵀ)⊙(RRᵀ) + (LRᵀ)⊙(RLᵀ)]`. Two facts, both from the encoder being *tied* to the
decoder (`h_k = ⟨B_k, xxᵀ⟩`):

- **`cross = ‖h‖²` exactly** (`⟨recon, xxᵀ⟩ = Σ_k h_k ⟨B_k, xxᵀ⟩ = Σ_k h_k²`), so
  `mse = hᵀ(G − I)h + (1 − ‖h‖²)` — the natural geometry on the code is `G` itself.
- **The reconstruction is blind to redundancy.** Splitting an atom into `k` copies each
  scaled `B/√k`, with codes `h/√k`, leaves `Σ_k h_k B_k` unchanged. So `mse` cannot
  distinguish a redundant dictionary from its merged equivalent — redundancy is a flat
  direction of the reconstruction. What follows is the key point: **a penalty added on top
  is free to tilt that flat direction, and the sparsity penalty tilts it toward
  redundancy.**

The sparsity penalty is a squared **Hoyer** measure on the batch-centred latents:

```
reg = α · mean_k  Hoyer(h_k − mean_batch h_k)²,     α = 0.3
Hoyer(v) = (‖v‖₁/‖v‖₂ − 1)/(√n − 1) ∈ [0,1]   (0 = one-hot, 1 = uniform)
```

This is **lifetime** sparsity (per-latent, across the batch). Total loss is
`mean_token(mse) + reg`.

## Measuring redundancy

From the latent Gram `G`, normalised by its diagonal, we get the cosine matrix
`cos(B_i, B_j)` and report:

- **`pairs ≥ t`**: number of latent pairs with `|cos(B_i,B_j)| ≥ t` — near-duplicates.
- **`max-cos`**: per-latent maximum `|cos|` to any other latent, averaged — a uniqueness
  score (0 = all distinct).

Total possible pairs is `m(m−1)/2 ≈ 33.5M`.

## Results

`mse ≈ 0.36` throughout — none of these changes move reconstruction, so the comparison is
purely about dictionary distinctness. The first three rows are identical except for the
sparsity penalty (sparse code matrix, 1024 steps); the last drops the sparse map entirely.

| sparse `C` | sparsity penalty | max-cos | **pairs ≥0.9** | ≥0.95 | ≥0.99 | usage anisotropy |
|---|---|---|---|---|---|---|
| on | **none (α=0)** | 0.068 | **22** | 15 | 7 | 7.0 |
| on | lifetime Hoyer | 0.302 | **11,679** | 7,888 | 2,576 | 7.5 |
| on | matrix Hoyer | 0.329 | **25,825** | 14,874 | 3,244 | 8.6 |
| off (dense) | matrix Hoyer | 0.202 | 801 | 104 | 0 | 3.1 |

The reads, in order of how clean the comparison is:

1. **The penalty is the cause (decisive, within-setting).** Rows 1→2 are the *same* model
   with the *same* sparse code matrix; the only change is switching the sparsity penalty on.
   Near-duplicate pairs go from **22 → 11,679**. With no penalty the dictionary is
   essentially duplicate-free; the penalty manufactures the redundancy. (Median per-latent
   nearest-neighbour cosine is ~0.06 even in the penalised runs — the 12k pairs are a heavy
   tail of collapsed latents, not a uniformly bad dictionary.)
2. **The form of the penalty matters, and "more sparsity pressure" is worse.** A "matrix"
   Hoyer (`α · mean(per-token Hoyer) · mean(per-latent Hoyer)`, an attempt to additionally
   penalise co-firing) made redundancy *worse* than the plain lifetime Hoyer
   (11,679 → 25,825). So this is not "any sparsity is bad" — but the obvious fix made it
   worse, see below.
3. **The sparse map amplifies but does not trigger.** With the penalty on, removing the
   sparse code matrix (last row, dense) drops pairs ~30× (25,825 → 801). So the sparse
   selection compounds the penalty's effect. But it is not the trigger: with the penalty
   *off*, the sparse map alone gives 22 pairs. (This row also differs in step count and is
   the weakest comparison.)

## Why the obvious fix failed

The "matrix Hoyer" was meant to add a per-token (population) factor to penalise duplicates
that co-fire — lifetime sparsity being blind to whether two latents are the same. As a
product `mean(per-token)·mean(per-latent)`, it cross-scales each factor's gradient by the
other's mean (~0.3), diluting the per-latent pressure without a compensating gain, and
ended up *more* redundant. So redundancy-aware sparsity is the right instinct, but the
multiplicative form is not the way to get it.

## A tentative mechanism

Since the reconstruction is exactly blind to redundancy, the penalty is what tilts the flat
direction. The Hoyer rewards each latent for firing *concentratedly* (spiky over the batch).
A plausible story: when many latents must share a few high-variance input directions,
collapsing several latents onto the same direction lets each one fire spikily (it activates
only when that direction is present) while the group still covers the reconstruction — so
redundancy buys a lower per-latent Hoyer. With no penalty, nothing pays for this, and the
orthogonal initialisation + the optimiser keep the dictionary spread. This is a hypothesis,
not established; the `α`-sweep below would test it.

## Ideas

The lever is the **penalty**, not the sparse map. Ordered cheapest-first; low confidence
after one failed attempt.

1. **Sweep `α` (do this first).** Map the sparsity-vs-distinctness tradeoff: `α ∈
   {0, 0.05, 0.1, 0.3, 0.5}`, plot near-duplicate pairs and code density together. This
   pins whether redundancy rises monotonically with penalty strength (supporting the
   mechanism above) and finds the knee where you get sparsity before distinctness collapses.
   A handful of cheap runs.
2. **A sparsity penalty that is redundancy-aware without the product trap.** The goal is a
   penalty that buys sparse codes without paying in distinctness. Candidates: an *additive*
   decorrelation term (penalise latent co-firing `Σ_{i≠j} corr(h_i,h_j)²` alongside a
   weaker Hoyer) rather than the multiplicative form that failed; or measuring sparsity in
   the `G`-metric (the reconstruction's own geometry, which already "sees" overlapping
   operators) instead of the plain Euclidean Hoyer.
3. **Understand the mechanism before designing more.** Inspect *which* latents collapse:
   are the redundant clusters concentrated on the top input principal directions (as the
   mechanism predicts)? If so, the fix should target high-variance-direction crowding
   specifically.

## Setup notes

0.8B language model, one layer's MLP-input activations; `d = 1024`, hidden `H = 16384`,
`m = 8192` latents; top-k keep-fraction 0.1% annealed over the first half of training, with
a per-latent floor of 3 atoms. Reconstruction quality is flat (`mse ≈ 0.36`) across all
variants, so every comparison above is about dictionary distinctness, not fit.
