# Latent redundancy in a bilinear autoencoder

**Finding in one line:** the near-duplicate latents are caused by the **top-k
sparsification** of the code matrix, not by the loss — switching the sparsifier off (with
the loss held fixed) cuts near-duplicate pairs ~32×, while reshaping the sparsity penalty
does nothing useful (and the one reshape we tried made it worse).

## The model

We train a bilinear (quadratic) autoencoder on language-model activations `x ∈ ℝ^d`
(here `d = 1024`, taken from the MLP input of one layer of an 0.8B model). The encoder is a
gated/bilinear hidden layer followed by a sparse linear map:

```
f = (Lx) ⊙ (Rx)          L, R ∈ ℝ^{H×d}     (H = 16384, elementwise product)
h = C f                  C ∈ ℝ^{m×d_h... }  (m = 8192 latents)
```

Each latent is a **quadratic form** in `x`: `h_k = xᵀ B_k x`, where the represented
symmetric operator is a `C`-weighted sum of rank-1 dyads,

```
B_k = Σ_j C[k,j] · sym(l_j r_jᵀ),     sym(M) = ½(M + Mᵀ).
```

`C` is held sparse by **magnitude top-k pruning**: only a small fraction of entries survive
(here 0.1%, ≈16 atoms kept per latent out of 16384), annealed over the first half of
training. So each `B_k` is a symmetric combination of ~16 dyads (rank ≤ ~32), and since
8192 latents each draw ~16 atoms from 16384, every atom is shared by ~8 latents on average.
Atom *sharing* is structurally forced; the question is whether the `B_k` stay distinct.

The reconstruction target is the rank-1 outer product `xxᵀ` (the model reconstructs each
token's own second moment): `recon = Σ_k h_k B_k`.

## The loss

Per token, with `x` L2-normalised so `‖xxᵀ‖²_F = 1`:

```
mse = ‖recon − xxᵀ‖²_F  =  recon_sq − 2·cross + 1
    = hᵀ G h  −  2‖h‖²  +  1
```

where `G = C M Cᵀ` is the **latent Gram** of the represented operators
(`G_{ij} = ⟨B_i, B_j⟩_F`), with `M = ½[(LLᵀ)⊙(RRᵀ) + (LRᵀ)⊙(RLᵀ)]`.

Two facts, both consequences of the encoder being *tied* to the decoder
(`h_k = ⟨B_k, xxᵀ⟩`):

- **`cross = ‖h‖²` exactly**, since `cross = ⟨recon, xxᵀ⟩ = Σ_k h_k ⟨B_k, xxᵀ⟩ = Σ_k h_k²`.
  So `mse = hᵀ(G − I)h + (1 − ‖h‖²)` — the natural geometry on the code is `G`, the
  reconstruction metric itself.
- **The reconstruction is blind to redundancy.** Split an atom into `k` copies each scaled
  `B/√k`, with codes `h/√k`: `Σ_k h_k B_k` is *unchanged*. So `mse` cannot distinguish a
  redundant dictionary from its merged equivalent — redundancy is a flat direction of the
  reconstruction. Only the sparsity penalty and the sparsifier decide *which* decomposition
  is found.

The sparsity penalty is a squared **Hoyer** measure on the batch-centred latents:

```
reg = α · mean_k  Hoyer(h_k − mean_batch h_k)²,     α = 0.3
Hoyer(v) = (‖v‖₁/‖v‖₂ − 1)/(√n − 1) ∈ [0,1]   (0 = one-hot, 1 = uniform)
```

This is **lifetime** sparsity (per-latent, across the batch). Total loss is
`mean_token(mse) + reg`.

## Measuring redundancy

For the represented operators we form the cosine matrix `cos(B_i, B_j)` (the latent Gram
`G` normalised by its diagonal) and report:

- **`pairs ≥ t`**: number of latent pairs with `|cos(B_i,B_j)| ≥ t` — near-duplicates.
- **`max-cos`**: per-latent maximum `|cos|` to any other latent, then averaged — a
  uniqueness score (0 = all distinct).

A clean dictionary has `max-cos` near 0 and few `pairs`. Total possible pairs is
`m(m−1)/2 ≈ 33.5M`.

## Results

`mse ≈ 0.36` in every run below — none of these changes move reconstruction. All "top-k on"
runs are 1024 steps; the dense run is 512 steps with no sparsifier.

| setup | top-k | sparsity penalty | max-cos | **pairs ≥0.9** | ≥0.95 | ≥0.99 | usage anisotropy |
|---|---|---|---|---|---|---|---|
| bilinear AE | on | lifetime Hoyer | 0.302 | **11,679** | 7,888 | 2,576 | 7.5 |
| bilinear AE | on | matrix Hoyer | 0.329 | **25,825** | 14,874 | 3,244 | 8.6 |
| bilinear AE | **off** (dense) | matrix Hoyer | 0.202 | **801** | 104 | 0 | 3.1 |

(*usage anisotropy* = `max_k(‖l_k‖·‖r_k‖) / mean_k(·)`: how dominated the dictionary is by a
few strong atoms.)

Three reads:

1. **The redundancy is a concentrated tail, not uniform.** The *median* per-latent
   nearest-neighbour cosine is ~0.06 in every run — most latents are far apart. The 11k+
   pairs are a sub-population that collapses onto near-parallel operators while the bulk
   stays distinct.
2. **It is a sparsification effect.** Holding the *same* penalty (matrix Hoyer) and flipping
   only the sparsifier off drops `≥0.9` pairs from 25,825 → 801 (~32×) and exact (`≥0.99`)
   duplicates from 3,244 → 0. (Step counts differ, 512 vs 1024, but that cannot explain
   32×.) Top-k forces each latent onto a small atom-subset; a few strong atoms win the
   top-k for many latents; their combinations end up aligned.
3. **The penalty is the wrong lever.** Replacing lifetime Hoyer with a "matrix" Hoyer
   (`α · mean(per-token Hoyer) · mean(per-latent Hoyer)`, meant to penalise co-firing) made
   redundancy *worse* with the sparsifier on (11,679 → 25,825) — consistent with the
   reconstruction being redundancy-blind: a loss term cannot undo overlap created by the
   *selection*.

## What didn't work, and why

The "matrix Hoyer" idea was: lifetime sparsity is blind to redundancy (true), so add a
per-token (population) factor to penalise duplicates that co-fire. It backfired. The product
form is the likely cause: `mean(per-token)·mean(per-latent)` cross-scales each factor's
gradient by the other's mean (~0.3), diluting the per-latent selectivity pressure that
lifetime provides, with no compensating gain. The clean dense-run number (801) that looked
like a win was the no-sparsifier confound, not the penalty.

Net: **redundancy lives in the sparse selection of the code matrix, not in the
reconstruction or the sparsity penalty** — both of which are blind to it by construction.

## Ideas

Ordered by how directly they hit the mechanism (a few strong atoms over-selected by many
latents). Low confidence after one failed loss-side attempt — these are cheap tests, not
answers.

1. **Coverage-weighted selection.** The top-k currently scores an atom for a latent by
   `|C[k,j]| · ‖atom_j‖` — purely per-entry, so popular strong atoms win the top-k for many
   latents. Discount an atom by how many latents already select it (an IDF-like term), so
   latents are pushed onto distinct atoms. Changes only the selection score; attacks the
   named mechanism directly.
2. **Is the tail forced by the counts? (diagnostic first).** With ~16 atoms/latent and ~8
   latents/atom, atom-sharing is structural; redundancy is when the *combinations* align.
   Sweep the keep-fraction and the latent count `m`, and watch whether `≥0.9` pairs scale
   with the sharing pressure. If they do, part of the tail is a counting floor and the real
   question is "how distinct can we be at this sparsity," not "remove all duplicates."
3. **Diversify the top-k itself.** Global magnitude top-k lets popular atoms be reselected
   freely. A per-atom usage cap, or a coverage/determinantal objective over the selected
   subsets, spreads latents structurally. Heavier; only if (1) underdelivers.
4. **Pin the cost first.** 11.7k / 33.5M ≈ 0.035% of pairs, and the median latent is
   distinct. Before spending more compute, check whether this tail actually hurts the goal
   (does it inflate description length, or blur downstream clustering / feature geometry?).
   If the cost is small, the lever may not be worth pulling hard.

## Setup notes

0.8B language model, one layer's MLP-input activations; `d = 1024`, hidden `H = 16384`,
`m = 8192` latents; sparsity coefficient `α = 0.3`; top-k keep-fraction 0.1% annealed over
the first half of training, with a per-latent floor of 3 atoms. Reconstruction quality is
flat (`mse ≈ 0.36`) across all variants above, so the comparison is purely about dictionary
distinctness, not fit.
