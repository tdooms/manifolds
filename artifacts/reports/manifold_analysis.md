# Manifold visualisation: methodological notes

## TL;DR — the mistake, in one sentence

**I selected tokens using one bilinear form and rendered them in another's eigenbasis.**

`|h_k(x)|` is algebraically `|xᵀ_aug B_k_aug x_aug|` — the bias-augmented form's value. So sorting tokens by `|h_k|` selects tokens with large projections onto **augmented** `B_k`'s eigvecs. But I then rendered those tokens in the eigenbasis of a *different* form: the pure `d_model × d_model` weight-only `B_k` (no bias column), further filtered by `P B P` where P removes the top-4 data PCs. Three different forms' eigvecs in three different subspaces. The selection picked tokens lying on form-A's level set; the projection laid them out by form-C's eigvecs. The level set's shape only survives if both use the same form. Mine didn't, so circles/triangles got scattered into bipartite ovals.

The paper's `src/analysis/manifold.py:Manifold` class never makes this mistake: it eighs the form once, projects with those eigvecs, and selects tokens by the same form's value. Every "weird" choice in `workspace/manifoldb.py` (g-partners for the form, bias-augmented weights, sort by `xᵀBx`) was load-bearing for keeping selection and rendering self-consistent. I bypassed all three trying to "improve" things, broke the consistency, and chased the symptoms (universal subspace, kurtosis scores) instead of the cause for ~3 days.

## §0 — Why the composite-centric pipeline failed

| Decision (mine) | Why I made it | Why it broke manifolds |
|---|---|---|
| **Primitive: composites** (D-row's active features) | Composites are the model's natural "channels" — one composite ≈ one bottleneck dimension | Composites are picked by **greedy reconstruction**, so D[k] mixes *similar* features for efficiency. The composite's form is then near-rank-2 in a single dominant direction → all clouds collapse to the same bipartite hyperboloid. |
| **Token selection: top-N by abs(h_k)** | Tokens where the composite "fires most" should be the most informative | `h_k` is a single scalar. Sorting by it picks tokens that score high on that scalar, but that has **no relation to the form's geometric level set**. We were rendering tokens that fire — not tokens that lie on the manifold. |
| **K=4 data-PC projection** | LLM activations have a "rogue subspace" that dominates every composite's top eigvec; removing it untangles them | The K=4 directions also carry **real semantic structure** (mean activation, principal data axes). Projecting them out of the *form* erases distinctions that matter. The composite-level alignment problem (top-1 eigvec |cos|=0.48) is itself a symptom of choosing the wrong primitive — not a true universal-noise issue. |

Each of these was a "fix" for a problem caused by the previous "fix". The composite primitive caused alignment issues → I added K=4 projection → projection killed semantic structure → rendered clouds had no shape → I added kurtosis filtering → kurtosis selected single-spike outliers → I added cloud anisotropy → anisotropy caught flat blobs too. None of it could recover what the paper's design preserved natively.

## §0.1 — What I can defend from first principles vs what's a guess

### Defensible from math alone

A real symmetric form `B` has eigendecomposition `B = V Λ Vᵀ` and `xᵀBx = Σ_i λ_i (vᵢ·x)²`. Selecting tokens by `|xᵀBx|` selects tokens with large weighted projections onto `B`'s eigvecs (the larger `|λ_i|`, the more weight). The top-3 eigvecs span `B`'s "active subspace" — directions where the form has most magnitude. So **top-N tokens by `|xᵀBx|`, rendered in the top-3 eigvec basis, show *where in B's active subspace high-form-value tokens live*** — by construction. That is the level-set picture. This is first-principles, not a story.

For composite activations, the algebraic identity `h_k(x) = xᵀ_aug B_k_aug x_aug` holds (where `B_k_aug` is built from bias-augmented weights). So sorting by `|h_k|` *is* sorting by `|xᵀ_aug B_k_aug x_aug|` — the same family of signal — *provided* you also use the bias-augmented form for the eigvec projection. **My pipeline broke this consistency**: it sorted by full `|h_k|` (using bias) but projected onto eigvecs of the pure `(d_model × d_model)` weight-only form. That's an apples-to-oranges step that I can't defend.

Likewise, applying `P B P` (universal-subspace projection) before eigh and then sorting tokens by the *unprojected* `|h_k|` is inconsistent. If you project the form, you must project the selection signal too — otherwise the selection picks tokens for one geometry and you display them in another.

### Not yet defensible — needs ablation to falsify or confirm

These are claims I made narratively above and have NOT empirically tested. They're hypotheses, not findings:

1. **g-partner selection > composite-active-feature selection for manifold quality.** I have one anecdotal data point (paper method on this model surfaces multi-cluster shapes; composite method only ever surfaced bipartite ovals). Could be partner selection. Could be the form-augmentation. Could be both. The clean ablation: build forms from a composite's *active features* but otherwise run the paper pipeline (bias-augmented, sort by `xᵀBx`, no PC projection). If multi-cluster shapes appear, partner selection isn't load-bearing.
2. **Bias augmentation matters for token-selection, not for the eigvec geometry.** Defensible *only* in the consistency sense above. Whether the augmented form's eigvecs differ qualitatively from the pure form's eigvecs is unknown — easy to check by comparing top-3 eigvec cosines for a few features.
3. **No universal-subspace projection needed.** I haven't shown that projecting still produces the same multi-cluster patterns under the paper pipeline — only that the paper pipeline without it works. Need to add `P B P` to paper-method on the same features and re-render.

These ablations are cheap (~30s each since they reuse the same dataset). Documenting them next as Step 1.5 before doing any further training.

---

Findings from analysing `mixed-v2-l18-x12-b4-h10` (Qwen3-0.6B-Base, layer 18 MLP-input, expansion 12, bottleneck 4, top-k mixing 0.001 ≈ 12 features per composite, hoyer 0.1).

These notes record decisions taken when projecting per-composite bilinear forms into 3-D for inspection. Each is empirically justified on this model; numbers may shift on others, but the structural reasons should carry.

## 1. Eigendecompose the pure bilinear form, not the bias-augmented one

The composite-level bilinear form is

```
B_k = Σ_j D[k, j] · (l_j r_jᵀ + r_j l_jᵀ) / 2
```

The training-time form uses bias-augmented vectors `l̃_j = [l_jb, l_j]`, `r̃_j = [r_jb, r_j]`, so it lives in `(d_model+1) × (d_model+1)`. For visualisation, **build `B_k` from `left.weight` / `right.weight` alone (no bias columns) and eigh in `d_model × d_model`**.

### Reason

The bias-augmented input is `x_aug = [1, x]`. Coordinate 0 is constant 1 across all tokens — zero variance, but the form still has mass there. Eigh of the augmented form gives top eigvecs with substantial mass on coordinate 0; projecting `x_aug @ E_top3` then gives every coordinate a constant offset (`E[0, :]`) that dominates the cloud and makes every composite's 3-D plot look almost identical (centroids and orientations all aligned).

The bias contributes constant + linear terms to `h_k(x)`; those belong in the **colour** of each point (compute `h_k` via the full AE forward, which already includes biases) but never in the **geometry**.

## 2. Project out the leading K data PCs before per-composite eigh

Even with the bias removed, the top-1 eigvec of every composite form aligns to a shared direction. Quantitatively, on the top-16 composites of this model:

| projection | top-1 pairwise `|cos|` (median) | × random reference (~0.025) |
|---|---|---|
| none | 0.484 | 19× |
| K=1 (data mean) | 0.214 | 9× |
| K=2 | 0.231 | 9× |
| K=4 | **0.150** | **6×** ← knee |
| K=8 | 0.122 | 5× |
| K=16 | 0.122 | 5× (plateau) |

### Where the alignment comes from

It is **not** from the features or biases. Diagnostics on the trained model:

- Mean of left/right weight matrices has `||μ_l|| = ||μ_r|| ≈ 0.009`, vs typical `||l_j|| = 0.607` — ratio 0.015, equivalent to the random-mean reference `1/√d_features ≈ 0.009`. **Features have no shared direction.**
- Biases are tiny: mean ≈ 0, std 0.018, magnitude `|b| / ||weight|| ≈ 2%`. **Biases play no structural role.**
- `cos(top eigvec of B_univ, μ_l + μ_r)` ≈ 0.011. **Universal eigvec is not the feature mean.**

It comes from the **data**:

- `||mean_x_n|| / typical ||x_n|| = 20.5 / 32.0 ≈ 0.64` — Qwen3 layer-18 MLP-input activations are wildly off-centre.
- `cos(top eigvec of B_univ, mean_x_n / ||mean_x_n||)` = 0.701.
- The activation second-moment matrix `M = E[x_n x_nᵀ]` has eigvalues `[440, 40, 38, 27, 17, 17, 14, 12, …]` — one dominant PC, then a small 4–8-dim "rogue subspace", then a long tail. This is the well-known "always-on direction" phenomenon in LLM activations. Every per-feature rank-2 form acquires a top eigvec along this subspace because it is where the data overwhelmingly lives.

### Decision: K = 4

Operationally, build `P = I − UUᵀ` from the top-K eigvecs `U` of `M`, replace `B_k ↦ P B_k P` before each eigh, and project deviations `(x_n − μ) @ E_top3` for the cloud coordinates. K=4 is at the knee of the sweep above and matches the data spectrum (PC1 dominates, PC2–4 form a smaller tier, PC5+ blend into the tail). **The residual ~6× random alignment is genuine composite-specific structure — projecting further would erase signal, not noise.**

## 3. Selection score for which composites to render

Three independent properties must hold for a 3-D rendered cloud to be worth a human's attention:

- **Form-renderable**: top-3 eigvalue capture of the projected form `(I−UUᵀ) B_k (I−UUᵀ)` should be high (>~0.6). Determines whether 3-D can in principle represent the form's structure.
- **Data-active**: the composite must fire frequently enough that the rendered cloud isn't mostly origin-noise. Use `mean(|h_k|) > median`.
- **Selective**: the firing should be heavy-tailed (a generic Gaussian-like activation is uninteresting). Use kurtosis `kurt(h_k) > 1`.

Score: `capture_k · log(1 + kurt_k) · mean(|h_k|)`. Top-N by this score after the eligibility mask. The score still over-weights magnitude — composites dominated by a handful of huge-activation tokens (kurt fooled by outliers, single-spike domination) can climb the ranking despite being uninteresting blobs. A more robust selector would use entropy or median-of-`|h|`.

## 4. Conventions in the rendering pipeline

- Stream activations from the `_activations/<base>-l<layer>-<target>` cache built by `CachedSampler`. 256k tokens for stats, 16k for rendering is plenty.
- Token labels via `provenance.feather` (columns `step, batch_idx, position, token_id, attention_mask`); align by filtering on `step < 128*shard_idx + 128` and `attention_mask == 1` per shard, then index by the same permutation used for the render sample. Decode with the model's tokenizer.
- Output: `artifacts/manifolds/NN_composite_KKKK.html` (interactive plotly, hover shows token text + signed `h_k`). PNG snapshots from 4 angles for headless inspection live under `artifacts/manifolds/snapshots/`.
