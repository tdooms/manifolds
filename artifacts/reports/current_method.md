# Current manifold-discovery method

## Framing

A **composite** is one row of the mixing matrix `D`. With top-k sparsity at training, each row picks a small set of features (~12 here). A composite is the model's own answer to "which features form a group". This group is **the manifold we visualize**.

The **features** (pairs `l_j, r_j`) give us the *basis* to look at the manifold. Each feature has a concrete direction `(l_j + r_j)/2` in `d_model` space; taking the top-K such directions (by `|D[k, j]|`) and Gram–Schmidt-orthonormalising them gives a basis-aligned projection of the composite into ℝᴷ.

So: **composites are primitives, features are bases, the projection shows the manifold the composite defines.**

## The bilinear form

v2 AE has no biases (ablation showed +0.007 MSE vs with-bias, i.e. noise-level). The form is a pure `d_model × d_model` symmetric matrix:

```text
B_k = Σ_j D[k, j] · (l_j r_jᵀ + r_j l_jᵀ) / 2
```

The algebraic identity `h_k(x) = xᵀ B_k x` holds exactly when `x` is RMS-normed (as the AE sees it internally). Every token gets one scalar, `xᵀ B_k x`, which is both the color **and** the importance-sampling weight. No separate "selection signal", no bias-augmentation gymnastics.

## The pipeline

One script, two modes: [workspace/transient/manifold.py](workspace/transient/manifold.py).

```bash
uv run python workspace/transient/manifold.py composite   # form = D[k] members; basis = QR(top-3 features' (l+r)/2)
uv run python workspace/transient/manifold.py partner     # form = feature + g-partners; basis = top-3 form eigvecs (paper-method reference)
```

What each run does:

1. Load AE weights. Pick `N_RENDER` composites (ranked by `eff_rank(B_k)` + random eligibles).
2. For each pick, build `(form, basis)` from weights alone — no data needed.
3. Stack all forms into `[M, d_model, d_model]` and bases into `[M, d_model, 3]`.
4. Stream one shard (~1 M tokens) of cached activations from `_activations/qwen3-0.6b-l18-mlp/`. RMS-normalise.
5. **Parallel matmul** over all M composites per chunk: `feats = x @ basis` gives `[chunk, M, 3]`, `vals = einsum(x, form, x)` gives `[chunk, M]`.
6. Per composite: importance-sample `N_TOKENS` tokens with probability `∝ |vals|`. Render 3-D scatter coloured by `vals` (signed — negative form values blue, positive red).

Outputs:

- `artifacts/manifolds/composite/{ranked,random}/composite_NNNNN.html`
- `artifacts/manifolds/reference/{ranked,random}/feature_NNNNN.html`

Interactive HTMLs live-served by `python -m http.server 8000` from `artifacts/manifolds/`.

## Math-identity guardrail

[tests/test_form_identities.py](tests/test_form_identities.py) verifies `xᵀ B_k x == h_k(x)` for a small random AE. If a future refactor breaks this, tests fail before any render is trusted.

## Open directions

1. **Higher sparsity + hoyer**: current `topk=0.001` (~12 features/composite). Push to `topk=0.0005` (~6) or `0.00025` (~3) so a 3-feature basis covers the whole composite. Pair with `hoyer=0.3–0.5` to force per-feature sharpness.
2. The basis-aligned projection currently loses features outside the top-3 axes when `nnz > 3`. Once (1) lands, that gap closes structurally.

## Self-check

Before describing a render or changing the method, confirm:

- Composite is the primitive, feature directions are the basis.
- Color = `xᵀBx`, same signal as importance weight.
- Reading from cached activations, not LLM-forward.
- Forms are pure `d_model × d_model` (no bias, no augmentation).
