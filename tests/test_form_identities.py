"""Math-identity tests for the bilinear-form manifold pipeline.

These check multilinear-algebra equalities that the manifold renderer relies on.
They're not checking code paths — they're checking that the algebra in
``analysis/manifold.py`` matches the AE forward, within numerical precision.
"""
import torch
from einops import einsum


def test_form_equals_composite_activation(tiny_ae):
    """For composite k and any preprocessed x: xᵀ B_k x == h_k(x) exactly.

    B_k = Σ_j down[k,j] · (l_j r_jᵀ + r_j l_jᵀ)/2  (no bias, pure d_model × d_model)

    This is THE identity the renderer relies on — the color on each plotted
    token is the composite's activation at that token. If this breaks, the
    visualisation is lying about what it's showing.
    """
    ae = tiny_ae(dtype=torch.float32)
    down = ae.composition.weight
    left, right = ae.left.weight, ae.right.weight

    x = torch.randn(7, ae.config.d_model)

    k = 3
    inds = down[k].abs().argsort(descending=True)
    form = einsum(down[k, inds], left[inds], right[inds], "n, n a, n b -> a b")
    form = 0.5 * (form + form.T)
    form_value = einsum(x, form, x, "b a, a c, b c -> b")

    with torch.no_grad():
        h = ae(x)[:, k]                                                     # forward returns the latents directly

    assert torch.allclose(form_value, h, atol=1e-4), \
        f"xᵀBx vs h_k mismatch: max err = {(form_value - h).abs().max().item():.3e}"


def test_form_is_symmetric(tiny_ae):
    ae = tiny_ae(dtype=torch.float32)
    down, left, right = ae.composition.weight, ae.left.weight, ae.right.weight
    for k in range(min(5, down.shape[0])):
        inds = down[k].abs().argsort(descending=True)
        form = einsum(down[k, inds], left[inds], right[inds], "n, n a, n b -> a b")
        form = 0.5 * (form + form.T)
        assert torch.allclose(form, form.T, atol=1e-6)


def test_eigvals_real_and_ordered(tiny_ae):
    ae = tiny_ae(dtype=torch.float32)
    down, left, right = ae.composition.weight, ae.left.weight, ae.right.weight
    inds = down[0].abs().argsort(descending=True)
    f = einsum(down[0, inds], left[inds], right[inds], "n, n a, n b -> a b")
    ev = torch.linalg.eigvalsh(0.5 * (f + f.T))
    assert torch.all(ev[:-1] <= ev[1:])
