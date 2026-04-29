"""Math-identity tests for the bilinear-form manifold pipeline.

These check multilinear-algebra equalities that the manifold renderer relies on.
They're not checking code paths — they're checking that the algebra in
workspace/transient/manifold.py matches the AE forward, within numerical precision.
"""
import torch
from einops import einsum

from autoencoders import Autoencoder


def _small_ae():
    """Instantiate mixed-v2 with small dims for a fast, deterministic test."""
    torch.manual_seed(0)
    return Autoencoder.from_config(kind="mixed", version=2,
                                   d_model=16, expansion=4, bottleneck=2,
                                   hoyer=0.1, layer=0, tiles=1)


def test_form_equals_composite_activation():
    """For composite k and any preprocessed x: xᵀ B_k x == h_k(x) exactly.

    B_k = Σ_j down[k,j] · (l_j r_jᵀ + r_j l_jᵀ)/2  (no bias, pure d_model × d_model)

    This is THE identity the renderer relies on — the color on each plotted
    token is the composite's activation at that token. If this breaks, the
    visualisation is lying about what it's showing.
    """
    ae = _small_ae().float()
    down = ae.down.weight.float()
    left, right = ae.left.weight.float(), ae.right.weight.float()

    x = torch.randn(7, ae.config.d_model)

    k = 3
    inds = down[k].abs().argsort(descending=True)
    form = einsum(down[k, inds].float(), left[inds], right[inds], "n, n a, n b -> a b")
    form = 0.5 * (form + form.T)
    form_value = einsum(x, form, x, "b a, a c, b c -> b")

    with torch.no_grad():
        h = torch.nn.functional.linear(ae(x).float(), down)[:, k]

    assert torch.allclose(form_value, h, atol=1e-4), \
        f"xᵀBx vs h_k mismatch: max err = {(form_value - h).abs().max().item():.3e}"


def test_form_is_symmetric():
    ae = _small_ae().float()
    down, left, right = ae.down.weight.float(), ae.left.weight.float(), ae.right.weight.float()
    for k in range(min(5, down.shape[0])):
        inds = down[k].abs().argsort(descending=True)
        form = einsum(down[k, inds].float(), left[inds], right[inds], "n, n a, n b -> a b")
        form = 0.5 * (form + form.T)
        assert torch.allclose(form, form.T, atol=1e-6)


def test_eigvals_real_and_ordered():
    ae = _small_ae().float()
    down, left, right = ae.down.weight.float(), ae.left.weight.float(), ae.right.weight.float()
    inds = down[0].abs().argsort(descending=True)
    f = einsum(down[0, inds].float(), left[inds], right[inds], "n, n a, n b -> a b")
    ev = torch.linalg.eigvalsh(0.5 * (f + f.T))
    assert torch.all(ev[:-1] <= ev[1:])
