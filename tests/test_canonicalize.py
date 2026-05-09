"""Gauge-invariance tests for ``canonicalize()`` — forward / loss / B_k invariants
and post-conditions on the canonicalised weights.
"""
import pytest
import torch
from einops import einsum


@pytest.mark.parametrize("kind", ["composite", "quadratic"])
def test_composite_invariant(kind, tiny_ae):
    """The hidden ``f = (Lx)(Rx)`` is gauge-DEPENDENT (scale by 1/s_j); the latents
    ``h = D · f`` (returned by ``forward``) absorb the inverse scale and ARE
    gauge-invariant."""
    ae = tiny_ae(kind=kind)
    x = torch.randn(32, ae.config.d_model, dtype=torch.float64)
    h_before = ae(x)
    ae.canonicalize()
    h_after = ae(x)
    assert torch.allclose(h_before, h_after, atol=1e-9)


@pytest.mark.parametrize("kind", ["composite", "quadratic"])
def test_loss_invariant(kind, tiny_ae):
    ae = tiny_ae(kind=kind)
    x = torch.randn(8, ae.config.d_model, dtype=torch.float64)
    scale = torch.tensor(1.0, dtype=torch.float64)
    loss_before, _ = ae.loss_fn(x, scale)
    ae.canonicalize()
    loss_after, _ = ae.loss_fn(x, scale)
    assert torch.allclose(loss_before, loss_after, atol=1e-9)


@pytest.mark.parametrize("kind", ["composite", "quadratic"])
def test_norms_unit_after(kind, tiny_ae):
    ae = tiny_ae(kind=kind)
    ae.canonicalize()
    assert torch.allclose(ae.left.weight.norm(dim=1), torch.ones(ae.config.d_hidden, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(ae.right.weight.norm(dim=1), torch.ones(ae.config.d_hidden, dtype=torch.float64), atol=1e-9)


@pytest.mark.parametrize("kind", ["composite", "quadratic"])
def test_idempotent(kind, tiny_ae):
    ae = tiny_ae(kind=kind)
    ae.canonicalize()
    left1, right1, down1 = ae.left.weight.clone(), ae.right.weight.clone(), ae.down.weight.clone()
    ae.canonicalize()
    assert torch.allclose(left1, ae.left.weight, atol=1e-12)
    assert torch.allclose(right1, ae.right.weight, atol=1e-12)
    assert torch.allclose(down1, ae.down.weight, atol=1e-12)


@pytest.mark.parametrize("kind", ["composite", "quadratic"])
def test_form_invariant(kind, tiny_ae):
    """B_k = Σ_j down[k,j]·(L_j R_jᵀ + R_j L_jᵀ)/2 must be unchanged."""
    ae = tiny_ae(kind=kind)
    down, left, right = ae.down.weight, ae.left.weight, ae.right.weight
    k = 1
    b_before = 0.5 * (einsum(down[k], left, right, "n, n a, n b -> a b")
                      + einsum(down[k], right, left, "n, n a, n b -> a b"))
    ae.canonicalize()
    down, left, right = ae.down.weight, ae.left.weight, ae.right.weight
    b_after = 0.5 * (einsum(down[k], left, right, "n, n a, n b -> a b")
                     + einsum(down[k], right, left, "n, n a, n b -> a b"))
    assert torch.allclose(b_before, b_after, atol=1e-9)


@pytest.mark.parametrize("kind", ["composite", "quadratic"])
def test_sign_pinned(kind, tiny_ae):
    """⟨left̂_j, right̂_j⟩ ≥ 0 for every feature after canonicalize."""
    ae = tiny_ae(kind=kind)
    ae.canonicalize()
    cos = (ae.left.weight * ae.right.weight).sum(-1)
    assert (cos >= -1e-9).all()


