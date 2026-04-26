"""Gauge-invariance + sparsifier-interaction tests for v2/v3 ``canonicalize()``.

The method lives on v2 (post-hoc valid for any AE with ``down``); v3 just adds the
training-loop call. Tests run on v2 instances since the method itself is shared.
"""
import pytest
import torch
from torch import nn

from autoencoders import Autoencoder
from autoencoders.utils import Sparsifier
from einops import einsum


def _ae(kind, d_model=16, expansion=4, bottleneck=2):
    torch.manual_seed(0)
    return Autoencoder.from_config(kind=kind, version=2, d_model=d_model,
                                   expansion=expansion, bottleneck=bottleneck,
                                   hoyer=0.1, layer=0, tiles=1).double()


@pytest.mark.parametrize("kind", ["mixed", "combined"])
def test_composite_invariant(kind):
    """The features f = (Lx)(Rx) are gauge-DEPENDENT (scale by 1/s_j); the composites
    h = D·f absorb the inverse scale and ARE gauge-invariant."""
    ae = _ae(kind)
    x = torch.randn(4, 8, ae.config.d_model, dtype=torch.float64)
    h_before = ae.down(ae(x))
    ae.canonicalize()
    h_after = ae.down(ae(x))
    assert torch.allclose(h_before, h_after, atol=1e-9)


@pytest.mark.parametrize("kind", ["mixed", "combined"])
def test_loss_invariant(kind):
    ae = _ae(kind)
    x = torch.randn(2, 4, ae.config.d_model, dtype=torch.float64)
    mask = torch.ones(2, 4, dtype=torch.float64)
    scale = torch.tensor(1.0, dtype=torch.float64)
    loss_before, _ = ae.loss_fn(x, mask, scale)
    ae.canonicalize()
    loss_after, _ = ae.loss_fn(x, mask, scale)
    assert torch.allclose(loss_before, loss_after, atol=1e-9)


@pytest.mark.parametrize("kind", ["mixed", "combined"])
def test_norms_unit_after(kind):
    ae = _ae(kind)
    ae.canonicalize()
    assert torch.allclose(ae.left.weight.norm(dim=1), torch.ones(ae.config.d_features, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(ae.right.weight.norm(dim=1), torch.ones(ae.config.d_features, dtype=torch.float64), atol=1e-9)


@pytest.mark.parametrize("kind", ["mixed", "combined"])
def test_idempotent(kind):
    ae = _ae(kind)
    ae.canonicalize()
    L1, R1, D1 = ae.left.weight.clone(), ae.right.weight.clone(), ae.down.weight.clone()
    ae.canonicalize()
    assert torch.allclose(L1, ae.left.weight, atol=1e-12)
    assert torch.allclose(R1, ae.right.weight, atol=1e-12)
    assert torch.allclose(D1, ae.down.weight, atol=1e-12)


@pytest.mark.parametrize("kind", ["mixed", "combined"])
def test_form_invariant(kind):
    """B_k = Σ_j D[k,j]·(L_j R_jᵀ + R_j L_jᵀ)/2 must be unchanged."""
    ae = _ae(kind)
    D, L, R = ae.down.weight, ae.left.weight, ae.right.weight
    k = 1
    B_before = 0.5 * (einsum(D[k], L, R, "n, n a, n b -> a b")
                      + einsum(D[k], R, L, "n, n a, n b -> a b"))
    ae.canonicalize()
    D, L, R = ae.down.weight, ae.left.weight, ae.right.weight
    B_after = 0.5 * (einsum(D[k], L, R, "n, n a, n b -> a b")
                     + einsum(D[k], R, L, "n, n a, n b -> a b"))
    assert torch.allclose(B_before, B_after, atol=1e-9)


@pytest.mark.parametrize("kind", ["mixed", "combined"])
def test_sign_pinned(kind):
    """⟨L̂_j, R̂_j⟩ ≥ 0 for every feature after canonicalize."""
    ae = _ae(kind)
    ae.canonicalize()
    cos = (ae.left.weight * ae.right.weight).sum(-1)
    assert (cos >= -1e-9).all()


def test_sparsifier_picks_by_canonical_D():
    """With sparsifier active, after canonicalize the next mask is top-k on |D̃|, not |D|.

    Construct an AE where some D entries are large but their s_j is tiny — those phantom
    features dominate top-k on |D| but should drop out under |D̃| = |D|·s_j.
    """
    torch.manual_seed(0)
    ae = _ae("mixed", d_model=8, expansion=4, bottleneck=2)
    # Inject the phantom pattern: shrink half the L and R rows by 100×.
    with torch.no_grad():
        idx = torch.arange(ae.config.d_features) % 2 == 0
        ae.left.weight[idx]  *= 0.01
        ae.right.weight[idx] *= 0.01

    sp = Sparsifier([ae.down], nnz=0.5, total_steps=4, warmup=0.0, finetune=0.0)
    sp.step()                                                                  # mask reflects |D| (phantoms can win)
    mask_pre = ae.down.parametrizations.weight.original.detach().clone()
    mask_pre_active = sp.items[0][1].clone()

    ae.canonicalize()
    sp.step()                                                                  # mask now reflects |D̃| (= |D|·s_j)
    mask_post_active = sp.items[0][1].clone()

    # Mask shape: (d_composites, d_features). We expect the post-canonicalise mask to
    # prefer the *non-phantom* feature columns (odd-indexed j here).
    pre_phantom_keep  = mask_pre_active[:, idx].float().mean()
    post_phantom_keep = mask_post_active[:, idx].float().mean()
    assert post_phantom_keep < pre_phantom_keep, (
        f"phantom features should be pruned more after canonicalize; "
        f"pre={pre_phantom_keep:.3f} post={post_phantom_keep:.3f}"
    )
