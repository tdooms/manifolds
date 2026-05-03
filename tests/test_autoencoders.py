"""Forward/backward smoke tests for every registered kind."""
import pytest
import torch

from autoencoders import Autoencoder

KINDS = ("vanilla", "mixed", "dense", "topk")


@pytest.fixture(params=KINDS, ids=lambda k: k)
def autoencoder(request, device):
    kind = request.param
    kw = dict(kind=kind, d_model=64, d_latent=128, hoyer=0.1, layer=0)
    if kind in ("mixed", "dense"):
        kw["d_hidden"] = 256
    if kind == "topk":
        kw["k"] = 8
    return Autoencoder.from_config(**kw).to(device)


def test_forward_shape(autoencoder, acts):
    f = autoencoder(acts)
    assert f.shape == (*acts.shape[:-1], autoencoder.config.d_latent)


def test_loss_finite_and_backward(autoencoder, acts, scale):
    loss, metrics = autoencoder.loss_fn(acts, scale)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in metrics.values())
    loss.backward()
    grads = [p.grad for p in autoencoder.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


def test_forward_rejects_non_2d(autoencoder, device):
    """v2 AEs require flat ``(n, d_model)`` input — token-flat cache. Higher-rank inputs
    must fail loudly rather than silently flattening, so callers don't ship reshaping bugs."""
    import pytest
    nested = torch.randn(2, 8, 64, device=device)
    with pytest.raises(AssertionError):
        autoencoder(nested)
