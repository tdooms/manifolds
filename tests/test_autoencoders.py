"""Forward/backward smoke tests for every registered (kind, version)."""
import pytest
import torch

from autoencoders import Autoencoder
from autoencoders.base import Autoencoder as Base


# Variants that use the current Config schema (`d_composites` rather than `d_bottleneck`).
KINDS = [
    ("vanilla",  0), ("vanilla",  1), ("vanilla",  2),
    ("mixed",    1), ("mixed",    2),
    ("ordered",  2),
    ("combined", 2),
]
COMMON = dict(d_model=64, expansion=4, bottleneck=2, hoyer=0.1, layer=0)


@pytest.fixture(params=KINDS, ids=lambda k: f"{k[0]}-v{k[1]}")
def autoencoder(request, device):
    kind, version = request.param
    return Autoencoder.from_config(kind, version=version, **COMMON).to(device)


def test_forward_shape(autoencoder, acts):
    f = autoencoder(acts)
    assert f.shape == (*acts.shape[:-1], autoencoder.config.d_features)


def test_loss_finite_and_backward(autoencoder, acts, mask, scale):
    loss, metrics = autoencoder.loss_fn(acts, mask, scale)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in metrics.values())
    loss.backward()
    grads = [p.grad for p in autoencoder.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
