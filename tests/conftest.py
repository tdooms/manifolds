import pytest
import torch

from bae import Autoencoder


def pytest_configure(config):
    config.addinivalue_line("markers", "grad: enable autograd for this test (optimizer step)")


@pytest.fixture(autouse=True)
def _grad(request):
    """Default every test to no-grad — analysis/eval code must never need autograd, and a
    retained graph is a silent OOM footgun. Optimizer tests opt back in with ``@pytest.mark.grad``
    (module-level ``pytestmark``)."""
    with torch.set_grad_enabled(request.node.get_closest_marker("grad") is not None):
        yield


@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def tiny_ae():
    """Factory: ``tiny_ae(kind="composite", d_model=16, d_hidden=64, d_latent=32, dtype=torch.float64)``.
    Deterministic seed. ``d_hidden`` is ignored by non-Composite AEs but harmless to
    pass; baseline callers must add ``k=...``.
    """
    def _make(*, kind: str = "composite", d_model: int = 16, d_hidden: int = 64,
              d_latent: int = 32, dtype: torch.dtype = torch.float64, **extra):
        torch.manual_seed(0)
        return Autoencoder.from_config(
            kind=kind, d_model=d_model, d_hidden=d_hidden, d_latent=d_latent,
            alpha=0.1, **extra,
        ).to(dtype)
    return _make
