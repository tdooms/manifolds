import pytest
import torch

from autoencoders import Autoencoder


@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def acts(device):
    torch.manual_seed(0)
    return torch.randn(16, 64, device=device)                               # (n_tokens, d_model)


@pytest.fixture
def scale(device):
    return torch.tensor(1.0, device=device)


@pytest.fixture
def tiny_ae():
    """Factory: ``tiny_ae(kind="composite", d_model=16, d_hidden=64, d_latent=32, dtype=torch.float64)``.
    Deterministic seed, single-tile (``tiles=1``). ``d_hidden`` is ignored by non-Composite
    AEs but harmless to pass; topk callers must add ``k=...``.
    """
    def _make(*, kind: str = "composite", d_model: int = 16, d_hidden: int = 64,
              d_latent: int = 32, dtype: torch.dtype = torch.float64, **extra):
        torch.manual_seed(0)
        return Autoencoder.from_config(
            kind=kind, d_model=d_model, d_hidden=d_hidden, d_latent=d_latent,
            hoyer=0.1, layer=0, tiles=1, **extra,
        ).to(dtype)
    return _make
