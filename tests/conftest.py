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
    """Factory: ``tiny_ae(kind="mixed", d_model=16, expansion=4, bottleneck=2, dtype=torch.float64)``.
    Deterministic seed, single-tile (``tiles=1``) so dense forms are tractable in tests.
    """
    def _make(*, kind: str = "mixed", d_model: int = 16, expansion: int = 4,
              bottleneck: int = 2, dtype: torch.dtype = torch.float64):
        torch.manual_seed(0)
        return Autoencoder.from_config(
            kind=kind, d_model=d_model, expansion=expansion, bottleneck=bottleneck,
            hoyer=0.1, layer=0, tiles=1,
        ).to(dtype)
    return _make
