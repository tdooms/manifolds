import pytest
import torch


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
