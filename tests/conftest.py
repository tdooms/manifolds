import pytest
import torch


@pytest.fixture
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def acts(device):
    torch.manual_seed(0)
    return torch.randn(2, 8, 64, device=device)


@pytest.fixture
def mask(device):
    return torch.ones(2, 8, device=device)


@pytest.fixture
def scale(device):
    return torch.tensor(1.0, device=device)
