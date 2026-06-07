"""Pure-math invariants for the similarity helpers in ``bae.analysis.metrics``."""
import torch

from bae.analysis.metrics import off_diagonal_mean


def test_off_diagonal_mean_identity_is_zero():
    """Identity matrix has off-diagonal mean = 0."""
    assert off_diagonal_mean(torch.eye(5)) == 0.0


def test_off_diagonal_mean_ones_minus_identity():
    """``J - I`` (zero diagonal, ones elsewhere) has off-diagonal mean = 1."""
    block = torch.ones(5, 5) - torch.eye(5)
    assert off_diagonal_mean(block) == 1.0


def test_off_diagonal_mean_uniform_off_diagonal():
    """``trace=0`` matrix with constant off-diagonal ``c`` averages to ``c`` regardless of size."""
    n, c = 7, 0.3
    block = c * (torch.ones(n, n) - torch.eye(n))
    assert abs(off_diagonal_mean(block) - c) < 1e-6
