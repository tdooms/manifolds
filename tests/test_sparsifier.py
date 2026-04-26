"""Sparsifier anneals to the target ``nnz`` fraction and bakes the mask on freeze."""
import torch
from torch import nn

from autoencoders.utils import Sparsifier


def test_anneals_to_target_nnz():
    torch.manual_seed(0)
    lin = nn.Linear(64, 64, bias=False)
    n = lin.weight.numel()
    sp = Sparsifier([lin], nnz=0.1, total_steps=10, warmup=0.2, finetune=0.0)

    # After warmup_end (=2 steps) the mask should be at the target fraction.
    for _ in range(2):
        sp.step()
    kept = sp.items[0][1].sum().item()
    assert kept == round(n * 0.1)


def test_freeze_zeros_pruned_weights():
    lin = nn.Linear(32, 32, bias=False)
    sp = Sparsifier([lin], nnz=0.25, total_steps=4, warmup=0.5, finetune=0.0)

    for _ in range(4):
        sp.step()
    sp.freeze()

    assert not hasattr(lin, "parametrizations")
    assert (lin.weight != 0).sum().item() == round(lin.weight.numel() * 0.25)


def test_nnz_one_is_a_no_op():
    lin = nn.Linear(8, 8, bias=False)
    original = lin.weight.detach().clone()
    sp = Sparsifier([lin], nnz=1.0, total_steps=4)
    for _ in range(4):
        sp.step()
    assert torch.equal(lin.weight, original)
    assert sp.items == []
    assert sp.nnz == 1.0                                                    # off → fraction is 1.0
