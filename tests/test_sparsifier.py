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


def test_keep_frac_reaches_target_at_warmup_end():
    """``keep_frac = nnz + (1−nnz)·(1−t)^POWER`` lands exactly at ``nnz`` when t=1
    (i.e. step == warmup_end). The polynomial schedule's gentle landing (POWER>1) shouldn't
    create an off-by-one where the final fraction never quite reaches target.
    """
    import pytest
    lin = nn.Linear(64, 64, bias=False)
    sp = Sparsifier([lin], nnz=0.1, total_steps=20, warmup=0.5, finetune=0.0)

    # warmup_end = int(0.5 * 20) = 10. After 10 steps t=1 ⇒ keep_frac = nnz exactly.
    for _ in range(10):
        sp.step()
    # rounding to integer weight count: ~0.1 ± 1/n_weights
    assert sp.nnz == pytest.approx(0.1, abs=1 / lin.weight.numel())


def test_freeze_after_finetune_start():
    """Beyond ``finetune_start = (1 − finetune) * total_steps``, the mask must not change
    even if the sparsifier is stepped further.
    """
    torch.manual_seed(0)
    lin = nn.Linear(64, 64, bias=False)
    sp = Sparsifier([lin], nnz=0.1, total_steps=10, warmup=0.2, finetune=0.5)

    # finetune_start = int(0.5 * 10) = 5. Run past warmup, capture the mask, then run more.
    for _ in range(5):
        sp.step()
    frozen = sp.items[0][1].clone()

    # Mutate the underlying weight to perturb the would-be top-k decision.
    with torch.no_grad():
        lin.parametrizations.weight.original.add_(torch.randn_like(lin.parametrizations.weight.original))

    for _ in range(5):
        sp.step()
    assert torch.equal(sp.items[0][1], frozen)
