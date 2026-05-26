"""Tests for the BAE sparsifier schedule."""

import math

import pytest
import torch
from torch import nn

from bae.utils.sparsifier import Sparsifier


def test_smooth_log_gamma_schedule():
    gamma = math.sqrt(2.0)
    sp = Sparsifier(
        [], support=0.001, total_steps=1024, warmup=0.5,
        schedule="smooth_log", smooth_log_gamma=gamma,
    )

    assert sp._keep_frac(0.0) == pytest.approx(1.0)
    assert sp._keep_frac(1.0) == pytest.approx(0.001)
    assert sp._keep_frac(0.5) == pytest.approx(math.exp((0.5 ** gamma) * math.log(0.001)))
    assert sp._keep_frac(0.5) > math.exp(0.5 * math.log(0.001))
    assert sp._keep_frac(0.5) < 0.001 + (1 - 0.001) * (1 - 0.5) ** 2


def test_smooth_log_gamma_one_matches_log():
    log_sp = Sparsifier([], support=0.001, total_steps=1024, schedule="log")
    smooth_sp = Sparsifier([], support=0.001, total_steps=1024, schedule="smooth_log", smooth_log_gamma=1.0)

    assert smooth_sp._keep_frac(0.37) == pytest.approx(log_sp._keep_frac(0.37))


def test_quadratic_log_tail_reserves_final_decade():
    sp = Sparsifier(
        [], support=0.001, total_steps=1024, warmup=0.5,
        schedule="quadratic_log_tail", tail_support=0.01, tail_fraction=0.25,
    )

    assert sp._keep_frac(0.0) == pytest.approx(1.0)
    assert sp._keep_frac(0.75) == pytest.approx(0.01)
    assert sp._keep_frac(1.0) == pytest.approx(0.001)
    assert sp._keep_frac(0.875) == pytest.approx((0.01 * 0.001) ** 0.5)


def test_unknown_sparsifier_schedule_errors():
    sp = Sparsifier([], support=0.001, total_steps=10, schedule="mystery")

    with pytest.raises(ValueError, match="unknown sparsifier schedule"):
        sp._keep_frac(0.5)


def test_sparsifier_ignores_masked_phantom_mass():
    lin = nn.Linear(4, 2, bias=False)
    sp = Sparsifier([(lin, torch.abs)], support=0.5, total_steps=2, warmup=0.0, finetune=0.0)
    _, mask, w, _ = sp.items[0]

    with torch.no_grad():
        mask.copy_(torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=mask.dtype))
        w.copy_(torch.tensor([[2.0, 2.0, 100.0, 100.0], [2.0, 2.0, 100.0, 100.0]]))

    sp.step()

    assert torch.equal(mask, torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=mask.dtype))
    assert torch.equal(w, torch.tensor([[2.0, 2.0, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0]]))


def test_sparsifier_masks_matching_optimizer_state():
    lin = nn.Linear(4, 2, bias=False)
    sp = Sparsifier([(lin, torch.abs)], support=0.5, total_steps=2, warmup=0.0, finetune=0.0)
    _, mask, w, _ = sp.items[0]
    opt = torch.optim.SGD([w], lr=0.1)
    opt.state[w]["momentum_buffer"] = torch.ones_like(w)
    opt.state[w]["step"] = torch.tensor(1.0)

    with torch.no_grad():
        mask.copy_(torch.tensor([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=mask.dtype))
        w.fill_(1.0)

    sp.step([opt])

    assert torch.equal(opt.state[w]["momentum_buffer"], mask)
    assert opt.state[w]["step"].item() == 1.0


def test_sparsifier_project_does_not_advance_schedule():
    lin = nn.Linear(4, 2, bias=False)
    sp = Sparsifier([(lin, torch.abs)], support=0.5, total_steps=4, warmup=0.5, finetune=0.0)
    _, mask, w, _ = sp.items[0]
    opt = torch.optim.SGD([w], lr=0.1)
    opt.state[w]["momentum_buffer"] = torch.ones_like(w)

    with torch.no_grad():
        mask.copy_(torch.tensor([[1, 0, 1, 0], [1, 0, 1, 0]], dtype=mask.dtype))
        w.fill_(2.0)

    sp.project([opt])

    assert sp._step == 0
    assert torch.equal(w, torch.tensor([[2.0, 0.0, 2.0, 0.0], [2.0, 0.0, 2.0, 0.0]]))
    assert torch.equal(opt.state[w]["momentum_buffer"], mask)
