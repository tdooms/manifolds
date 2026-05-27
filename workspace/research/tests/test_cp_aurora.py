"""CP-Aurora research-artifact coverage."""

import torch

from workspace.research.cp_aurora import CPAuroraDiagonal, _c_masked
from bae.utils.sparsifier import Sparsifier


def test_c_masked_reads_parametrized_weight():
    lin = torch.nn.Linear(4, 2, bias=False)
    sp = Sparsifier([(lin, torch.abs)], support=0.5, total_steps=2, warmup=0.0, finetune=0.0)
    _, mask, w, _ = sp.items[0]

    with torch.no_grad():
        mask.copy_(torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=mask.dtype))
        w.fill_(3.0)

    masked = _c_masked(lin)

    assert torch.equal(masked, w * mask)
    assert torch.equal(lin.weight, w * mask)


def test_cpaurora_diagonal_cpu_smoke_uses_masked_c():
    torch.manual_seed(0)
    rank = 8
    L = torch.nn.Parameter(torch.randn(rank, 4))
    R = torch.nn.Parameter(torch.randn(rank, 4))
    C = torch.nn.Linear(rank, 3, bias=False)
    sp = Sparsifier([(C, torch.abs)], support=0.5, total_steps=2, warmup=0.0, finetune=0.0)
    _, mask, w, _ = sp.items[0]

    with torch.no_grad():
        w.normal_()
        mask[:, : rank // 2] = 0.0
        mask[:, rank // 2 :] = 1.0
    sp.project()

    opt = CPAuroraDiagonal(L, R, c_module=C, lr=0.01, pp_iterations=1)
    L.grad = torch.randn_like(L)
    R.grad = torch.randn_like(R)

    opt.step()

    assert torch.isfinite(L).all()
    assert torch.isfinite(R).all()
    assert "buf" in opt.state[L]
    assert "buf" in opt.state[R]
