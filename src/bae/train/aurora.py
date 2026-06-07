"""Aurora optimizer — vendored from `tilde-research/aurora-release
<https://github.com/tilde-research/aurora-release>`_.

Two files combined here verbatim: ``polar.py`` (12-step simple-quintic Newton-Schulz,
byte-compatible with modded-nanoGPT's track-3 baseline) and ``aurora.py`` (the Aurora
update rule). Wrapped in :class:`Aurora`, an :class:`Optimizer` subclass, so the trainer
just calls ``.step()`` like with Muon. Constants ``pp_iterations=2`` and ``pp_beta=0.5``
(Tilde defaults) are not exposed — running Aurora *is* accepting them.

Algorithm: Nesterov momentum → leverage-uniform polar (row-oblique ∩ Stiefel projection)
→ spectral aspect-ratio scale → decoupled weight decay.
"""
import torch
from torch.optim.optimizer import Optimizer, ParamsT


@torch.no_grad()
def polar(grad: torch.Tensor) -> torch.Tensor:
    """Polar factor via 12-step simple-quintic Newton-Schulz.

    Args:
        grad: input matrix of shape [..., m, n].

    Returns:
        polar(grad) of the same shape, in bfloat16. All non-zero singular values
        of grad are mapped to 1.
    """
    assert grad.ndim >= 2
    iterate = grad.bfloat16()
    if grad.size(-2) > grad.size(-1):
        iterate = iterate.mT

    # Ensure spectral norm <= 1 so the iteration converges to polar.
    iterate = iterate / (iterate.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Simple-quintic coefficients: p(s) = a·s + b·s³ + c·s⁵ with s=1 super-attracting.
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        gram = iterate @ iterate.mT
        poly = b * gram + c * gram @ gram
        iterate = a * iterate + poly @ iterate

    if grad.size(-2) > grad.size(-1):
        iterate = iterate.mT
    return iterate


@torch.no_grad()
def aurora_project(grad, pp_iterations=2, pp_beta=0.5, eps=1e-7):
    """Leverage-uniform polar projection — the body of the official :func:`aurora`
    update rule (Tilde lines 81-102) factored out as a standalone function. Same
    algorithm, same defaults; not byte-distinguishable from the
    inline form. For a square input, falls through to plain :func:`polar`; otherwise
    iteratively orthogonalises while preconditioning row norms toward ``√(n/m)``."""
    m, n = grad.size(-2), grad.size(-1)
    if m == n:
        return polar(grad)
    transposed = m < n
    if transposed:
        grad = grad.mT
        m, n = n, m
    grad32 = grad.to(torch.float32)
    target_row_sq = n / m
    row_norm = grad32.norm(dim=-1, keepdim=True).clamp_(min=eps)
    precond = 1.0 / row_norm
    for k in range(pp_iterations):
        polar_factor = polar(precond * grad32)
        if k < pp_iterations - 1:
            row_sq = polar_factor.to(torch.float32).pow(2).sum(dim=-1, keepdim=True).clamp_(min=eps * eps)
            precond = precond * (target_row_sq / row_sq).pow(pp_beta)
    return polar_factor.mT if transposed else polar_factor


@torch.no_grad()
def aurora(
    weight,
    grad,
    momentum,
    eta=0.05,
    weight_decay=0.025,
    mu=0.95,
    nesterov=True,  # vendored verbatim from tilde-research/aurora-release
    pp_iterations=2,
    pp_beta=0.5,
    eps=1e-7,
):
    # SGD-momentum (Nesterov by default).
    momentum.lerp_(grad, 1 - mu)
    # Clone when not using Nesterov to avoid scaling the momentum buffer in-place below.
    update = grad.lerp_(momentum, mu) if nesterov else momentum.clone()
    # Aurora's leverage-uniform polar via diagonal preconditioning.
    update = aurora_project(update, pp_iterations, pp_beta, eps)
    # Spectral aspect-ratio scaling (Muon convention).
    update *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5
    # Decoupled weight decay then apply.
    weight.mul_(1 - eta * weight_decay)
    weight.add_(update, alpha=-eta)
    return weight


class Aurora(Optimizer):
    """Optimizer-API wrapper around :func:`aurora`. Same constructor surface as
    :class:`torch.optim.Muon`; only 2-D parameters are supported. Clones ``p.grad``
    before passing — the underlying :func:`aurora` writes intermediate state into grad,
    and the trainer reads ``p.grad`` after step for the grad-norm log."""

    def __init__(
        self,
        params: ParamsT,
        *,
        lr: float = 1e-3,
        weight_decay: float = 0.025,
        momentum: float = 0.95,
        nesterov: bool = True,
    ) -> None:
        defaults = {"lr": lr, "weight_decay": weight_decay, "momentum": momentum, "nesterov": nesterov}
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                assert p.ndim == 2, f"Aurora only supports 2-D parameters; got {tuple(p.size())}"

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                aurora(
                    p, p.grad.clone(), state["momentum_buffer"],
                    eta=group["lr"], weight_decay=group["weight_decay"],
                    mu=group["momentum"], nesterov=group["nesterov"],
                )

        return loss
