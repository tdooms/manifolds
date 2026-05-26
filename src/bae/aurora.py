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
def polar(G: torch.Tensor) -> torch.Tensor:
    """Polar factor via 12-step simple-quintic Newton-Schulz.

    Args:
        G: input matrix of shape [..., m, n].

    Returns:
        polar(G) of the same shape, in bfloat16. All non-zero singular values
        of G are mapped to 1.
    """
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm <= 1 so the iteration converges to polar.
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Simple-quintic coefficients: p(σ) = aσ + bσ³ + cσ⁵ with σ=1 super-attracting.
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


@torch.no_grad()
def aurora_project(G, pp_iterations=2, pp_beta=0.5, eps=1e-7):
    """Leverage-uniform polar projection — the body of the official :func:`aurora`
    update rule (Tilde lines 81-102) factored out so other optimisers (CPAurora)
    can reuse it. Same algorithm, same defaults; not byte-distinguishable from the
    inline form. For a square input, falls through to plain :func:`polar`; otherwise
    iteratively orthogonalises while preconditioning row norms toward ``√(n/m)``."""
    m, n = G.size(-2), G.size(-1)
    if m == n:
        return polar(G)
    transposed = m < n
    if transposed:
        G = G.mT
        m, n = n, m
    G32 = G.to(torch.float32)
    target_row_sq = n / m
    row_norm = G32.norm(dim=-1, keepdim=True).clamp_(min=eps)
    D = 1.0 / row_norm
    for k in range(pp_iterations):
        U = polar(D * G32)
        if k < pp_iterations - 1:
            row_sq = U.to(torch.float32).pow(2).sum(dim=-1, keepdim=True).clamp_(min=eps * eps)
            D = D * (target_row_sq / row_sq).pow(pp_beta)
    return U.mT if transposed else U


@torch.no_grad()
def aurora(
    W,
    G,
    momentum,
    eta=0.05,
    weight_decay=0.025,
    mu=0.95,
    nesterov=True,  # noqa: FBT002 — vendored verbatim from tilde-research/aurora-release
    pp_iterations=2,
    pp_beta=0.5,
    eps=1e-7,
):
    if W.ndim != 2:
        raise ValueError(f"aurora expects 2D weight tensors, got shape {tuple(W.shape)}")
    if G.shape != W.shape:
        raise ValueError(f"G shape {tuple(G.shape)} must match W shape {tuple(W.shape)}")
    if momentum.shape != W.shape:
        raise ValueError(f"momentum shape {tuple(momentum.shape)} must match W shape {tuple(W.shape)}")
    if not (0.0 < mu < 1.0):
        raise ValueError(f"mu must be in (0, 1), got {mu}")
    if eta <= 0.0:
        raise ValueError(f"eta must be positive, got {eta}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    if pp_iterations < 1:
        raise ValueError(f"pp_iterations must be >= 1, got {pp_iterations}")
    if pp_beta <= 0.0:
        raise ValueError(f"pp_beta must be positive, got {pp_beta}")

    # SGD-momentum (Nesterov by default).
    momentum.lerp_(G, 1 - mu)
    # Clone when not using Nesterov to avoid scaling the momentum buffer in-place below.
    update = G.lerp_(momentum, mu) if nesterov else momentum.clone()
    # Aurora's leverage-uniform polar via diagonal preconditioning.
    update = aurora_project(update, pp_iterations, pp_beta, eps)
    # Spectral aspect-ratio scaling (Muon convention).
    update *= max(1, G.size(-2) / G.size(-1)) ** 0.5
    if not update.isfinite().all():
        raise RuntimeError(
            f"aurora produced non-finite update for parameter of shape {tuple(W.shape)}. "
            "Check for NaN/Inf in gradients or an ill-conditioned weight matrix."
        )
    # Decoupled weight decay then apply.
    W.mul_(1 - eta * weight_decay)
    W.add_(update, alpha=-eta)
    return W


class Aurora(Optimizer):
    """Optimizer-API wrapper around :func:`aurora`. Same constructor surface as
    :class:`torch.optim.Muon`; only 2-D parameters are supported. Clones ``p.grad``
    before passing — the underlying :func:`aurora` writes intermediate state into G,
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
