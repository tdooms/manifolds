"""ZCA whitener built from a warmup of cached activations, with shrinkage.

The Composite AE's loss geometry §2.3 shows the per-token bilinear Hessian
inherits a covariance factor; whitening the inputs absorbs that factor and
makes the per-factor Gauss-Newton block closer to a pure Khatri-Rao Gram.
Hypothesis: ``MuonCPD`` (which assumes Khatri-Rao is the metric) should match
plain Muon under whitened input.

Estimation:

    Σ̂ = (1/N) · Σ_t  x_t x_tᵀ                        (over N warmup tokens)
    Σ  = (1−λ) · Σ̂ + λ · (tr(Σ̂)/d) · I              (Ledoit-Wolf-style shrinkage)
    W  = Σ^{-1/2}                                     (ZCA whitener, symmetric)

A single batch of ~8k tokens at ``d_model=1024`` would leave ``Σ̂`` poorly
conditioned. The shrinkage with ``λ ≈ 0.05`` and ≥10 batches of warmup is the
minimum that gives a numerically stable ``Σ^{-1/2}``. Apply as
``x_white = x @ W`` (W is symmetric, so left/right are equivalent).

The whitener is computed once, frozen, and applied per-step. The L2-norm
inside ``loss_fn`` continues to run *after* whitening, so the final input to
the AE is the unit-vector projection of the whitened activation.
"""
import torch
from torch import Tensor


@torch.no_grad()
def build_whitener(cache, d_model: int, *, device, dtype,
                   n_warmup_batches: int = 10,
                   shrinkage: float = 0.05,
                   floor: float = 1e-12) -> Tensor:
    """Return ``W = Σ^{-1/2}`` of shape ``(d_model, d_model)`` in ``dtype``.

    Args:
        cache: an iterable yielding ``(acts, *_)`` tuples; ``acts`` has last
            dim ``d_model``. Iteration is restarted via ``iter(cache)``.
        d_model: activation dimension; sets the shape of ``W``.
        device: cuda device for the eigh.
        dtype: cast ``W`` to this dtype on return (typically ``torch.bfloat16``).
        n_warmup_batches: how many batches to draw to build ``Σ̂``. Default 10
            is the empiricist-reviewer-recommended minimum for ``d_model=1024``.
        shrinkage: ``λ ∈ [0, 1]``; ``0.05`` is a mild ridge that keeps the
            eigenvalue floor well above noise. Pass ``0`` to disable.
        floor: minimum eigenvalue post-shrinkage before taking ``λ^{-1/2}``.

    The matrix is symmetric (``Σ^{-1/2}`` of a symmetric Σ), so callers may
    apply via ``x @ W`` or ``W @ x.T`` equivalently.
    """
    sigma = torch.zeros(d_model, d_model, device=device, dtype=torch.float32)
    n_tokens = 0
    src = iter(cache)
    for _ in range(n_warmup_batches):
        batch, *_ = next(src)
        a = batch.to(device, non_blocking=True).reshape(-1, d_model).float()
        sigma.addmm_(a.T, a)                                                   # in-place Σ̂ += a.T @ a
        n_tokens += a.shape[0]
    sigma.div_(n_tokens)

    tau = sigma.diagonal().mean()                                              # tr(Σ̂)/d, before shrinkage
    sigma.mul_(1.0 - shrinkage)
    sigma.diagonal().add_(shrinkage * tau)

    evals, evecs = torch.linalg.eigh(sigma)
    evals.clamp_(min=floor)
    w = (evecs * evals.rsqrt()) @ evecs.T                                      # U·diag(λ^{-1/2})·Uᵀ
    return w.to(dtype)
