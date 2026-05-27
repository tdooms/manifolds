"""MuonCPD — intrinsic Muon for the ``(left, right)`` pair of a bilinear AE, plus an
Aurora-flavoured variant.

For a CPD ``T = Σ_r a_r ⊗ b_r ⊗ c_r``, the pull-back of the ambient Frobenius norm onto a
perturbation of factor ``A`` is ``‖δA‖²_intrinsic = tr(δA^T δA · M_A)`` with the Khatri-Rao
Gram ``M_A = (B^T B) ⊙ (C^T C)`` (R×R, symmetric PSD). The LMO under that metric is
``ΔA = polar(g · M^{-1/2}) · M^{-1/2}``. We never form ``M^{-1/2}``: ``g · M^{-1/2}`` is
evaluated as a degree-``CHEB_DEGREE`` Chebyshev polynomial in ``M`` acting on ``g`` — the
same trick Muon's polar uses for ``(X^T X)^{-1/2}``. Inner GEMMs run in bf16; the
3-term recurrence's cancellation step keeps fp32.

The optimizer updates **two of the three** CPD factors — the bilinear-form (``left``,
``right``) pair. The third factor (``composition``) is passed as a Gram-only ``context``
reference and should be optimized externally (typically AdamW). Empirically, applying any
polar-based Muon variant to the composition factor of a sparsified composite AE breaks
training; routing composition through AdamW is what works.

:class:`AuroraCPD` swaps the inner ``polar`` for an Aurora-style polar — ``pp_iterations``
rounds of log-space row-leverage uniformisation around each NS pass (Tilde blog recipe).

**Tuning ``eps_M`` for Chebyshev convergence**: the ridge bounds ``κ(M) ≤ λ_max/eps_M``.
Chebyshev's pointwise error decays as ``q^k`` with ``q = (√κ - 1)/(√κ + 1)``. At ``κ=100``
(eps_M ≈ 1e-2 against λ_max ~ 1) and the default ``CHEB_DEGREE = 5``, error ≈ 37%, which
matches Muon's polar slack band. Tightening eps_M much further (e.g. 1e-7, the previous
default) inflates κ into the 10⁷ regime where degree-5 Chebyshev is essentially the
identity — same compute, no whitening. Keeping eps_M at 1e-2 is the deterministic-but-fast
sweet spot; bigger gives more accuracy but distorts the M-metric further from the true
intrinsic geometry.
"""
import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer

# Polar Express coefficients (Amsel et al., arXiv:2505.16932v2), pre-divided by s = 1.05 bf16
# safety factor: p(σ) = aσ + bσ³ + cσ⁵, iteration-dependent.
PE_COEFS = tuple(
    (a / 1.05, b / 1.05**3, c / 1.05**5) for (a, b, c) in (
        (8.2872, -23.5959, 17.3004),
        (4.1071,  -2.9478,  0.5448),
        (3.9487,  -2.9089,  0.5518),
        (3.3184,  -2.4885,  0.5100),
        (2.3007,  -1.6689,  0.4188),
    )
)
POLAR_ITERS = 5                            # PE coefs are tuned for exactly 5 iters
CHEB_DEGREE = 5                            # ~37% error at κ=100, in Muon's polar-slack band
POWER_ITERS = 16                           # enough for near-degenerate M; cheap (matvec only)
LAM_MAX_SAFETY = 2.0                       # Chebyshev extrapolates outside [a, b] — pad generously
EPS = 1e-7

# Aurora row-uniformisation defaults — Tilde blog's `practical Aurora` recipe.
AURORA_PP_ITERATIONS = 2
AURORA_PP_BETA = 0.5


@torch.compile(fullgraph=True, dynamic=True)
def _polar(X: Tensor) -> Tensor:
    """Polar factor via Polar Express NS. bf16 inner loop, transposes wide → tall for the small-side Gram."""
    X = X.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / X.norm().clamp_min(EPS)
    for k in range(POLAR_ITERS):
        a, b, c = PE_COEFS[k]
        G = X @ X.T
        X = a * X + (b * G + c * (G @ G)) @ X
    return X.T if transposed else X


@torch.compile(fullgraph=True, dynamic=True)
def _aurora_polar(X: Tensor, pp_iterations: int, pp_beta: float) -> Tensor:
    """Polar with ``pp_iterations`` rounds of log-space row-leverage uniformisation
    (Aurora / `Tilde blog <https://blog.tilderesearch.com/blog/aurora>`_).

    fp32 outer loop (the log-space EMA needs the precision); the NS GEMMs each round
    run in bf16. PE NS uses the right-side form ``X ← a·X + X·(b·G + c·G²)`` with
    ``G = Xᵀ X`` so the Gram stays on the small ``(n, n)`` side after wide→tall transpose
    (Aurora's convention is the opposite of :func:`_polar`'s).

    The original Aurora recipe scales by ``√(n/m)`` before each NS pass; since NS
    self-normalises (``Y / ‖Y‖_F`` is the first line of every iteration) the polar
    is scale-invariant, so the constant is mathematically redundant and dropped here."""
    transposed = X.size(0) < X.size(1)                                          # Aurora: tall after transpose
    if transposed:
        X = X.T
    m = X.size(0)
    X = X.float()
    X = X / X.norm().clamp_min(EPS)
    log_d = X.new_zeros(m)
    for _ in range(pp_iterations):
        log_r = X.norm(dim=1).clamp_min(EPS).log()
        log_d = pp_beta * log_d + (1 - pp_beta) * log_r
        Y = (X * (-log_d).exp().unsqueeze(1)).bfloat16()
        Y = Y / Y.norm().clamp_min(EPS)
        for k in range(POLAR_ITERS):
            a, b, c = PE_COEFS[k]
            G = Y.T @ Y                                                          # (n, n) — small
            Y = a * Y + Y @ (b * G + c * (G @ G))
        X = Y.float()
    return X.T if transposed else X


def _lambda_max(M: Tensor) -> float:
    """λ_max(M) by power iteration. Cold-start every call by design — state propagation across
    optimizer steps is a footgun (an earlier warm-start attempt silently corrupted training)."""
    v = torch.randn(M.size(0), device=M.device, dtype=torch.float32)
    v /= v.norm().clamp_min(EPS)
    for _ in range(POWER_ITERS):
        v = M @ v
        v /= v.norm().clamp_min(EPS)
    return float((v @ M @ v).clamp_min(EPS).item())


def _chebyshev_coefs(lam_min: float, lam_max: float, device) -> Tensor:
    """Coefs of the degree-CHEB_DEGREE Chebyshev expansion of λ^{-1/2} on [lam_min, lam_max]
    via Gauss-Chebyshev quadrature on 2(k+1) nodes — exact through degree 2k+1."""
    n_nodes = 2 * (CHEB_DEGREE + 1)
    theta = (torch.arange(n_nodes, device=device, dtype=torch.float32) + 0.5) * (torch.pi / n_nodes)
    lam = 0.5 * ((lam_max - lam_min) * torch.cos(theta) + (lam_max + lam_min))
    f = lam.pow(-0.5)
    n = torch.arange(CHEB_DEGREE + 1, device=device, dtype=torch.float32).unsqueeze(1)
    return (2 / n_nodes) * (f * torch.cos(n * theta)).sum(dim=1)


@torch.compile(fullgraph=True, dynamic=True)
def _msqrt_apply(M_hat_bf: Tensor, g: Tensor, coefs: Tensor) -> Tensor:
    """g · M^{-1/2} via Chebyshev polynomial in M_hat (the spectrum-rescaled M). Inner GEMM is
    bf16 (tensor cores); the 3-term recurrence's ``2·curr − prev`` cancellation keeps fp32."""
    prev = g.float()
    curr = (g.bfloat16() @ M_hat_bf).float()
    y = (coefs[0] / 2) * prev + coefs[1] * curr
    for n in range(2, coefs.numel()):
        nxt = 2 * (curr.bfloat16() @ M_hat_bf).float() - prev
        y = y + coefs[n] * nxt
        prev, curr = curr, nxt
    return y.to(g.dtype)


def _prepare_msqrt(G1: Tensor, G2: Tensor, eps_M: float) -> tuple[Tensor, float]:
    """Build the bf16 ``M_hat`` (spectrum rescaled to ``[-1, 1]``) and return ``(M_hat_bf, lam_max)``.

    The intermediate fp32 ``R × R`` matrix ``M`` is bounded to this function — it falls out of
    scope on return, freeing ``~R²·4 B`` (1 GB at R=16k) before the Chebyshev recurrence allocates
    its own ``(d, R)`` working set. In-place ops on ``M`` are safe: it's freshly Hadamard-allocated,
    not a view of any caller tensor.
    """
    M = G1 * G2                                                                # fresh tensor, no view aliasing
    M.diagonal().add_(eps_M)                                                   # .diagonal() is a view; .add_ mutates M
    lam_max = _lambda_max(M) * LAM_MAX_SAFETY
    scale = lam_max - eps_M
    M.mul_(2.0 / scale).diagonal().sub_((lam_max + eps_M) / scale)             # in-place affine rescale
    return M.bfloat16(), lam_max                                               # M's refcount drops to 0 at return


class MuonCPD(Optimizer):
    """Intrinsic Muon on the ``(left, right)`` factor pair of a bilinear AE — the third
    factor (``composition``) is passed as ``context`` for Gram building but **not updated**;
    route it through AdamW. ``factors`` is two ``(param, rank_axis)`` pairs sharing rank
    ``R``. ``context`` is one ``(tensor, rank_axis)`` reference for the composition factor;
    read fresh at each ``step()`` so it tracks AdamW's updates. ``eps_M`` is the Khatri-Rao
    ridge — caps ``κ(M) ≤ λ_max/eps_M``, which controls Chebyshev convergence directly."""

    def __init__(
        self, factors, *, context, lr: float = 0.02, weight_decay: float = 0.0,
        momentum: float = 0.95, eps_M: float = 1e-2,
    ) -> None:
        assert len(factors) == 2, "MuonCPD now updates only (left, right); pass composition via `context`."
        params = [p for p, _ in factors]
        rank_axes = tuple(ax for _, ax in factors)
        R = params[0].size(rank_axes[0])
        for p, ax in factors:
            assert p.ndim == 2
            assert ax in (0, 1)
            assert p.size(ax) == R, f"rank mismatch: {tuple(p.size())} on axis {ax} vs R={R}"
        ctx_param, ctx_axis = context
        assert ctx_param.ndim == 2
        assert ctx_axis in (0, 1)
        assert ctx_param.size(ctx_axis) == R, (
            f"context rank mismatch: {tuple(ctx_param.size())} on axis {ctx_axis} vs R={R}"
        )
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum,
                                  "eps_M": eps_M, "rank_axes": rank_axes})
        self.context_param = ctx_param
        self.context_axis = ctx_axis

    @torch.no_grad()
    def step(self):                                                            # type: ignore[override]
        for group in self.param_groups:
            ps, axes = group["params"], group["rank_axes"]
            lr, wd, mom, eps_M = group["lr"], group["weight_decay"], group["momentum"], group["eps_M"]

            updates = []                                                       # Nesterov momentum (Muon-style)
            for p in ps:
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.lerp_(p.grad, 1 - mom)
                updates.append(p.grad.lerp(buf, mom))

            # bf16 inputs → tensor-core GEMM → fp32 outputs. Grams: own two factors + context.
            # Read context fresh each step so it reflects the other optimizer's updates.
            grams = []
            for p, ax in zip(ps, axes, strict=True):
                p_bf = p.bfloat16()
                G = p_bf.T @ p_bf if ax == 1 else p_bf @ p_bf.T
                grams.append(G.float())
            G_L, G_R = grams                                                   # left's and right's
            ctx_bf = self.context_param.bfloat16()
            G_C = (ctx_bf.T @ ctx_bf if self.context_axis == 1 else ctx_bf @ ctx_bf.T).float()

            # Each factor's M pairs context Gram (composition) with the *other* factor's Gram.
            for p, ax, upd, G_other in zip(ps, axes, updates, [G_R, G_L], strict=True):
                M_hat_bf, lam_max = _prepare_msqrt(G_C, G_other, eps_M)
                coefs = _chebyshev_coefs(eps_M, lam_max, M_hat_bf.device)

                g = upd.transpose(ax, -1).contiguous()                         # rank → last, (d, R)
                whitened = _msqrt_apply(M_hat_bf, g, coefs)
                full = _msqrt_apply(M_hat_bf, _polar(whitened).to(g.dtype), coefs).transpose(ax, -1)
                full = full * max(1.0, full.size(-2) / full.size(-1)) ** 0.5  # Keller lr-adjust
                p.mul_(1 - lr * wd).add_(full.reshape(p.shape), alpha=-lr)


class AuroraCPD(Optimizer):
    """MuonCPD with Aurora-style row-uniformisation on the inner polar. Constructor mirrors
    :class:`MuonCPD` plus ``pp_iterations`` (default ``2``) and ``pp_beta`` (default ``0.5``)
    — Tilde blog's `practical Aurora` defaults. Per step the update direction is
    ``aurora_polar(g · M^{-1/2}) · M^{-1/2}`` instead of ``polar(g · M^{-1/2}) · M^{-1/2}``;
    the extra cost is ~15-20% wallclock (a couple of NS GEMMs per factor)."""

    def __init__(
        self, factors, *, context, lr: float = 0.02, weight_decay: float = 0.0,
        momentum: float = 0.95, eps_M: float = 1e-2,
        pp_iterations: int = AURORA_PP_ITERATIONS, pp_beta: float = AURORA_PP_BETA,
    ) -> None:
        assert len(factors) == 2, "AuroraCPD now updates only (left, right); pass composition via `context`."
        params = [p for p, _ in factors]
        rank_axes = tuple(ax for _, ax in factors)
        R = params[0].size(rank_axes[0])
        for p, ax in factors:
            assert p.ndim == 2
            assert ax in (0, 1)
            assert p.size(ax) == R, f"rank mismatch: {tuple(p.size())} on axis {ax} vs R={R}"
        ctx_param, ctx_axis = context
        assert ctx_param.ndim == 2
        assert ctx_axis in (0, 1)
        assert ctx_param.size(ctx_axis) == R, (
            f"context rank mismatch: {tuple(ctx_param.size())} on axis {ctx_axis} vs R={R}"
        )
        super().__init__(params, {"lr": lr, "weight_decay": weight_decay, "momentum": momentum,
                                  "eps_M": eps_M, "rank_axes": rank_axes,
                                  "pp_iterations": pp_iterations, "pp_beta": pp_beta})
        self.context_param = ctx_param
        self.context_axis = ctx_axis

    @torch.no_grad()
    def step(self):                                                            # type: ignore[override]
        for group in self.param_groups:
            ps, axes = group["params"], group["rank_axes"]
            lr, wd, mom, eps_M = group["lr"], group["weight_decay"], group["momentum"], group["eps_M"]
            pp, beta = group["pp_iterations"], group["pp_beta"]

            updates = []
            for p in ps:
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.lerp_(p.grad, 1 - mom)
                updates.append(p.grad.lerp(buf, mom))

            grams = []
            for p, ax in zip(ps, axes, strict=True):
                p_bf = p.bfloat16()
                G = p_bf.T @ p_bf if ax == 1 else p_bf @ p_bf.T
                grams.append(G.float())
            G_L, G_R = grams
            ctx_bf = self.context_param.bfloat16()
            G_C = (ctx_bf.T @ ctx_bf if self.context_axis == 1 else ctx_bf @ ctx_bf.T).float()

            for p, ax, upd, G_other in zip(ps, axes, updates, [G_R, G_L], strict=True):
                M_hat_bf, lam_max = _prepare_msqrt(G_C, G_other, eps_M)
                coefs = _chebyshev_coefs(eps_M, lam_max, M_hat_bf.device)

                g = upd.transpose(ax, -1).contiguous()
                whitened = _msqrt_apply(M_hat_bf, g, coefs)
                polar_g = _aurora_polar(whitened, pp, beta).to(g.dtype)
                full = _msqrt_apply(M_hat_bf, polar_g, coefs).transpose(ax, -1)
                full = full * max(1.0, full.size(-2) / full.size(-1)) ** 0.5
                p.mul_(1 - lr * wd).add_(full.reshape(p.shape), alpha=-lr)


