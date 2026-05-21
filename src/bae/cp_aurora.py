"""CP-Aurora — Aurora's leverage-uniform polar step in the CP storage pullback metric.

For a Composite AE with bilinear factors `(L, R_W)` of shape `(R, d_m)` and
composition `C` of shape `(d_ℓ, R)`, the *storage* CP tensor is

    W_{i, a, b}  =  Σ_α  C_{i, α}  L_{α, a}  R_{W, α, b}                       (1)

and the pullback of ambient Frobenius-on-W to each factor's parameter space
is block-diagonal with rank-axis Khatri–Rao Gram blocks:

    H_L  =  (CᵀC)  ⊙  (R_W R_Wᵀ)        ∈  ℝ^{R × R}                          (2)
    H_R  =  (CᵀC)  ⊙  (LLᵀ)            ∈  ℝ^{R × R}                          (3)

(Verified to fp64 against autograd in workspace/transient/verify_cp_muon.py.)

This optimizer operates on the **(L, R_W) pair** only; the composition factor
`C` is passed as `context` for Gram building and is updated externally (e.g.
by Aurora). The split avoids dense polar steps fighting the sparse support
during sparsifier anneal.

Per-step direction for each factor X ∈ {L, R_W}, with rank on axis 0:

    Y_X  =  H_X⁻¹ᐟ²  ·  upd_X                                                  (4a)
    U_X  =  AuroraProject(Y_X)                                                 (4b)
    ΔX   =  H_X⁻¹ᐟ²  ·  U_X                                                    (4c)
    p    ←  (1 − η · wd) · p  −  η · ΔX                                        (4d)

`H_X⁻¹ᐟ²` is the degree-5 Chebyshev polynomial in `H_X`'s rescaled spectrum
— no eigendecomposition. `AuroraProject` is the leverage-uniform polar
projection from Aurora (Tilde-research): preconditioner `D = 1/row_norms`,
iterated 2 rounds with EMA update `D ← D · (n/m / row_sq(U))^{pp_beta}`.
Vendored verbatim from :func:`bae.aurora.aurora` lines 81-102.

Previous version (CP-Muon, this file's git history) used plain
`polar(H⁻¹ᐟ² g) H⁻¹ᐟ²` instead of `H⁻¹ᐟ² AuroraProject(H⁻¹ᐟ² g)`. CP-Muon
on Composite-α=0.3 finished at mse=0.40 vs Aurora-on-all baseline 0.31 —
i.e. plain polar in M-metric is WORSE than just running Aurora-on-all.
This file is the upgrade: keep the M-metric sandwich, replace polar with
Aurora's leverage-uniform projection.

**Scope caveats** (don't overclaim):

- *Storage pullback*, not quadratic-form pullback. The metric is on the
  unsymmetrised `W`; the activation sees `sym(l_α r_αᵀ)`. Diagnostic
  `‖W-Wᵀ‖_F/‖W‖_F` (closed-form via Grams, no W materialisation)
  monitors whether the storage approximation is leaking capacity.
- *Row-uniformity in the rotated rank basis*, not on raw CP atoms.
  AuroraProject produces uniform rows in `U_X`, but `ΔX = H⁻¹ᐟ² U_X`
  re-mixes them. Monitor the anisotropy of `ΔX` directly.
- *Block preconditioning*, not full gauge quotient. Cross-factor terms
  in `JᵀJ` are dropped; the gauge group `(L_α, R_α, C_α) → (γL_α, γR_α,
  C_α/γ²)` is not fully quotiented.

**Weight decay = 0 by default on (L, R_W)** because factorwise WD on CP
storage is not gauge-invariant. The C-arm of WD is kept (via Aurora on
C externally) as a pragmatic apples-to-apples baseline-match, not as a
principled choice.

**Relative Tikhonov ridge** `eps_M_rel · tr(M)/R` (not absolute). An
absolute ridge has no stable meaning across factor shapes or training
state because the Khatri-Rao Gram spectrum varies with both.
"""
import math

import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize
from torch.optim.optimizer import Optimizer

from bae.aurora import aurora_project, polar


def _c_masked(c_module: nn.Module) -> Tensor:
    """Read the composition weight in a parametrize-aware way.

    The :class:`~bae.utils.sparsifier.Sparsifier` registers
    ``torch.nn.utils.parametrize`` on ``composition.weight``, replacing it with
    a computed accessor ``mask * original``. Aurora's polar updates to the
    underlying ``original`` parameter are dense and accumulate "phantom mass"
    at masked positions — these don't reach the loss (mask zeros them on
    forward) but corrupt ``CᵀC`` for any downstream optimizer that reads
    ``original`` directly. Always read through the accessor: ``c_module.weight``
    triggers parametrize and returns the masked tensor, regardless of whether
    parametrize is registered (pre-Sparsifier) or not.
    """
    return c_module.weight


def _c_param(c_module: nn.Module) -> Tensor:
    """The underlying parameter object — for in-place mutation only (gauge
    rebalance). After parametrize is registered, this is at
    ``c_module.parametrizations.weight.original``; before, it's
    ``c_module.weight`` directly."""
    if parametrize.is_parametrized(c_module, "weight"):
        return c_module.parametrizations.weight.original
    return c_module.weight

CHEB_DEGREE = 5                # ~37% error at κ=100; matches Muon's polar slack band
POWER_ITERS = 16
LAM_MAX_SAFETY = 2.0           # Chebyshev extrapolates outside [a, b] — pad generously
EPS = 1e-7

# Aurora's canonical defaults from Tilde blog. Treated as constants, not knobs.
PP_ITERATIONS = 2
PP_BETA = 0.5


def _lambda_max(M: Tensor) -> Tensor:
    """λ_max(M) via power iteration. Returns a 0-dim GPU tensor (no `.item()`
    sync). Deterministic Rademacher-style init via LCG-hashed indices — does
    not touch the global CUDA RNG, and generically overlaps the top eigvec
    (an all-ones vector can be eigvec-orthogonal in pathological structured
    matrices)."""
    R = M.size(0)
    idx = torch.arange(R, device=M.device, dtype=torch.int64)
    v = ((idx * 1103515245 + 12345) % 2).to(torch.float32).mul_(2).sub_(1)      # ±1, Rademacher hash
    v = v / v.norm().clamp_min(EPS)
    for _ in range(POWER_ITERS):
        v = M @ v
        v = v / v.norm().clamp_min(EPS)
    return (v @ M @ v).clamp_min(EPS)                                           # 0-dim tensor


def _chebyshev_coefs(lam_min: Tensor, lam_max: Tensor, device) -> Tensor:
    """Coefs of deg-`CHEB_DEGREE` Chebyshev expansion of λ⁻¹ᐟ² on [lam_min, lam_max]
    via Gauss-Chebyshev quadrature on 2(k+1) nodes — exact through degree 2k+1.

    Accepts `lam_min`, `lam_max` as 0-dim tensors (no CPU sync). Returns the
    coefficient tensor (also on `device`)."""
    n_nodes = 2 * (CHEB_DEGREE + 1)
    theta = (torch.arange(n_nodes, device=device, dtype=torch.float32) + 0.5) * (math.pi / n_nodes)
    lam = 0.5 * ((lam_max - lam_min) * torch.cos(theta) + (lam_max + lam_min))
    f = lam.pow(-0.5)
    n = torch.arange(CHEB_DEGREE + 1, device=device, dtype=torch.float32).unsqueeze(1)
    return (2 / n_nodes) * (f * torch.cos(n * theta)).sum(dim=1)


@torch.compile(fullgraph=True, dynamic=True)
def _msqrt_apply(M_hat_bf: Tensor, g: Tensor, coefs: Tensor) -> Tensor:
    """g · M⁻¹ᐟ² via Chebyshev polynomial in M_hat (spectrum rescaled to [-1, 1]).
    bf16 inner GEMM (tensor cores); fp32 3-term recurrence cancellation."""
    prev = g.float()
    curr = (g.bfloat16() @ M_hat_bf).float()
    y = (coefs[0] / 2) * prev + coefs[1] * curr
    for n in range(2, coefs.numel()):
        nxt = 2 * (curr.bfloat16() @ M_hat_bf).float() - prev
        y = y + coefs[n] * nxt
        prev, curr = curr, nxt
    return y.to(g.dtype)


def _prepare_msqrt(G_a: Tensor, M: Tensor, eps_M_rel: float,
                   ridge_floor: float = 1e-6) -> tuple[Tensor, Tensor, Tensor]:
    """Build M_hat = M with spectrum rescaled to [-1, 1]. M ← (G_a ⊙ M) + ridge·I,
    mutating ``M`` in place — the caller's reference becomes the rescaled matrix.

    Ridge is RELATIVE: `eps_M_rel · tr(M)/R` plus a hard floor `ridge_floor`
    (else Chebyshev approximates λ⁻¹ᐟ² near zero and blows up under sparse
    or tiny factors). Returns `(M_hat_bf, lam_max, ridge)` — both `lam_max`
    and `ridge` are 0-dim GPU tensors (no CPU sync).

    In-place on ``M`` avoids a redundant ``(R, R)`` fp32 allocation (~1 GB at
    R=16k); call sites pass the freshly-computed ``G_other`` and don't reuse it.
    """
    M.mul_(G_a)                                                                # M ← G_a ⊙ M, in-place
    ridge = (eps_M_rel * M.diagonal().mean()).clamp_min(ridge_floor)           # 0-dim tensor with floor
    M.diagonal().add_(ridge)
    lam_max = _lambda_max(M) * LAM_MAX_SAFETY                                  # 0-dim tensor
    scale = lam_max - ridge                                                    # 0-dim tensor
    M.mul_(2.0 / scale).diagonal().sub_((lam_max + ridge) / scale)
    return M.bfloat16(), lam_max, ridge


class CPAurora(Optimizer):
    """Aurora projection in the CP storage pullback metric on (L, R_W).

    ``L``, ``R_W`` are the bilinear factor parameters (both shape ``(R, d_m)``).
    ``context`` is the composition.weight parameter (shape ``(d_ℓ, R)``) — read
    fresh each step for its Gram ``CᵀC`` but NOT updated here (route C through
    a separate :class:`bae.aurora.Aurora` instance in the train loop).

    Args:
        L: the bilinear-left factor (a registered Parameter).
        R_W: the bilinear-right factor (a registered Parameter).
        c_module: the composition module (typically ``ae.composition``). Its
            ``.weight`` accessor is read each step for the Gram ``CᵀC`` — and
            this MUST be the parametrize-aware masked accessor, not a captured
            tensor reference, to avoid phantom-mass corruption from Aurora's
            dense polar updates on the underlying parameter (see ``_c_masked``).
        lr: learning rate (matches Aurora's typical value).
        weight_decay: decoupled WD on (L, R_W). **Default 0** — factorwise WD
            on CP storage is not gauge-invariant; turn back on only after the
            atom-rebalance step is added (Phase 5e).
        momentum: SGD momentum coefficient (matches Aurora's `mu`).
        nesterov: Aurora-style Nesterov momentum (default True; vendored from
            tilde-research/aurora-release).
        eps_M_rel: relative ridge on each block metric:
            ``ridge = eps_M_rel · tr(M) / R``.
        pp_iterations: Aurora projection iterations (Tilde canonical: 2).
        pp_beta: Aurora EMA damping (Tilde canonical: 0.5).
    """

    def __init__(
        self, L: Tensor, R_W: Tensor, *, c_module: nn.Module,
        lr: float = 0.03, weight_decay: float = 0.0,
        momentum: float = 0.95, nesterov: bool = True,
        eps_M_rel: float = 1e-2,
        pp_iterations: int = PP_ITERATIONS, pp_beta: float = PP_BETA,
    ) -> None:
        assert L.ndim == 2
        assert R_W.ndim == 2
        R = L.size(0)
        assert R_W.size(0) == R, f"L, R_W rank mismatch: L={tuple(L.size())}, R_W={tuple(R_W.size())}"
        assert c_module.weight.size(1) == R, f"c_module (C) rank mismatch: {tuple(c_module.weight.size())}, R={R}"

        super().__init__([L, R_W], {
            "lr": lr, "weight_decay": weight_decay, "momentum": momentum,
            "nesterov": nesterov, "eps_M_rel": eps_M_rel,
            "pp_iterations": pp_iterations, "pp_beta": pp_beta,
        })
        self.c_module = c_module                                               # masked read via .weight each step

    @torch.no_grad()
    def step(self):                                                            # type: ignore[override]
        for group in self.param_groups:
            params = group["params"]
            lr, wd = group["lr"], group["weight_decay"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            eps_rel = group["eps_M_rel"]
            pp_iters, pp_beta = group["pp_iterations"], group["pp_beta"]
            L_p, R_p = params

            # CPAurora requires gradients on BOTH factors (it preconditions them jointly).
            if L_p.grad is None or R_p.grad is None:
                raise RuntimeError(
                    "CPAurora requires gradients on both (L, R_W). "
                    f"Got L.grad={L_p.grad is not None}, R_W.grad={R_p.grad is not None}."
                )

            # Momentum (vendored verbatim from bae.aurora.aurora lines 77-80).
            # IMPORTANT: don't use `setdefault(... torch.zeros_like(p))` — the second
            # arg is evaluated EVERY call, allocating an (R, d_m) zero tensor each step
            # even when "buf" is already cached. The check-and-create pattern below
            # only allocates on the first step.
            updates = []
            for p in params:
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                buf = state["buf"]
                buf.lerp_(p.grad, 1 - mu)                                      # in-place EMA
                update = p.grad.lerp(buf, mu) if nesterov else buf.clone()
                updates.append(update)

            # Context Gram (needed for both factor updates). Read MASKED C via
            # the parametrize-aware accessor — using the bare parameter accumulates
            # Aurora's polar-update phantom mass at masked positions and silently
            # corrupts the M-metric (see _c_masked).
            # NOTE: bf16 input @ bf16 input → fp32 accumulator on Tensor Cores, but the
            # result we cast back via `.float()` carries bf16 input precision (~2⁻⁸).
            # Not a true fp32 Gram; adequate for the Chebyshev approximation slack.
            ctx_bf = _c_masked(self.c_module).bfloat16()
            G_C = (ctx_bf.T @ ctx_bf).float()                                  # (R, R), 1 GB at R=16k

            # Compute per-factor Grams ONE AT A TIME to keep memory peak low.
            # We want batch semantics (both updates use the pre-step factor values),
            # so save bf16 copies of L, R_W before either is updated; recompute the
            # fp32 Gram from the cached bf16 inside each iteration.
            L_bf_pre = L_p.bfloat16()                                          # ~30 MB at R=16k
            R_bf_pre = R_p.bfloat16()
            # Iteration: (L, upd_L, R_bf_pre) then (R_W, upd_R, L_bf_pre).
            for p, upd, other_bf in zip(params, updates, [R_bf_pre, L_bf_pre], strict=True):
                # G_other is fresh and not reused — _prepare_msqrt mutates it in place
                # into M_hat (saves 1 GB at R=16k).
                G_other = (other_bf @ other_bf.T).float()                      # 1 GB; peak = G_C + G_other = 2 GB
                M_hat_bf, lam_max, ridge = _prepare_msqrt(G_C, G_other, eps_rel)
                del G_other                                                    # alias of M_hat's fp32 storage; free
                coefs = _chebyshev_coefs(ridge, lam_max, M_hat_bf.device)

                # Sandwich: Y = H⁻¹ᐟ² · upd; U = AuroraProject(Y); ΔX = H⁻¹ᐟ² · U.
                # Rank axis is 0 for both L, R_W; transpose to put rank last,
                # apply M⁻¹ᐟ² on the trailing axis, Aurora-project, M⁻¹ᐟ² again,
                # transpose back.
                g = upd.T.contiguous()                                         # (d_m, R) — rank last
                Y = _msqrt_apply(M_hat_bf, g, coefs)                           # whiten
                U = aurora_project(Y, pp_iters, pp_beta, EPS).to(g.dtype)      # row-uniform polar
                direction = _msqrt_apply(M_hat_bf, U, coefs).T.contiguous()    # unwhiten, untranspose

                # Muon-convention spectral aspect-ratio scaling. Direction has
                # shape (R, d_m); for tall factors R > d_m, scale by √(R/d_m).
                # This matches what Aurora's outer wrapper does on (R, d_m) inputs
                # (aurora.py line 103-104). Without this, the step is √(R/d_m)
                # too small for tall factors — at R=16k, d_m=1024, that's 4×.
                direction *= max(1.0, direction.size(-2) / direction.size(-1)) ** 0.5

                # Decoupled weight decay + descent step. One minus on the update line.
                p.mul_(1 - lr * wd).add_(direction, alpha=-lr)


class CPAuroraDiagonal(Optimizer):
    """Diagonal-only CP-Aurora. Drops the off-diagonal Khatri-Rao rotation, keeps
    only the per-atom gauge correction:

        diag(H_L)_a = ‖C_·a‖² ‖R_a‖²     ⇒   s_L,a := √(diag(H_L)_a + ridge)
        Y_L = upd_L / s_L                (per-row scale on rank axis)
        U_L = AuroraProject(Y_L)
        ΔL  = U_L / s_L

    Same gauge-equivariance as exact CPAurora (verified: under
    (L, R, C) → (γL, γR, C/γ²), both diag(H_L)⁻¹ᐟ² and full H_L⁻¹ᐟ² scale by γ).
    No Chebyshev, no power iteration, no R×R GEMMs — runs at Aurora wall-clock.

    **Ridge** is critical, not optional. Without it, atoms whose composition
    column shrinks during sparsifier anneal have ‖C_·a‖ → 0; an individual
    clamp on the norms (the reviewer's eps=1e-8) still lets the product reach
    ~1e-9, and `direction = U / scale` blows up to ~1e9 per element — first
    seen at step ~600 of Composite-α=0.3 as a runaway weight_norm. The
    relative-ridge fix matches what dense CPAurora does on its R×R block:
    `ridge = eps_M_rel · mean(diag(H))`, with a hard floor.

    Ablation harness: tests whether the dense off-diagonal coupling
    (⟨C_·a, C_·b⟩ ⟨R_a, R_b⟩) carries the empirical gain over Aurora, or whether
    the per-atom scale alone suffices.
    """

    def __init__(
        self, L: Tensor, R_W: Tensor, *, c_module: nn.Module,
        lr: float = 0.03, weight_decay: float = 0.0,
        momentum: float = 0.95, nesterov: bool = True,
        eps_M_rel: float = 1e-2,
        pp_iterations: int = PP_ITERATIONS, pp_beta: float = PP_BETA,
    ) -> None:
        assert L.ndim == 2
        assert R_W.ndim == 2
        R = L.size(0)
        assert R_W.size(0) == R
        assert c_module.weight.size(1) == R

        super().__init__([L, R_W], {
            "lr": lr, "weight_decay": weight_decay, "momentum": momentum,
            "nesterov": nesterov, "eps_M_rel": eps_M_rel,
            "pp_iterations": pp_iterations, "pp_beta": pp_beta,
        })
        self.c_module = c_module

    @torch.no_grad()
    def step(self):                                                            # type: ignore[override]
        for group in self.param_groups:
            params = group["params"]
            lr, wd = group["lr"], group["weight_decay"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            eps_rel = group["eps_M_rel"]
            pp_iters, pp_beta = group["pp_iterations"], group["pp_beta"]
            L_p, R_p = params

            if L_p.grad is None or R_p.grad is None:
                raise RuntimeError(
                    "CPAuroraDiagonal requires gradients on both (L, R_W). "
                    f"Got L.grad={L_p.grad is not None}, R_W.grad={R_p.grad is not None}."
                )

            updates = []
            for p in params:
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                buf = state["buf"]
                buf.lerp_(p.grad, 1 - mu)
                update = p.grad.lerp(buf, mu) if nesterov else buf.clone()
                updates.append(update)

            # Diagonal H blocks. Rank axis is columns for C, rows for L, R_W.
            c_sq = _c_masked(self.c_module).float().pow(2).sum(dim=0)            # (R,) — ‖C_·a‖² (masked)
            l_sq = L_p.float().pow(2).sum(dim=1)
            r_sq = R_p.float().pow(2).sum(dim=1)

            # Ridge each diagonal separately (matches dense CPAurora's per-factor
            # `eps_M_rel · tr(M)/R` recipe). Hard floor at 1e-6 prevents
            # `1/√ridge` from exploding when most atoms have collapsed.
            diag_H_L = c_sq * r_sq                                              # ‖C‖²‖R‖²
            diag_H_R = c_sq * l_sq
            ridge_L = (eps_rel * diag_H_L.mean()).clamp_min(1e-6)
            ridge_R = (eps_rel * diag_H_R.mean()).clamp_min(1e-6)

            scale_L = (diag_H_L + ridge_L).sqrt().unsqueeze(1)                  # (R, 1)
            scale_R = (diag_H_R + ridge_R).sqrt().unsqueeze(1)

            for p, upd, scale in zip(params, updates, [scale_L, scale_R], strict=True):
                Y = upd.float() / scale
                U = aurora_project(Y, pp_iters, pp_beta, EPS).to(upd.dtype)
                direction = U / scale.to(U.dtype)
                direction *= max(1.0, direction.size(-2) / direction.size(-1)) ** 0.5
                p.mul_(1 - lr * wd).add_(direction, alpha=-lr)


class CPAuroraSym(Optimizer):
    """Symmetric (quadratic-form) CP-Aurora.

    The activation `xᵀ W_i x` sees only `sym(W_i)`. The Frobenius pullback of
    `sym(W)` to each factor gives the *quadratic-form* metric, which differs
    from the storage metric (CPAurora) by an extra data-axis coupling. From
    verify_cp_aurora_sym.py (fp64 against autograd, residual < 2e-16):

        H_C^sym  =  ½ [(LLᵀ) ⊙ (RRᵀ) + (LRᵀ) ⊙ (RLᵀ)]                            (R × R)

        H_L^sym(δL)  =  ½ [ H_L^storage · δL  +  ((CᵀC) ⊙ (R · δLᵀ)) · R ]      (R·d_m operator)

        H_R^sym(δR)  =  ½ [ H_R^storage · δR  +  ((CᵀC) ⊙ (L · δRᵀ)) · L ]

    H_L^sym / H_R^sym are NOT R×R matrices — the symmetrization couples data
    indices, so there's no separable block-diagonal R×R form to precompute.
    We instead apply M⁻¹ᐟ² *matvec-based*: Chebyshev recurrence on `M_hat`
    where each matvec is `½(H_storage @ dL + (G_C ⊙ (R dLᵀ)) R) + ridge·dL`.

    **λ_max bound, cheap.** Since `sym` is a Frobenius projection,
    `H^sym ⪯ H^storage` in PSD order. So we run power iteration on the
    R×R storage matrix (cheap: 16 R-vector matvecs) and use that as an
    upper bound; the Chebyshev approximation is over [ridge, λ_max(storage)]
    which strictly contains [ridge, λ_max(sym)]. Some slack in the Cheb
    approximation, but no instability — and 30× fewer expensive matvecs
    than running power iter on the full sym operator.

    **Cost.** Each Chebyshev step is one M_sym matvec ≈ 3 GEMMs of shape
    (R, R) @ (R, d_m). Storage CPAurora is 1 GEMM of the same shape per
    Chebyshev step (after one-time R×R precompute). So per-factor work is
    ~3× storage, ~6× Aurora. Total step ≈ 150 ms at R=16k.

    **Same kwargs as CPAurora** — drop-in replacement.
    """

    def __init__(
        self, L: Tensor, R_W: Tensor, *, c_module: nn.Module,
        lr: float = 0.03, weight_decay: float = 0.0,
        momentum: float = 0.95, nesterov: bool = True,
        eps_M_rel: float = 1e-2,
        pp_iterations: int = PP_ITERATIONS, pp_beta: float = PP_BETA,
    ) -> None:
        assert L.ndim == 2
        assert R_W.ndim == 2
        R = L.size(0)
        assert R_W.size(0) == R
        assert c_module.weight.size(1) == R

        super().__init__([L, R_W], {
            "lr": lr, "weight_decay": weight_decay, "momentum": momentum,
            "nesterov": nesterov, "eps_M_rel": eps_M_rel,
            "pp_iterations": pp_iterations, "pp_beta": pp_beta,
        })
        self.c_module = c_module

    @torch.no_grad()
    def step(self):                                                            # type: ignore[override]
        for group in self.param_groups:
            params = group["params"]
            lr, wd = group["lr"], group["weight_decay"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            eps_rel = group["eps_M_rel"]
            pp_iters, pp_beta = group["pp_iterations"], group["pp_beta"]
            L_p, R_p = params

            if L_p.grad is None or R_p.grad is None:
                raise RuntimeError(
                    "CPAuroraSym requires gradients on both (L, R_W). "
                    f"Got L.grad={L_p.grad is not None}, R_W.grad={R_p.grad is not None}."
                )

            updates = []
            for p in params:
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                buf = state["buf"]
                buf.lerp_(p.grad, 1 - mu)
                update = p.grad.lerp(buf, mu) if nesterov else buf.clone()
                updates.append(update)

            # Read context Gram once (used by both L and R updates). Masked C
            # via parametrize-aware accessor; see _c_masked docstring.
            C_bf = _c_masked(self.c_module).bfloat16()
            G_C_bf = (C_bf.T @ C_bf)                                            # (R, R) bf16

            # bf16 copies of L, R_W at the pre-step values — batch semantics.
            L_bf_pre = L_p.bfloat16()
            R_bf_pre = R_p.bfloat16()

            # Iteration: (L_p, upd_L, R_bf_pre) then (R_p, upd_R, L_bf_pre).
            # For factor L, the matvec uses the OTHER factor (R_W); the "other_bf"
            # plays the role of R in the data-coupling term `(G_C ⊙ (other δLᵀ)) other`.
            for p, upd, other_bf in zip(params, updates, [R_bf_pre, L_bf_pre], strict=True):
                G_other_bf = (other_bf @ other_bf.T)                            # (R, R) bf16
                H_storage_bf = G_C_bf * G_other_bf                              # (R, R) bf16

                # λ_max(H_sym) ≤ λ_max(H_storage). Power iter on the R×R storage matrix.
                ridge = (eps_rel * H_storage_bf.float().diagonal().mean()).clamp_min(1e-6)
                H_storage_ridged_bf = H_storage_bf.clone()
                H_storage_ridged_bf.diagonal().add_(ridge.bfloat16())
                lam_max = _lambda_max(H_storage_ridged_bf.float()) * LAM_MAX_SAFETY
                scale = lam_max - ridge
                # shift = (lam_max + ridge) / scale  — scalar, scales identity in M_hat
                shift = (lam_max + ridge) / scale
                inv_scale_2 = 2.0 / scale                                       # M_hat = (2/scale)(M - mid)
                coefs = _chebyshev_coefs(ridge, lam_max, G_C_bf.device)

                # Sandwich: Y = H_sym⁻¹ᐟ² · upd; U = AuroraProject(Y); ΔX = H_sym⁻¹ᐟ² · U.
                # Rank axis is 0 for both factors; matvec acts on shape (R, d_m) tensors directly.
                Y = _msqrt_apply_sym(upd, H_storage_ridged_bf, G_C_bf, other_bf,
                                     coefs, inv_scale_2, shift)
                U = aurora_project(Y, pp_iters, pp_beta, EPS).to(upd.dtype)
                direction = _msqrt_apply_sym(U, H_storage_ridged_bf, G_C_bf, other_bf,
                                             coefs, inv_scale_2, shift)

                direction *= max(1.0, direction.size(-2) / direction.size(-1)) ** 0.5
                p.mul_(1 - lr * wd).add_(direction, alpha=-lr)


def _matvec_sym(dL_bf: Tensor, H_storage_ridged_bf: Tensor, G_C_bf: Tensor,
                other_bf: Tensor, inv_scale_2: Tensor, shift: Tensor) -> Tensor:
    """One matvec of `M_hat = (2/scale)(M_sym + ridge·I) - shift·I` on δL ∈ ℝ^{R×d_m}.

    M_sym(δL) = ½[H_storage_ridged · δL  +  (G_C ⊙ (other · δLᵀ)) · other].
    Pure bf16 GEMMs (Tensor Cores); fp32 accumulation handled by the outer Chebyshev
    recurrence. Returns bf16."""
    p1 = H_storage_ridged_bf @ dL_bf                                            # (R, d_m)
    p2 = (G_C_bf * (other_bf @ dL_bf.T)) @ other_bf                             # (R, d_m)
    M_sym_dL = 0.5 * (p1 + p2)                                                  # ridge folded into H_storage_ridged
    return inv_scale_2 * M_sym_dL - shift * dL_bf


def _msqrt_apply_sym(g: Tensor, H_storage_ridged_bf: Tensor, G_C_bf: Tensor,
                     other_bf: Tensor, coefs: Tensor,
                     inv_scale_2: Tensor, shift: Tensor) -> Tensor:
    """g · M_sym⁻¹ᐟ² via Chebyshev polynomial in M_hat. Matvec-based (no precomputed
    R×R matrix to invert); fp32 recurrence to avoid cancellation slack."""
    g_bf = g.bfloat16()
    prev = g.float()
    curr = _matvec_sym(g_bf, H_storage_ridged_bf, G_C_bf, other_bf, inv_scale_2, shift).float()
    y = (coefs[0] / 2) * prev + coefs[1] * curr
    for n in range(2, coefs.numel()):
        nxt = 2 * _matvec_sym(curr.bfloat16(), H_storage_ridged_bf, G_C_bf, other_bf,
                              inv_scale_2, shift).float() - prev
        y = y + coefs[n] * nxt
        prev, curr = curr, nxt
    return y.to(g.dtype)


class CPMuon(Optimizer):
    """Plain Muon polar step in the CP storage pullback metric, with per-step
    gauge canonicalisation. The pullback metric is the same as :class:`CPAurora`
    (verified fp64 in workspace/transient/verify_cp_muon.py):

        H_L = (CᵀC) ⊙ (R_W R_Wᵀ)
        H_R = (CᵀC) ⊙ (L Lᵀ)

    Per step on each factor X ∈ {L, R_W}:

        Y_X  = H_X⁻¹ᐟ² · upd_X         (Chebyshev whiten on rank axis)
        U_X  = polar(Y_X)              (plain Newton-Schulz; no row-uniformisation)
        ΔX   = H_X⁻¹ᐟ² · U_X
        p   ← (1 − η·wd) · p  −  η · ΔX

    Then **gauge canonicalisation** (exact reparameterisation — represented
    dictionary `W = Σ_a C_·a · l_a r_aᵀ` unchanged):

        ‖l_a‖, ‖r_a‖  →  1
        C_·a          →  C_·a · ‖l_a‖_old · ‖r_a‖_old

    Momentum buffers transform the same way as parameters:

        buf_L_a /= ‖l_a‖_old   then radial component projected onto unit-row tangent
        buf_R_a /= ‖r_a‖_old   then radial component projected onto unit-row tangent
        c_optimizer.state[C]["momentum_buffer"]_·a  *=  ‖l_a‖ · ‖r_a‖

    The C optimizer (Aurora on C) is passed at construction so CPMuon can
    transform its momentum buffer. The training loop just calls `.step()`
    on both optimizers; gauge canonicalisation is internal.

    **Aurora is redundant on (L, R) once gauge is fixed.** Aurora's row-uniform
    polar pushes towards uniform per-atom step magnitude; the gauge constraint
    `‖l_a‖ = ‖r_a‖ = 1` is the exact statement of that invariant. Plain
    `polar` in the M-metric, followed by exact rebalance, is the clean
    formulation. C remains on Aurora (no analogous gauge on the d_ℓ axis).

    Constraint: **`cpmuon.step()` must be called AFTER `aurora_on_C.step()`
    in the training loop** — the rebalance acts on the post-step C, and we
    can transform Aurora's already-updated momentum buffer to the new gauge.

    Args:
        L: bilinear-left factor (R, d_m).
        R_W: bilinear-right factor (R, d_m).
        context: composition.weight (d_ℓ, R). Not stepped by CPMuon — its
            updates come from c_optimizer; CPMuon rescales it in the gauge fix.
        c_optimizer: the Aurora optimizer on `context`. Its momentum buffer
            for `context` is transformed alongside CPMuon's own buffers.
        lr / weight_decay / momentum / nesterov: standard.
        eps_M_rel: relative ridge `eps_M_rel · tr(M)/R` on each (R, R) block.
    """

    def __init__(
        self, L: Tensor, R_W: Tensor, *, c_module: nn.Module, c_optimizer: Optimizer,
        lr: float = 0.03, weight_decay: float = 0.0,
        momentum: float = 0.95, nesterov: bool = True,
        eps_M_rel: float = 1e-2,
    ) -> None:
        assert L.ndim == 2
        assert R_W.ndim == 2
        R = L.size(0)
        assert R_W.size(0) == R
        assert c_module.weight.size(1) == R

        super().__init__([L, R_W], {
            "lr": lr, "weight_decay": weight_decay, "momentum": momentum,
            "nesterov": nesterov, "eps_M_rel": eps_M_rel,
        })
        self.c_module = c_module
        self.c_optimizer = c_optimizer

    @torch.no_grad()
    def step(self):                                                            # type: ignore[override]
        for group in self.param_groups:
            params = group["params"]
            lr, wd = group["lr"], group["weight_decay"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            eps_rel = group["eps_M_rel"]
            L_p, R_p = params

            if L_p.grad is None or R_p.grad is None:
                raise RuntimeError(
                    "CPMuon requires gradients on both (L, R_W). "
                    f"Got L.grad={L_p.grad is not None}, R_W.grad={R_p.grad is not None}."
                )

            updates = []
            for p in params:
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                buf = state["buf"]
                buf.lerp_(p.grad, 1 - mu)
                update = p.grad.lerp(buf, mu) if nesterov else buf.clone()
                updates.append(update)

            # M-metric sandwich. CRITICAL: read MASKED C, not the underlying
            # parameter — Aurora's polar updates accumulate dense phantom mass
            # at masked positions of `original`, which corrupts CᵀC and the
            # M-metric. The gauge fix (‖l_a‖=‖r_a‖=1) makes H_L ≈ G_C alone,
            # so the corruption is fully exposed. See _c_masked.
            ctx_bf = _c_masked(self.c_module).bfloat16()
            G_C = (ctx_bf.T @ ctx_bf).float()
            L_bf_pre = L_p.bfloat16()
            R_bf_pre = R_p.bfloat16()
            for p, upd, other_bf in zip(params, updates, [R_bf_pre, L_bf_pre], strict=True):
                G_other = (other_bf @ other_bf.T).float()
                M_hat_bf, lam_max, ridge = _prepare_msqrt(G_C, G_other, eps_rel)
                del G_other
                coefs = _chebyshev_coefs(ridge, lam_max, M_hat_bf.device)

                g = upd.T.contiguous()                                          # (d_m, R) — rank last
                Y = _msqrt_apply(M_hat_bf, g, coefs)
                U = polar(Y).to(g.dtype)                                        # plain polar; no row-uniformisation
                direction = _msqrt_apply(M_hat_bf, U, coefs).T.contiguous()

                direction *= max(1.0, direction.size(-2) / direction.size(-1)) ** 0.5
                p.mul_(1 - lr * wd).add_(direction, alpha=-lr)

            # Gauge canonicalisation (after both factors stepped).
            self._rebalance(L_p, R_p)

    @torch.no_grad()
    def _rebalance(self, L_p: Tensor, R_p: Tensor) -> None:
        """Set ‖l_a‖ = ‖r_a‖ = 1; absorb the scale into C_·a. Transform own
        momentum buffers and Aurora-on-C's momentum_buffer to the new gauge.

        Caller must ensure both optimizers have completed their step at the
        original gauge before calling — otherwise grad and parameter are at
        different gauges. The training loop orders aurora-on-C.step() BEFORE
        cpmuon.step(), and this rebalance is the last operation in
        cpmuon.step().
        """
        lnorm = L_p.norm(dim=1).clamp_min(EPS)                                  # (R,)
        rnorm = R_p.norm(dim=1).clamp_min(EPS)
        c_scale = (lnorm * rnorm).unsqueeze(0)                                  # (1, R) — broadcasts over d_ℓ
        L_p.div_(lnorm.unsqueeze(1))
        R_p.div_(rnorm.unsqueeze(1))
        # Mutate the underlying parameter (resolves to `original` when parametrized).
        # Phantom mass at masked positions is rescaled too — harmless: mask zeros it
        # on forward, and downstream M-metric reads go through `_c_masked`.
        c_param = _c_param(self.c_module)
        c_param.mul_(c_scale)
        for p, n in ((L_p, lnorm), (R_p, rnorm)):
            buf = self.state[p].get("buf")
            if buf is not None:
                buf.div_(n.unsqueeze(1))
                # Strip radial component on the new unit-row tangent space — the
                # "grow this atom" signal is carried by C's gradient, not L's buf;
                # the radial residual would just be erased by the next rebalance.
                buf.sub_((buf * p).sum(dim=1, keepdim=True) * p)
        c_state = self.c_optimizer.state.get(c_param, {})
        c_buf = c_state.get("momentum_buffer")
        if c_buf is not None:
            c_buf.mul_(c_scale)
