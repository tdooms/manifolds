"""Composite bilinear AE — bilinear hidden ``f = (Lx)·(Rx)``, latents ``h = Cf``.

Reconstruction is ``recon = Σ_k h_k B_k`` with ``B_k = Σ_j C[k,j] · l_j r_jᵀ``; the squared
norm collapses to ``hᵀKh`` for the latent Gram ``K = C·((LLᵀ) ⊙ (RRᵀ))·Cᵀ``. We never
materialise ``K`` — the bilinear form is evaluated tile-by-tile on ``g = h @ C`` via
the shared :func:`bae.primitive.tile_recon_sq` primitive.

Sibling of :class:`Primitive` (not a subclass — they need different ``L`` / ``R`` widths,
and the only honest way to share is to repeat 4 lines of obvious init). The shared
math is :func:`tile_recon_sq`; the shared structure is the cross + target arithmetic.

``Quadratic`` is a Composite subclass with ``sparsify -> []`` — same architecture, dense
``C`` kept throughout training.

``SymmetricComposite`` adds a diagnostic over ``Composite``: the parent trains on
the symmetric quotient by default (the only subspace the bilinear encoder can
represent), and this subclass additionally logs the removed antisymmetric energy
``storage - sym`` for monitoring. Same encoder, parameter storage, and recon
target as the parent.

``SymmetricCenteredComposite`` keeps the symmetric quotient but trains on
batch-centered product-space residuals ``xxᵀ - mean(xxᵀ)``.

``TracelessSymmetricComposite`` also removes the trace direction appropriate for
unit-normalised product targets, training residuals ``xxᵀ - I/d`` in
``Sym^0_d``.
"""
from itertools import combinations_with_replacement

import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize

from bae.base import Autoencoder, density
from bae.primitive import tile_recon_sq, tile_recon_sq_sym_parts, tile_recon_sq_tr0_parts


@torch.no_grad()
def unit_norm_tight_frame_(W: Tensor, eps: float = 1e-8) -> None:
    """In-place UNTF init for a tall (R ≥ d) factor. After:

        Wᵀ W ≈ (R/d) · I_d        (column-Gram, approximate)
        ‖W_a‖ = 1                  (every row unit-norm, exact)

    Closed-form, no data, ~ms-scale cost. The CP atoms `l_a r_aᵀ` start at
    Frobenius norm 1, so the represented dictionary is at the natural scale
    immediately; the optimizer doesn't spend early steps growing atoms. The
    Wᵀ W ≈ (R/d)·I is approximate because the final row-normalization slightly
    perturbs the column Gram set by `orthogonal_`, but the deviation is small
    at typical shapes (R ≫ d) and the row-norm constraint is what the
    downstream pullback metric most cares about.
    """
    R, d = W.shape
    nn.init.orthogonal_(W)                                                       # Wᵀ W = I_d (columns orthonormal)
    W.mul_((R / d) ** 0.5)                                                       # ‖rows‖² ≈ 1 on average
    W.div_(W.norm(dim=1, keepdim=True).clamp_min(eps))                           # ‖rows‖ = 1 exactly


@torch.no_grad()
def balance_cp_gauge_(left: Tensor, right: Tensor, composition: Tensor,
                      eps: float = 1e-8) -> dict[str, float]:
    """One-shot minimum-norm gauge for CP storage.

    The Composite representation is invariant under per-atom rescaling

        L_a -> p_a L_a,  R_a -> q_a R_a,  C_:a -> C_:a / (p_a q_a).

    For fixed represented bilinear forms, minimising the storage norm
    ``||L_a||² + ||R_a||² + ||C_:a||²`` sets the three norms equal to their
    geometric mean. This is only an initialization coordinate choice: it does
    not constrain training and preserves gauge-invariant sparsifier scores.
    """
    l_norm = left.float().norm(dim=1).clamp_min(eps)
    r_norm = right.float().norm(dim=1).clamp_min(eps)
    c_norm = composition.float().norm(dim=0).clamp_min(eps)
    target = (l_norm * r_norm * c_norm).pow(1.0 / 3.0)

    l_scale = target / l_norm
    r_scale = target / r_norm
    c_scale = target / c_norm

    left.mul_(l_scale[:, None].to(dtype=left.dtype, device=left.device))
    right.mul_(r_scale[:, None].to(dtype=right.dtype, device=right.device))
    composition.mul_(c_scale[None, :].to(dtype=composition.dtype, device=composition.device))

    return {
        "cp_gauge_target_norm_mean": target.mean().item(),
        "cp_gauge_l_scale_mean": l_scale.mean().item(),
        "cp_gauge_r_scale_mean": r_scale.mean().item(),
        "cp_gauge_c_scale_mean": c_scale.mean().item(),
        "cp_gauge_l_scale_min": l_scale.min().item(),
        "cp_gauge_l_scale_max": l_scale.max().item(),
        "cp_gauge_c_scale_min": c_scale.min().item(),
        "cp_gauge_c_scale_max": c_scale.max().item(),
    }


class Composite(Autoencoder, kind="composite"):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.tile_pairs = list(combinations_with_replacement(range(config.tiles), 2))
        self.left = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.right = nn.Linear(config.d_model, config.d_hidden, bias=False)
        self.composition = nn.Linear(config.d_hidden, config.d_latent, bias=False)
        # UNTF init for L, R: unit-norm rows ⇒ CP atom dyads start at Frobenius
        # norm 1, not (d_m/R) ≈ 0.06. Composition stays orthogonal — its row
        # norms carry meaningful atom strength and shouldn't be normalized.
        unit_norm_tight_frame_(self.left.weight.data)
        unit_norm_tight_frame_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.composition.weight.data)

    @property
    def sparsify(self):
        return [(self.composition, self.importance)]

    def importance(self, w: Tensor) -> Tensor:
        """Per-entry importance of the composition matrix: ``|C[k,j]| · ‖L_j‖ · ‖R_j‖``.
        Gauge-invariant — rescaling ``(L_j, R_j) → (s·L_j, R_j/s)`` leaves the score
        unchanged. The :class:`Sparsifier` keeps the top-K entries by this score."""
        scale = self.left.weight.norm(dim=1) * self.right.weight.norm(dim=1)
        return w.abs() * scale[None, :].to(w.dtype)

    def encode(self, x):
        return self.composition(self.left(x) * self.right(x))

    def reconstruction(self, latent, x):
        """``(recon_sq, cross, target)``. Projects ``latent`` through ``Cᵀ`` to get the
        bilinear-hidden ``g``, then the tile-pair sum. bf16 autocast on the matmul block;
        recon_sq returned in fp32 for the loss arithmetic upstream."""
        tiles = self.config.tiles
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = (latent @ self.composition.weight).view(*latent.shape[:-1], tiles, -1)
            L = self.left.weight.view(tiles, -1, self.config.d_model)
            R = self.right.weight.view(tiles, -1, self.config.d_model)
            recon_sq = tile_recon_sq(g, L, R, self.tile_pairs)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()                                # ‖xxᵀ‖² = ‖x‖⁴
        return recon_sq.float(), cross, target


class Quadratic(Composite, kind="quadratic"):
    """Composite kept dense — same bilinear architecture and forward; no Sparsifier
    targets registered, so ``C`` stays full throughout training."""

    @property
    def sparsify(self):
        return []


class SymmetricComposite(Composite, kind="symcomposite"):
    """Composite trained in the symmetric quadratic quotient.

    The encoder is unchanged: ``(l_jᵀx)(r_jᵀx)`` only depends on the symmetric
    part of ``l_j r_jᵀ``. The decoder/loss therefore use
    ``sym(l_j r_jᵀ)`` as the actual atom, removing the positive antisymmetric
    storage penalty present in :class:`Composite`.
    """

    def importance(self, w: Tensor) -> Tensor:
        """Gauge-invariant per-entry score in the symmetric quotient.

        ``|C[k,j]| · ‖sym(l_j r_jᵀ)‖_F`` is the exact one-coefficient perturbation
        norm of latent ``k``'s represented symmetric form.
        """
        left = self.left.weight.float()
        right = self.right.weight.float()
        l2 = left.square().sum(dim=1)
        r2 = right.square().sum(dim=1)
        dot = (left * right).sum(dim=1)
        atom_norm = (0.5 * (l2 * r2 + dot.square())).clamp_min(1e-12).sqrt()
        return w.abs() * atom_norm[None, :].to(dtype=w.dtype, device=w.device)

    def reconstruction_parts(self, latent: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``(sym_recon_sq, storage_recon_sq, cross, target)``.

        ``storage_recon_sq - sym_recon_sq`` is exactly the removed
        antisymmetric output energy, up to numerical roundoff.
        """
        tiles = self.config.tiles
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = (latent @ self.composition.weight).view(*latent.shape[:-1], tiles, -1)
            L = self.left.weight.view(tiles, -1, self.config.d_model)
            R = self.right.weight.view(tiles, -1, self.config.d_model)
            sym_recon_sq, storage_recon_sq = tile_recon_sq_sym_parts(g, L, R, self.tile_pairs)
        cross = latent.square().sum(-1)
        target = x.square().sum(-1).square()
        return sym_recon_sq.float(), storage_recon_sq.float(), cross, target

    def reconstruction(self, latent: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        sym_recon_sq, _, cross, target = self.reconstruction_parts(latent, x)
        return sym_recon_sq, cross, target

    def loss_fn(self, x: Tensor):
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        latent = self.forward(x)
        recon_sq, storage_recon_sq, cross, target = self.reconstruction_parts(latent, x)
        mse = (recon_sq - 2 * cross + target).mean()
        d = density(latent - latent.mean(dim=0, keepdim=True), dim=0)
        reg = self.config.alpha * d.pow(2).mean()
        antisym = (storage_recon_sq - recon_sq).clamp_min(0).mean()
        return mse + reg, {"mse": mse, "density": d.mean(), "antisym_mse": antisym}

    @torch.no_grad()
    def solve_composition_scale_(self, x: Tensor, eps: float = 1e-12) -> dict[str, float]:
        """Exact global line search over ``C -> sqrt(s) C`` for the current batch.

        For fixed directions/support, ``T_hat`` scales as ``s T_hat`` while the
        density term is scale-invariant. The reconstruction minimizer is
        ``s* = E< T_hat, T > / E||T_hat||² = E||h||² / E||T_hat||²``.
        """
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        latent = self.forward(x)
        recon_sq, cross, _ = self.reconstruction(latent, x)
        a = recon_sq.float().mean()
        b = cross.float().mean()
        if a <= eps or not torch.isfinite(a) or not torch.isfinite(b):
            return {
                "c_scale_solve_s": 1.0,
                "c_scale_solve_factor": 1.0,
                "c_scale_solve_recon_sq": a.item(),
                "c_scale_solve_cross": b.item(),
            }

        s = (b / a).clamp_min(0)
        factor = s.sqrt()
        c_param = (
            self.composition.parametrizations.weight.original
            if parametrize.is_parametrized(self.composition, "weight")
            else self.composition.weight
        )
        c_param.mul_(factor.to(dtype=c_param.dtype, device=c_param.device))
        return {
            "c_scale_solve_s": s.item(),
            "c_scale_solve_factor": factor.item(),
            "c_scale_solve_recon_sq": a.item(),
            "c_scale_solve_cross": b.item(),
        }


class SymmetricCenteredComposite(SymmetricComposite, kind="symcentercomposite"):
    """Symmetric quotient trained on centered product-space residuals.

    For a training batch, the target is ``Y_n = x_n x_n^T - mu`` with
    ``mu = mean_n x_n x_n^T``. Encoder features are centered by the matching
    product-space mean, so ``h_k = <B_k, Y_n>`` and the tied cross term remains
    ``||h||²``. This removes the need for sparse latents to reconstruct the
    empirical product-space mean.
    """

    def hidden_features(self, x: Tensor) -> Tensor:
        f = self.left(x) * self.right(x)
        return f - f.mean(dim=0, keepdim=True)

    def encode(self, x: Tensor) -> Tensor:
        return self.composition(self.hidden_features(x))

    @staticmethod
    def centered_target(x: Tensor) -> tuple[Tensor, Tensor]:
        """Per-token ``||xx^T - mean(xx^T)||²`` and ``||mean(xx^T)||²``.

        The mean is over the current batch. ``x`` may be unnormalised; the
        formula reduces to average target ``1 - ||mu||²`` when rows are unit
        norm.
        """
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        n = xf.size(0)
        mu = xf.T @ xf / n
        mu_norm_sq = mu.square().sum()
        x_mu_x = (xf @ mu * xf).sum(dim=-1)
        target = xf.square().sum(dim=-1).square() - 2 * x_mu_x + mu_norm_sq
        return target, mu_norm_sq

    def reconstruction_parts(self, latent: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        sym_recon_sq, storage_recon_sq, cross, _ = super().reconstruction_parts(latent, x)
        target, _ = self.centered_target(x)
        return sym_recon_sq, storage_recon_sq, cross, target

    def loss_fn(self, x: Tensor):
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        latent = self.forward(x)
        recon_sq, storage_recon_sq, cross, target = self.reconstruction_parts(latent, x)
        mse = (recon_sq - 2 * cross + target).mean()
        d = density(latent - latent.mean(dim=0, keepdim=True), dim=0)
        reg = self.config.alpha * d.pow(2).mean()
        antisym = (storage_recon_sq - recon_sq).clamp_min(0).mean()
        _, mu_norm_sq = self.centered_target(x)
        return mse + reg, {
            "mse": mse,
            "density": d.mean(),
            "antisym_mse": antisym,
            "center_mu_norm_sq": mu_norm_sq,
        }


class TracelessSymmetricComposite(SymmetricComposite, kind="symtr0composite"):
    """Composite trained on the affine hull of unit rank-1 projectors.

    After the symmetric quotient, unit-normalised targets ``xx^T`` all satisfy
    ``tr(xx^T) = 1``. With the fixed baseline ``I/d``, the residual target
    ``xx^T - I/d`` is traceless. This model therefore uses traceless symmetric
    atoms ``P0 sym(l_j r_j^T)`` for both encoding and decoding.
    """

    def hidden_features(self, x: Tensor) -> Tensor:
        f = self.left(x) * self.right(x)
        trace = (self.left.weight * self.right.weight).sum(dim=1)
        x_norm_sq = x.square().sum(dim=-1, keepdim=True)
        return f - x_norm_sq * trace[None, :].to(dtype=f.dtype, device=f.device) / self.config.d_model

    def encode(self, x: Tensor) -> Tensor:
        return self.composition(self.hidden_features(x))

    def importance(self, w: Tensor) -> Tensor:
        """Gauge-invariant per-entry score in the traceless symmetric quotient."""
        left = self.left.weight.float()
        right = self.right.weight.float()
        l2 = left.square().sum(dim=1)
        r2 = right.square().sum(dim=1)
        tau = (left * right).sum(dim=1)
        d = float(self.config.d_model)
        atom_norm = (0.5 * l2 * r2 + (0.5 - 1.0 / d) * tau.square()).clamp_min(1e-12).sqrt()
        return w.abs() * atom_norm[None, :].to(dtype=w.dtype, device=w.device)

    def reconstruction_parts(self, latent: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """``(tr0_recon_sq, sym_recon_sq, storage_recon_sq, cross, target)``.

        ``sym_recon_sq - tr0_recon_sq`` is the removed trace energy, and
        ``storage_recon_sq - sym_recon_sq`` is the removed antisymmetric energy.
        """
        tiles = self.config.tiles
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = (latent @ self.composition.weight).view(*latent.shape[:-1], tiles, -1)
            L = self.left.weight.view(tiles, -1, self.config.d_model)
            R = self.right.weight.view(tiles, -1, self.config.d_model)
            tr0_recon_sq, sym_recon_sq, storage_recon_sq = tile_recon_sq_tr0_parts(
                g, L, R, self.tile_pairs, self.config.d_model,
            )
        cross = latent.square().sum(-1)
        x_norm_sq = x.square().sum(dim=-1)
        target = x_norm_sq.square() * (1.0 - 1.0 / self.config.d_model)
        return tr0_recon_sq.float(), sym_recon_sq.float(), storage_recon_sq.float(), cross, target

    def reconstruction(self, latent: Tensor, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        tr0_recon_sq, _, _, cross, target = self.reconstruction_parts(latent, x)
        return tr0_recon_sq, cross, target

    def loss_fn(self, x: Tensor):
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        latent = self.forward(x)
        recon_sq, sym_recon_sq, storage_recon_sq, cross, target = self.reconstruction_parts(latent, x)
        mse = (recon_sq - 2 * cross + target).mean()
        d = density(latent - latent.mean(dim=0, keepdim=True), dim=0)
        reg = self.config.alpha * d.pow(2).mean()
        trace = (sym_recon_sq - recon_sq).clamp_min(0).mean()
        antisym = (storage_recon_sq - sym_recon_sq).clamp_min(0).mean()
        return mse + reg, {
            "mse": mse,
            "density": d.mean(),
            "trace_mse": trace,
            "antisym_mse": antisym,
        }
