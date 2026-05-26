"""Autoencoder quality metrics — the menu we run on every trained AE for like-for-like
comparison across optimizers, lr settings, sparsity regimes, etc.

Three families:

* :func:`weight_summary(ae)` — depends only on the trained weights. Cheap, deterministic,
  no batch of activations needed. Per-factor leverage / effective rank, component-usage
  anisotropy, latent redundancy (bilinear-pair cosines), Khatri-Rao conditioning.
* :func:`activation_summary(ae, acts)` — needs a batch of activations. Firing rate,
  dead-latent counts, density (squared + linear), per-token NMSE distribution.
  Two-pass over ``acts`` in :data:`ACTIVATION_CHUNK`-sized blocks (first pass for the
  per-latent mean, second for everything that depends on the centred latent) — peak
  VRAM is independent of ``acts.size(0)`` so callers may pass an arbitrarily long token
  tensor.
* :func:`cross_ae_similarity(ae_a, ae_b)` — needs two AEs. Frobenius cosine of the
  product-space recon tensors + Hungarian-matched component overlap (paper §D).

Every roll-up returns a flat namespaced dict suitable for wandb / JSON / polars.
"""
import torch
from torch import Tensor

from bae import Autoencoder
from bae.analysis import EPSILON, ZERO_THRESHOLD
from bae.analysis.similarity import cross_gram, frobenius, hungarian
from bae.baseline import Baseline
from bae.composite import Composite, SymmetricComposite
from bae.primitive import Primitive

FIRE_THRESHOLD = 1e-3                                                       # |h| > this counts as firing
DEAD_LATENT_FIRING_RATE = 1e-3                                              # firing rate below = dead
SIMILARITY_THRESHOLDS: tuple[float, ...] = (0.9, 0.95, 0.99)                # |cos(B_k, B_k')| ≥ t = duplicate
DEAD_ROW_LEVERAGE_RATIO = 0.5                                               # leverage < this·target = dead
ACTIVATION_CHUNK = 8192                                                     # tokens per chunk; bounds peak VRAM
DUAL_FRAME_MAX_LATENTS = 1024                                               # exact dual probe subspace
DUAL_FRAME_MAX_ATOMS = 12288                                                # caps temporary atom Gram blocks
DUAL_FRAME_ATOM_CHUNK = 2048                                                # hidden-atom block for sub-Gram assembly
DUAL_FRAME_EIG_TOL_REL = 1e-5
DUAL_FRAME_RIDGE_REL = 1e-4


# ── weight-side primitives ───────────────────────────────────────────────────


@torch.no_grad()
def row_leverage(W: Tensor) -> Tensor:
    """``ℓᵢ = ‖Uᵢ‖²`` for ``W = UΣVᵀ``. Sum invariant ``Σℓᵢ = min(m, n)`` ⇒ isotropic target
    ``min(m, n) / m``. Aurora's headline metric — well-conditioned NS outputs cluster tight."""
    U, _, _ = torch.linalg.svd(W.float(), full_matrices=False)
    return U.square().sum(-1)


@torch.no_grad()
def row_leverage_stats(W: Tensor) -> dict[str, float]:
    """``target / mean / std / max-over-target / dead_fraction``. Dead = leverage below
    ``DEAD_ROW_LEVERAGE_RATIO·target`` — rows effectively dropped from W's column span."""
    m, n = W.shape
    lev = row_leverage(W)
    target = min(m, n) / m
    return {
        "target": target,
        "mean": lev.mean().item(),
        "std": lev.std().item(),
        "max_over_target": (lev.max() / target).item(),
        "dead_fraction": (lev < DEAD_ROW_LEVERAGE_RATIO * target).sum().item() / m,
    }


@torch.no_grad()
def effective_rank(W: Tensor) -> float:
    """``exp(H(σ/Σσ))``. Equals true rank for flat spectrum; → 1 for one dominant value."""
    s = torch.linalg.svdvals(W.float())
    p = s / s.sum().clamp_min(EPSILON)
    return torch.exp(-(p * p.clamp_min(EPSILON).log()).sum()).item()


@torch.no_grad()
def stable_rank(W: Tensor) -> float:
    """``‖W‖²_F / ‖W‖²_op`` — cheaper sibling of :func:`effective_rank` (matrix norm only)."""
    fro = W.float().norm()
    op = torch.linalg.matrix_norm(W.float(), ord=2)
    return (fro / op.clamp_min(EPSILON)).square().item()


@torch.no_grad()
def khatri_rao_conditioning(ae: Autoencoder) -> dict[str, float]:
    """``κ(M_X = G_Y ⊙ G_Z)`` per CPD factor — conditioning of the Khatri-Rao Gram seen
    by any optimiser that steps on the factored decomposition (the CP storage-pullback
    metric). Growing κ ⇒ swamp regime. Reports ``M_A, M_B, M_C, worst``."""
    A, B, C = ae.composition.weight.float(), ae.left.weight.float(), ae.right.weight.float()
    G_A, G_B, G_C = A.T @ A, B @ B.T, C @ C.T
    kappa = {}
    for name, M in (("M_A", G_B * G_C), ("M_B", G_A * G_C), ("M_C", G_A * G_B)):
        eig = torch.linalg.eigvalsh(M)
        kappa[name] = (eig.max() / eig.min().clamp_min(EPSILON)).item()
    kappa["worst"] = max(kappa["M_A"], kappa["M_B"], kappa["M_C"])
    return kappa


def _normalise_tokens(x: Tensor) -> Tensor:
    """Match :meth:`Autoencoder.loss_fn`: evaluation is on the unit-sphere product
    targets the model actually trains against, not on raw residual-stream norms."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def _is_bilinear(ae: Autoencoder) -> bool:
    return isinstance(ae, (Primitive, Composite))


def _matrix_weights(ae: Autoencoder) -> tuple[tuple[str, Tensor], ...]:
    """Named matrices worth summarising on the weight side.

    Bilinear AEs expose ``left`` / ``right`` and sometimes ``composition``. The
    linear baseline instead exposes ``encoder`` / ``decoder``. Keeping this
    small adapter here lets the evaluator compare all saved checkpoints without
    treating missing CP-specific fields as fatal.
    """
    if _is_bilinear(ae):
        mats: list[tuple[str, Tensor]] = [("left", ae.left.weight), ("right", ae.right.weight)]
        if ae.composition is not None:
            mats.insert(0, ("composition", ae.composition.weight))
        return tuple(mats)
    if isinstance(ae, Baseline):
        return (("encoder", ae.encoder.weight), ("decoder", ae.decoder.weight))
    return tuple((name, p) for name, p in ae.named_parameters() if p.dim() == 2)


@torch.no_grad()
def _latent_gram(ae: Autoencoder) -> Tensor | None:
    """Gram of represented latent atoms, for redundancy metrics.

    For bilinear models this is the symmetric product-space Gram. For the linear
    baseline it is the decoder-column Gram. Unknown architectures opt out.
    """
    if _is_bilinear(ae):
        return cross_gram(ae, ae)
    if isinstance(ae, Baseline):
        W = ae.decoder.weight.float()
        return W.T @ W
    return None


def _is_symquotient_composite(ae: Autoencoder) -> bool:
    return ae.config.kind == "symcomposite" and _is_bilinear(ae) and ae.composition is not None


@torch.no_grad()
def _select_dual_probe_support(ae: Autoencoder, latent_energy: Tensor) -> tuple[Tensor, Tensor] | None:
    """Pick a sparse, high-energy latent subset whose atom union is small enough
    for an exact canonical-dual probe.

    Final sparse checkpoints have only O(10) atoms per row, so a 512-latent
    probe usually fits. Dense checkpoints are intentionally skipped: exact
    canonical dual over all 8192 rows is not a cheap activation metric.
    """
    C_abs = ae.composition.weight.detach().abs()
    order = latent_energy.argsort(descending=True)
    n_latents = min(DUAL_FRAME_MAX_LATENTS, order.numel())
    while n_latents > 0:
        latent_idx = order[:n_latents]
        atom_score = C_abs[latent_idx].sum(dim=0)
        atom_idx = (atom_score > ZERO_THRESHOLD).nonzero(as_tuple=True)[0]
        if atom_idx.numel() == 0:
            return None
        if atom_idx.numel() <= DUAL_FRAME_MAX_ATOMS:
            return latent_idx, atom_idx
        n_latents //= 2
    return None


@torch.no_grad()
def _symmetric_latent_subgram(ae: Autoencoder, latent_idx: Tensor, atom_idx: Tensor) -> Tensor:
    """Exact ``K = W_sub W_sub^T`` in the symmetric quotient for selected latents.

    Computes ``C_sub G_sym C_sub^T`` by hidden-atom blocks so we never
    materialise the full ``|atoms| x |atoms|`` Gram.
    """
    C = ae.composition.weight[latent_idx][:, atom_idx].float()
    L = ae.left.weight[atom_idx].float()
    R = ae.right.weight[atom_idx].float()

    K = torch.zeros((latent_idx.numel(), latent_idx.numel()), device=C.device, dtype=torch.float32)
    Ct = C.T.contiguous()
    for start in range(0, atom_idx.numel(), DUAL_FRAME_ATOM_CHUNK):
        end = min(start + DUAL_FRAME_ATOM_CHUNK, atom_idx.numel())
        Li = L[start:end]
        Ri = R[start:end]
        G_block = 0.5 * ((Li @ L.T) * (Ri @ R.T) + (Li @ R.T) * (Ri @ L.T))
        K.add_(C[:, start:end] @ G_block @ Ct)
    return 0.5 * (K + K.T)


@torch.no_grad()
def _dual_frame_probe(ae: Autoencoder, acts: Tensor, latent_energy: Tensor) -> dict[str, float]:
    """Subset diagnostic for the canonical-dual frame gap.

    The reported MSEs are for the selected latent subspace, not the full model.
    That keeps the metric cheap while directly testing whether tied decoding is
    paying a frame-conditioning tax in the high-signal part of the learned span.
    """
    if not _is_symquotient_composite(ae):
        return {}

    support = _select_dual_probe_support(ae, latent_energy)
    if support is None:
        return {}
    latent_idx, atom_idx = support
    K = _symmetric_latent_subgram(ae, latent_idx, atom_idx)

    evals, U = torch.linalg.eigh(K)
    max_eval = evals.max().clamp_min(EPSILON)
    keep = evals > DUAL_FRAME_EIG_TOL_REL * max_eval
    if not bool(keep.any()):
        return {}

    kept_evals = evals[keep].clamp_min(EPSILON)
    kept_U = U[:, keep]
    p = kept_evals / kept_evals.sum().clamp_min(EPSILON)
    eff_rank = torch.exp(-(p * p.clamp_min(EPSILON).log()).sum())

    ridge = DUAL_FRAME_RIDGE_REL * K.diagonal().mean().clamp_min(EPSILON)
    A = K + ridge * torch.eye(K.shape[0], device=K.device, dtype=K.dtype)
    chol, info = torch.linalg.cholesky_ex(A)

    n = 0
    tied_sum = torch.zeros((), device=K.device)
    dual_sum = torch.zeros((), device=K.device)
    ridge_sum = torch.zeros((), device=K.device)

    for chunk in acts.split(ACTIVATION_CHUNK):
        chunk = _normalise_tokens(chunk)
        h = ae.encode(chunk)[:, latent_idx].float()
        target = chunk.square().sum(dim=-1).square().float()

        tied = target - 2 * h.square().sum(dim=-1) + (h @ K * h).sum(dim=-1)
        hU = h @ kept_U
        dual = target - (hU.square() / kept_evals).sum(dim=-1)

        if bool((info == 0).all()):
            u = torch.cholesky_solve(h.T, chol).T
        else:
            u = torch.linalg.solve(A, h.T).T
        ridge_mse = target - 2 * (h * u).sum(dim=-1) + (u @ K * u).sum(dim=-1)

        tied_sum.add_(tied.clamp_min(0).sum())
        dual_sum.add_(dual.clamp_min(0).sum())
        ridge_sum.add_(ridge_mse.clamp_min(0).sum())
        n += chunk.size(0)

    tied_mean = tied_sum / n
    dual_mean = dual_sum / n
    ridge_mean = ridge_sum / n
    gap = (tied_mean - dual_mean).clamp_min(0)
    diag = K.diagonal()
    return {
        "acts/dual_frame_probe/latents": float(latent_idx.numel()),
        "acts/dual_frame_probe/atoms": float(atom_idx.numel()),
        "acts/dual_frame_probe/sub_tied_nmse/mean": tied_mean.item(),
        "acts/dual_frame_probe/sub_dual_nmse/mean": dual_mean.item(),
        "acts/dual_frame_probe/sub_dual_ridge_nmse/mean": ridge_mean.item(),
        "acts/dual_frame_probe/sub_frame_gap_nmse/mean": gap.item(),
        "acts/dual_frame_probe/sub_frame_gap_over_tied": (gap / tied_mean.clamp_min(EPSILON)).item(),
        "acts/dual_frame_probe/eig_min": evals.min().item(),
        "acts/dual_frame_probe/eig_median": evals.median().item(),
        "acts/dual_frame_probe/eig_max": evals.max().item(),
        "acts/dual_frame_probe/eig_effective_rank": eff_rank.item(),
        "acts/dual_frame_probe/eig_keep_fraction": keep.float().mean().item(),
        "acts/dual_frame_probe/diag_min": diag.min().item(),
        "acts/dual_frame_probe/diag_median": diag.median().item(),
        "acts/dual_frame_probe/diag_max": diag.max().item(),
    }


# ── activation-side streaming accumulator ────────────────────────────────────


@torch.no_grad()
def _accumulate(ae: Autoencoder, acts: Tensor) -> dict[str, Tensor]:
    """Two passes over ``acts`` in ``ACTIVATION_CHUNK``-sized blocks. Returns the raw
    per-latent / per-token sums needed by :func:`activation_summary` — no metric
    intermediate ever scales unbounded in ``acts.size(0)``.

    Pass 1 gets the per-latent mean ``μ_k = E[z_k]``; pass 2 accumulates ``Σ|z - μ|``
    and ``Σ(z - μ)²`` for the centred density (matches ``loss_fn`` which centres on
    the per-batch mean). The L1 of ``z - μ`` is not streamable from raw sums alone —
    the absolute value breaks linearity — so the second pass is the honest cost.

    Per-latent accumulators (Σ over samples — combine across chunks by addition):
      ``fire_count`` ``|z| > FIRE_THRESHOLD``
      ``abs_max``    elementwise max of ``|z|`` (running max, not a sum)
      ``l1`` / ``l2sq`` of ``z - μ`` (density numerator / squared denominator).

    Per-token: ``nmse`` concatenated across chunks (small — one float per token)."""
    d_latent = ae.config.d_latent
    device = acts.device
    n = acts.size(0)

    # Pass 1: per-latent mean.
    mu = torch.zeros(d_latent, device=device)
    latent_sq = torch.zeros(d_latent, device=device)
    for chunk in acts.split(ACTIVATION_CHUNK):
        chunk = _normalise_tokens(chunk)
        z = ae.encode(chunk)
        mu.add_(z.sum(dim=0))
        latent_sq.add_(z.square().sum(dim=0))
    mu.div_(n)

    # Pass 2: everything that depends on the centred latent.
    fire_count = torch.zeros(d_latent, device=device)
    abs_max = torch.zeros(d_latent, device=device)
    l1 = torch.zeros(d_latent, device=device)
    l2sq = torch.zeros(d_latent, device=device)
    nmse_parts: list[Tensor] = []
    storage_nmse_parts: list[Tensor] = []
    antisym_parts: list[Tensor] = []
    trace_parts: list[Tensor] = []

    for chunk in acts.split(ACTIVATION_CHUNK):
        chunk = _normalise_tokens(chunk)
        z = ae.encode(chunk)
        if isinstance(ae, SymmetricComposite):
            parts = ae.reconstruction_parts(z, chunk)
            if len(parts) == 5:
                recon_sq, sym_recon_sq, storage_recon_sq, cross, target = parts
                trace_parts.append((sym_recon_sq - recon_sq).clamp_min(0) / target.clamp_min(1e-6))
                antisym = (storage_recon_sq - sym_recon_sq).clamp_min(0)
            elif len(parts) == 4:
                recon_sq, storage_recon_sq, cross, target = parts
                antisym = (storage_recon_sq - recon_sq).clamp_min(0)
            else:
                raise RuntimeError(f"expected reconstruction_parts length 4 or 5, got {len(parts)}")
            storage_nmse_parts.append(
                ((storage_recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).clamp_min(0)
            )
            antisym_parts.append(antisym / target.clamp_min(1e-6))
        else:
            recon_sq, cross, target = ae.reconstruction(z, chunk)
        zc = z - mu

        fire_count.add_((z.abs() > FIRE_THRESHOLD).float().sum(dim=0))
        torch.maximum(abs_max, z.abs().max(dim=0).values, out=abs_max)
        l1.add_(zc.abs().sum(dim=0))
        l2sq.add_(zc.square().sum(dim=0))
        nmse_parts.append(((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).clamp_min(0))

    out = {"fire_count": fire_count, "abs_max": abs_max, "l1": l1, "l2sq": l2sq, "latent_sq": latent_sq,
           "nmse": torch.cat(nmse_parts)}
    if antisym_parts:
        out["antisym_nmse"] = torch.cat(antisym_parts)
        out["storage_nmse"] = torch.cat(storage_nmse_parts)
    if trace_parts:
        out["trace_nmse"] = torch.cat(trace_parts)
    return out


# ── cross-AE ─────────────────────────────────────────────────────────────────


@torch.no_grad()
def cross_ae_similarity(ae_a: Autoencoder, ae_b: Autoencoder, *, topk: int = 1024) -> dict[str, float]:
    """``frobenius``: ``√cos(T_a, T_b)`` of the product-space recon tensors ``T = Σ_k B_k ⊗ B_k``.
    ``hungarian``: matched-trace overlap on the top-``topk`` composites (paper §D)."""
    F_ab = cross_gram(ae_a, ae_b)
    F_aa = cross_gram(ae_a, ae_a)
    F_bb = cross_gram(ae_b, ae_b)
    return {
        "frobenius": frobenius(F_ab, F_aa.norm(), F_bb.norm()).item(),
        "hungarian": hungarian(F_ab, F_aa.diagonal(), F_bb.diagonal(), topk=topk).item(),
    }


# ── roll-ups ─────────────────────────────────────────────────────────────────


@torch.no_grad()
def weight_summary(ae: Autoencoder) -> dict[str, float]:
    """Weight-side scalar summary — every metric collapsed to one number."""
    out: dict[str, float] = {}
    for name, W in _matrix_weights(ae):
        for k, v in row_leverage_stats(W).items():
            out[f"weight/{name}/leverage_{k}"] = v
        out[f"weight/{name}/effective_rank"] = effective_rank(W)
        out[f"weight/{name}/stable_rank"] = stable_rank(W)

    if _is_bilinear(ae):
        # Component-usage anisotropy: ``‖L_j‖·‖R_j‖`` — gauge-invariant per-component "alive" proxy.
        u = ae.left.weight.norm(dim=1) * ae.right.weight.norm(dim=1)
        out["weight/component_usage/mean"] = u.mean().item()
        out["weight/component_usage/std"] = u.std().item()
        out["weight/component_usage/max_over_mean"] = (u.max() / u.mean().clamp_min(EPSILON)).item()

    # Latent redundancy: the (d_latent, d_latent) cosine matrix of bilinear forms. equal_pairs
    # counts ≥-threshold duplicates (upper-triangular, no self); pair_cos_max is per-latent
    # "uniqueness". Both views of the same Gram — compute it once. ``triu`` allocates its
    # own storage so we can zero ``cos_abs`` in-place for the per-row max.
    G = _latent_gram(ae)
    if G is not None:
        norm = G.diagonal().clamp_min(EPSILON).sqrt()
        cos_abs = (G / (norm[:, None] * norm[None, :])).abs()
        triu = cos_abs.triu(diagonal=1)
        for t in SIMILARITY_THRESHOLDS:
            out[f"weight/equal_pairs/>={t}"] = int((triu >= t).sum().item())
        cmax = cos_abs.fill_diagonal_(0).max(dim=-1).values
        out["weight/pair_cos_max/mean"] = cmax.mean().item()
        out["weight/pair_cos_max/median"] = cmax.median().item()

    if _is_bilinear(ae) and ae.composition is not None:
        for k, v in khatri_rao_conditioning(ae).items():
            out[f"weight/khatri_rao_kappa/{k}"] = v
    return out


@torch.no_grad()
def activation_summary(ae: Autoencoder, acts: Tensor) -> dict[str, float]:
    """Activation-side scalar summary. Streams ``acts`` in :data:`ACTIVATION_CHUNK`-sized
    blocks so peak VRAM is independent of ``acts.size(0)`` — pass arbitrarily many tokens."""
    n = acts.size(0)
    acc = _accumulate(ae, acts)

    rates = acc["fire_count"] / n
    strict = int((acc["abs_max"] < ZERO_THRESHOLD).sum().item())
    quantitative = int((rates < DEAD_LATENT_FIRING_RATE).sum().item())

    # Per-latent density on the batch-centred latent — same formula loss_fn uses,
    # reconstructed from streamed L1 / L2² of ``z - μ_k``. Squared is what the loss
    # penalises (``α · d²``); linear is the underlying [0, 1] sparsity statistic.
    d = (acc["l1"] / acc["l2sq"].sqrt().clamp_min(EPSILON) - 1.0) / (n**0.5 - 1.0)
    d_sq = d.square()
    nmse = acc["nmse"]

    out = {
        "acts/firing_rate/mean": rates.mean().item(),
        "acts/firing_rate/median": rates.median().item(),
        "acts/dead_latents/strict": float(strict),
        "acts/dead_latents/quantitative": float(quantitative),
        "acts/dead_latents/quantitative_fraction": quantitative / ae.config.d_latent,
        "acts/density/mean": d.mean().item(),
        "acts/density/median": d.median().item(),
        "acts/density/std": d.std().item(),
        "acts/density_squared/mean": d_sq.mean().item(),
        "acts/density_squared/median": d_sq.median().item(),
        "acts/density_squared/std": d_sq.std().item(),
        "acts/nmse/mean": nmse.mean().item(),
        "acts/nmse/median": nmse.median().item(),
        "acts/nmse/p90": nmse.quantile(0.90).item(),
        "acts/nmse/p99": nmse.quantile(0.99).item(),
    }
    if "antisym_nmse" in acc:
        antisym = acc["antisym_nmse"]
        storage = acc["storage_nmse"]
        out |= {
            "acts/antisym_nmse/mean": antisym.mean().item(),
            "acts/antisym_nmse/median": antisym.median().item(),
            "acts/antisym_nmse/p90": antisym.quantile(0.90).item(),
            "acts/storage_nmse/mean": storage.mean().item(),
            "acts/storage_nmse/median": storage.median().item(),
            "acts/storage_nmse/p90": storage.quantile(0.90).item(),
            "acts/antisym_over_storage/mean": (
                antisym.mean() / storage.mean().clamp_min(EPSILON)
            ).item(),
        }
    if "trace_nmse" in acc:
        trace = acc["trace_nmse"]
        out |= {
            "acts/trace_nmse/mean": trace.mean().item(),
            "acts/trace_nmse/median": trace.median().item(),
            "acts/trace_nmse/p90": trace.quantile(0.90).item(),
        }
    out |= _dual_frame_probe(ae, acts, acc["latent_sq"])
    return out
