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
from einops import einsum
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from bae import Autoencoder
from bae.analysis import EPSILON, ZERO_THRESHOLD
from bae.model.composite import Composite
from bae.model.primitive import Primitive

FIRE_THRESHOLD = 1e-3                                                       # |h| > this counts as firing
DEAD_LATENT_FIRING_RATE = 1e-3                                              # firing rate below = dead
SIMILARITY_THRESHOLDS: tuple[float, ...] = (0.9, 0.95, 0.99)                # |cos(B_k, B_k')| ≥ t = duplicate
DEAD_ROW_LEVERAGE_RATIO = 0.5                                               # leverage < this·target = dead
ACTIVATION_CHUNK = 8192                                                     # tokens per chunk; bounds peak VRAM


# ── bilinear forms ───────────────────────────────────────────────────────────


def forms(ae: Composite, ids: Tensor) -> Tensor:
    """Symmetric bilinear forms ``B_k = Σⱼ C[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2`` for the requested
    composite ids. Caller chunks over ``ids`` to bound the ``(m, d_hidden, d_model)``
    intermediate."""
    c = ae.composition.weight[ids]
    sym = einsum(c, ae.left.weight, ae.right.weight, "m h, h a, h b -> m a b")
    return 0.5 * (sym + sym.transpose(-2, -1))


def eigvalsh_per_latent(ae, ids: Tensor, *, chunk: int = 128) -> Tensor:
    """Full per-latent spectrum of ``B_k`` by batched ``torch.linalg.eigvalsh``.
    Chunked because the full ``(m, d_model, d_model)`` tensor doesn't fit. Returns ``(m, d_model)``."""
    m = len(ids)
    eigvals = torch.empty(m, ae.config.d_model, device=ae.composition.weight.device)
    for s in range(0, m, chunk):
        eigvals[s:s + chunk] = torch.linalg.eigvalsh(forms(ae, ids[s:s + chunk]))
    return eigvals


def trace_norm_share(eigvals: Tensor) -> Tensor:
    """``E_r[k, r] = Σ_{i≤r} |λ_i| / Σ_i |λ_i|`` — top-r share of ``B_k``'s trace norm
    (linear in λ, matching how λ enters B). Returns ``(m, d_model)``."""
    desc = eigvals.abs().sort(dim=-1, descending=True).values
    total = desc.sum(-1, keepdim=True).clamp_min(EPSILON)
    return desc.cumsum(-1) / total


def encoder_support(ae, ids: Tensor) -> Tensor:
    """Per-latent count of nonzero encoder features ``‖C[k]‖₀``. Returns ``(m,)`` int."""
    return (ae.composition.weight.abs() > ZERO_THRESHOLD).sum(-1)[ids.to(ae.composition.weight.device)]


# ── cross-AE similarity ──────────────────────────────────────────────────────


@torch.no_grad()
def cross_gram(a: Autoencoder, b: Autoencoder) -> Tensor:
    """Pairwise Frobenius inner ``⟨B_k^a, B_{k'}^b⟩_F`` of the bilinear forms.
    Both AEs must expose ``.left`` and ``.right`` (Primitive or Composite); if
    either is a Composite (``.composition is not None``) its composition matrix
    is folded into the corresponding side. Polarisation of the symmetric rank-2
    form ``½(lrᵀ+rlᵀ)`` — four pairwise Grams, Hadamard-combined."""
    L_a, R_a = a.left.weight, a.right.weight
    L_b, R_b = b.left.weight, b.right.weight
    M = 0.5 * ((L_a @ L_b.T) * (R_a @ R_b.T) + (L_a @ R_b.T) * (R_a @ L_b.T))
    if a.composition is not None:
        M = a.composition.weight @ M
    if b.composition is not None:
        M = M @ b.composition.weight.T
    return M


@torch.no_grad()
def frobenius(F: Tensor, fa_norm: Tensor, fb_norm: Tensor) -> Tensor:
    """``√cos(T_a, T_b) = ‖F‖_F / √(‖F_aa‖_F · ‖F_bb‖_F)`` with
    ``T = Σ_k B_k ⊗ B_k`` the product-space recon tensor; one matrix norm
    collapses ``⟨T_a, T_b⟩ = ‖F‖²_F``."""
    return F.norm() / (fa_norm * fb_norm).sqrt()


def off_diagonal_mean(block: Tensor) -> float:
    """Average of off-diagonal entries of a square matrix — single-number summary
    per similarity-heatmap panel."""
    n = block.shape[0]
    return float(block.sum() - block.trace()) / (n * n - n)


@torch.no_grad()
def hungarian(F: Tensor, fa_diag: Tensor, fb_diag: Tensor, *, topk: int = 1024) -> Tensor:
    """Matched-trace similarity on the top-``topk`` composites (by ``‖B_k‖²_F``).
    ``linear_sum_assignment`` finds π* maximising the matched inner sum;
    normalised as ``2·Σ_k F[ka_k, kb_{π(k)}] / (Σ_k ‖B_a_k‖²_F + Σ_k ‖B_b_k‖²_F)``."""
    ka = fa_diag.argsort(descending=True)[:topk]
    kb = fb_diag.argsort(descending=True)[:topk]
    sub = F[ka][:, kb]
    row, col = linear_sum_assignment(sub.float().cpu().numpy(), maximize=True)
    return 2 * sub[row, col].sum() / (fa_diag[ka].sum() + fb_diag[kb].sum())


# ── weight-side primitives ───────────────────────────────────────────────────


@torch.no_grad()
def row_leverage(weight: Tensor) -> Tensor:
    """``ℓᵢ = ‖Uᵢ‖²`` for ``W = UΣVᵀ``. Sum invariant ``Σℓᵢ = min(m, n)`` ⇒ isotropic target
    ``min(m, n) / m``. Aurora's headline metric — well-conditioned NS outputs cluster tight."""
    left_vectors, _, _ = torch.linalg.svd(weight.float(), full_matrices=False)
    return left_vectors.square().sum(-1)


@torch.no_grad()
def row_leverage_stats(weight: Tensor) -> dict[str, float]:
    """``target / mean / std / max-over-target / dead_fraction``. Dead = leverage below
    ``DEAD_ROW_LEVERAGE_RATIO·target`` — rows effectively dropped from W's column span."""
    m, n = weight.shape
    lev = row_leverage(weight)
    target = min(m, n) / m
    return {
        "target": target,
        "mean": lev.mean().item(),
        "std": lev.std().item(),
        "max_over_target": (lev.max() / target).item(),
        "dead_fraction": (lev < DEAD_ROW_LEVERAGE_RATIO * target).sum().item() / m,
    }


@torch.no_grad()
def effective_rank(weight: Tensor) -> float:
    """``exp(H(s/Σs))``. Equals true rank for flat spectrum; → 1 for one dominant value."""
    s = torch.linalg.svdvals(weight.float())
    p = s / s.sum().clamp_min(EPSILON)
    return torch.exp(-(p * p.clamp_min(EPSILON).log()).sum()).item()


@torch.no_grad()
def stable_rank(weight: Tensor) -> float:
    """``‖W‖²_F / ‖W‖²_op`` — cheaper sibling of :func:`effective_rank` (matrix norm only)."""
    fro = weight.float().norm()
    op = torch.linalg.matrix_norm(weight.float(), ord=2)
    return (fro / op.clamp_min(EPSILON)).square().item()


@torch.no_grad()
def khatri_rao_conditioning(ae: Autoencoder) -> dict[str, float]:
    """``κ(M_X = G_Y ⊙ G_Z)`` per CPD factor — conditioning of the Khatri-Rao Gram seen
    by any optimiser that steps on the factored decomposition (the CP storage-pullback
    metric). Growing κ ⇒ swamp regime. Reports ``M_A, M_B, M_C, worst``."""
    comp, left, right = ae.composition.weight.float(), ae.left.weight.float(), ae.right.weight.float()
    gram_comp, gram_left, gram_right = comp.T @ comp, left @ left.T, right @ right.T
    kappa = {}
    for name, mat in (("M_A", gram_left * gram_right), ("M_B", gram_comp * gram_right), ("M_C", gram_comp * gram_left)):
        eig = torch.linalg.eigvalsh(mat)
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
    """Named 2-D matrices worth summarising on the weight side."""
    if _is_bilinear(ae):
        mats: list[tuple[str, Tensor]] = [("left", ae.left.weight), ("right", ae.right.weight)]
        if ae.composition is not None:
            mats.insert(0, ("composition", ae.composition.weight))
        return tuple(mats)
    return (("encoder", ae.encoder.weight), ("decoder", ae.decoder.weight))


@torch.no_grad()
def _latent_gram(ae: Autoencoder) -> Tensor:
    """Gram of represented latent atoms — symmetric product-space Gram for bilinear
    AEs, decoder-column Gram for the linear baseline."""
    if _is_bilinear(ae):
        return cross_gram(ae, ae)
    decoder = ae.decoder.weight.float()
    return decoder.T @ decoder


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

    for chunk in acts.split(ACTIVATION_CHUNK):
        chunk = _normalise_tokens(chunk)
        z = ae.encode(chunk)
        recon_sq, cross, target = ae.reconstruction(z, chunk)
        zc = z - mu

        fire_count.add_((z.abs() > FIRE_THRESHOLD).float().sum(dim=0))
        torch.maximum(abs_max, z.abs().max(dim=0).values, out=abs_max)
        l1.add_(zc.abs().sum(dim=0))
        l2sq.add_(zc.square().sum(dim=0))
        nmse_parts.append(((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).clamp_min(0))

    return {"fire_count": fire_count, "abs_max": abs_max, "l1": l1, "l2sq": l2sq,
            "latent_sq": latent_sq, "nmse": torch.cat(nmse_parts)}


# ── cross-AE ─────────────────────────────────────────────────────────────────


@torch.no_grad()
def cross_ae_similarity(ae_a: Autoencoder, ae_b: Autoencoder, *, topk: int = 1024) -> dict[str, float]:
    """``frobenius``: ``√cos(T_a, T_b)`` of the product-space recon tensors ``T = Σ_k B_k ⊗ B_k``.
    ``hungarian``: matched-trace overlap on the top-``topk`` composites (paper §D)."""
    cross = cross_gram(ae_a, ae_b)
    self_a = cross_gram(ae_a, ae_a)
    self_b = cross_gram(ae_b, ae_b)
    return {
        "frobenius": frobenius(cross, self_a.norm(), self_b.norm()).item(),
        "hungarian": hungarian(cross, self_a.diagonal(), self_b.diagonal(), topk=topk).item(),
    }


# ── roll-ups ─────────────────────────────────────────────────────────────────


@torch.no_grad()
def weight_summary(ae: Autoencoder) -> dict[str, float]:
    """Weight-side scalar summary — every metric collapsed to one number."""
    out: dict[str, float] = {}
    for name, weight in _matrix_weights(ae):
        for k, v in row_leverage_stats(weight).items():
            out[f"weight/{name}/leverage_{k}"] = v
        out[f"weight/{name}/effective_rank"] = effective_rank(weight)
        out[f"weight/{name}/stable_rank"] = stable_rank(weight)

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
    gram = _latent_gram(ae)
    norm = gram.diagonal().clamp_min(EPSILON).sqrt()
    cos_abs = (gram / (norm[:, None] * norm[None, :])).abs()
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
    # penalises (``alpha · d²``); linear is the underlying [0, 1] sparsity statistic.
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
    return out
