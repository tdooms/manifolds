"""Per-latent atlas — the static dataset under ``artifacts/manifolds/`` that the
rendering frontend (separate repo) reads.

For each latent ``k``:

* **3D scatter** — top-3 eigvecs of ``B_k`` define the axes; tokens project onto them.
* **Spectrum** — full ``λ`` per latent.
* **Reservoir** — A-ES weighted by ``‖proj3‖²``, kept per-latent.
* **Density** — streamed signed activations ``h_k = xᵀ B_k x``.
* **Similarity** — softened Frobenius cosine via :func:`bae.analysis.metrics.frobenius`.

The data has two natural shapes — per-latent and per-token — and the pipeline is
exactly the four operations on those:

* :func:`sample` — one streaming pass; returns ``(samples, latents)`` DataFrames.
* :func:`describe` — extends ``latents`` with per-latent stats (histogram, neighbours, …).
* :func:`pack` — quantises ``samples`` and adds context windows for the scatter.
* :func:`write` — the single I/O boundary; lays out a fresh atlas at the given path.
"""
import json
import pathlib
import shutil
from itertools import islice

import polars as pl
import torch
from einops import einsum
from polars import DataFrame
from torch import Tensor
from tqdm import tqdm

from bae.analysis import EPSILON
from bae.analysis.metrics import forms

INT16_MAX = 32767                                                           # quantisation range for packed xyz
INT8_MAX = 127                                                              # quantisation range for packed h


@torch.no_grad()
def sample(ae, cache, ids: Tensor, *,
           steps: int, n_samples: int = 8192,
           ) -> tuple[DataFrame, DataFrame]:
    """Two streaming passes over ``cache``. Pass 1 collects the per-latent mean ``μ_k``
    so density can match the loss (centred on the per-batch mean — see :meth:`loss_fn`).
    Pass 2 runs the A-ES weighted reservoir biased by ``‖proj3‖²`` in each latent's top-3
    eigenspace and accumulates ``Σ|h - μ|`` / ``Σ(h - μ)²``.

    Returns:
      samples — ``(n_samples · m)`` rows × ``[latent_id, x, y, z, h, seq_idx, pos]``,
                raw float xyz / h plus token provenance, sample-major.
      latents — ``m`` rows × ``[latent_id, eigvals, density]``, seed for :func:`describe`.
    """
    device = next(ae.parameters()).device
    m = len(ids)

    # Spectrum + top-3 eigvecs by |λ|, via the active-span eigendecomposition
    # (never materialises the d_model × d_model B_k); chunked for the memory budget.
    eigvals, top3 = forms(ae, ids)

    # Pass 1: per-latent mean of h_k over the full stream.
    h_sum = torch.zeros(m, device=device)
    n_tokens = 0
    for acts, *_ in tqdm(islice(cache, steps), total=steps, desc="manifold/mu"):
        h = ae.encode(acts.to(device).float())[:, ids]
        h_sum += h.sum(0)
        n_tokens += h.shape[0]
    mu = h_sum / n_tokens

    # Pass 2: reservoir + centred-density accumulators.
    # Reservoir buffer: (n_samples, m, 6) packing [key, x, y, z, h, global_idx] per slot.
    # Topk along channel 0 selects winners per latent in one shot.
    # global_idx as float32 is exact for caches < 2^24 ≈ 16M tokens (typical: ~8M).
    buf = torch.zeros(n_samples, m, 6, device=device)
    buf[..., 0] = float("-inf")
    hc_abs_sum = torch.zeros(m, device=device)              # Σ|h_k - μ_k|
    hc_sq_sum = torch.zeros(m, device=device)               # Σ(h_k - μ_k)²
    n_tokens = 0
    all_seq, all_pos = [], []

    for acts, s_idx, p_idx in tqdm(islice(cache, steps), total=steps, desc="manifold"):
        x = acts.to(device).float()
        n = x.shape[0]
        all_seq.append(s_idx)
        all_pos.append(p_idx)
        proj = einsum(x, top3, "n d, m d k -> n m k")
        h = ae.encode(x)[:, ids]
        hc = h - mu
        hc_abs_sum += hc.abs().sum(0)
        hc_sq_sum += hc.square().sum(0)

        # A-ES weighted reservoir step: key = log(rand) / weight.
        new_keys = torch.rand(n, m, device=device).log() / proj.square().sum(-1).clamp_min(EPSILON)
        global_idx = (
            (torch.arange(n, device=device, dtype=torch.float32) + n_tokens)
            [:, None, None].expand(-1, m, -1)
        )
        candidate = torch.cat([new_keys[..., None], proj, h[..., None], global_idx], dim=-1)
        merged = torch.cat([buf, candidate], dim=0)
        winner_idx = merged[..., 0].topk(n_samples, dim=0).indices
        buf = merged.take_along_dim(winner_idx[..., None], dim=0)
        n_tokens += n

    assert n_tokens < 2**24, f"float32 global_idx range exceeded: {n_tokens} ≥ 2^24"
    kept = buf[..., 5].long()
    seq_idx = torch.cat(all_seq).to(device)[kept].int()
    pos = torch.cat(all_pos).to(device)[kept].int()
    points = buf[..., 1:4]                                  # (n_samples, m, 3)
    bilinear = buf[..., 4]                                  # (n_samples, m)
    density = ((hc_abs_sum / hc_sq_sum.sqrt().clamp_min(EPSILON) - 1) / (n_tokens**0.5 - 1)).clamp(0, 1)

    ids_int32 = ids.cpu().to(torch.int32)
    samples = pl.DataFrame({
        "latent_id": ids_int32.repeat(n_samples),
        "x": points[..., 0].flatten().cpu(),
        "y": points[..., 1].flatten().cpu(),
        "z": points[..., 2].flatten().cpu(),
        "h": bilinear.flatten().cpu(),
        "seq_idx": seq_idx.flatten().cpu(),
        "pos": pos.flatten().cpu(),
    })
    latents = pl.DataFrame({
        "latent_id": ids_int32,
        "eigvals": eigvals.cpu(),
        "density": density.cpu(),
    })
    return samples, latents


def _unpack(samples: DataFrame) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Long-format ``samples`` → ``(points, bilinear, seq_idx, pos)`` reshaped to
    ``(n_samples, m, …)`` per-latent tensors. Sample-major: row ``i`` is
    ``(sample i // m, latent i % m)``."""
    m = samples["latent_id"].n_unique()
    n = samples.height // m
    return (samples.select("x", "y", "z").to_torch().reshape(n, m, 3),
            samples["h"].to_torch().reshape(n, m),
            samples["seq_idx"].to_torch().reshape(n, m),
            samples["pos"].to_torch().reshape(n, m))


def _scale(points: Tensor, bilinear: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Per-latent ``(centers, xyz_scale, h_scale)`` — normalisation shared between
    :func:`describe` (origin) and :func:`pack` (int16 / int8 quantisation)."""
    centers = points.mean(0)
    return (centers,
            (points - centers).norm(dim=-1).amax(0).clamp_min(EPSILON),
            bilinear.abs().amax(0).clamp_min(EPSILON))


def describe(samples: DataFrame, latents: DataFrame, similarity: Tensor,
             *, hist_bins: int = 64) -> DataFrame:
    """Extend ``latents`` with eff_rank, importance, h_scale, origin, histogram, neighbours.
    Together with the seed columns (eigvals, density) this is the full per-latent table."""
    points, bilinear, _seq_idx, _pos = _unpack(samples)
    centers, xyz_scale, h_scale = _scale(points, bilinear)
    abs_eigenvalues = latents["eigvals"].to_torch().abs()
    frobenius_sq = abs_eigenvalues.square().sum(-1)                             # ‖B_k‖²_F = Σ λ²
    eff_rank = abs_eigenvalues.sum(-1).square() / frobenius_sq.clamp_min(EPSILON)
    importance = frobenius_sq / frobenius_sq.sum()
    origin = -centers / xyz_scale[:, None]

    # Vectorised histogram via uniform-bin math (torch.histc has no batched form).
    h_min, h_max = bilinear.amin(0), bilinear.amax(0)
    span = (h_max - h_min).clamp_min(EPSILON)
    bin_idx = ((bilinear - h_min) / span * hist_bins).long().clamp(0, hist_bins - 1)
    _, m = bin_idx.shape
    counts = torch.zeros(m, hist_bins, dtype=torch.int32, device=bin_idx.device)
    counts.scatter_add_(1, bin_idx.T, torch.ones_like(bin_idx.T, dtype=torch.int32))
    edges = h_min[:, None] + torch.linspace(0, 1, hist_bins + 1, device=bin_idx.device)[None] * span[:, None]

    nbr = similarity.clone().fill_diagonal_(-1).topk(min(20, similarity.shape[0] - 1), dim=-1)
    ids_tensor = latents["latent_id"].to_torch()
    return latents.with_columns(
        pl.Series("eff_rank",      eff_rank.cpu()),
        pl.Series("importance",    importance.cpu()),
        pl.Series("h_scale",       h_scale.cpu()),
        pl.Series("origin",        origin.cpu()),
        pl.Series("hist_counts",   counts.cpu()),
        pl.Series("hist_edges",    edges.cpu()),
        pl.Series("neighbour_ids", ids_tensor[nbr.indices.cpu()]),
        pl.Series("neighbour_sim", nbr.values.cpu()),
    )


def pack(samples: DataFrame, sequences: Tensor, *, hover_context: int = 4) -> DataFrame:
    """Per-token rows the dashboard's 3D scatter loads from ``latent_*.feather``: xyz
    quantised to int16 (centred and unit-normalised per latent), h to int8 (h_scale-
    normalised), plus a ±``hover_context`` token window for hover display."""
    points, bilinear, seq_idx, pos = _unpack(samples)
    centers, xyz_scale, h_scale = _scale(points, bilinear)
    n_samples, m, _ = points.shape
    seq_len = sequences.shape[1]
    sequences = sequences.to(points.device)
    offsets = torch.arange(-hover_context, hover_context + 1, device=points.device)
    stride = 2 * hover_context + 1

    xyz_q = (((points - centers) / xyz_scale[:, None]) * INT16_MAX).round().to(torch.int16)
    h_q = (bilinear / h_scale * INT8_MAX).round().to(torch.int8)
    ctx_pos = (pos.long()[..., None] + offsets).clamp(0, seq_len - 1)
    ctx_seq = seq_idx.long()[..., None].expand(n_samples, m, stride)
    ctx_ids = sequences[ctx_seq, ctx_pos]

    return pl.DataFrame({
        "latent_id": samples["latent_id"],
        "x": xyz_q[..., 0].flatten().cpu(),
        "y": xyz_q[..., 1].flatten().cpu(),
        "z": xyz_q[..., 2].flatten().cpu(),
        "h": h_q.flatten().cpu(),
    }).with_columns(
        pl.Series("context", ctx_ids.flatten(0, 1).cpu(), dtype=pl.Array(pl.UInt32, stride)),
    )


def write_per_latent(directory: pathlib.Path, latents: DataFrame, packed: DataFrame) -> set[int]:
    """Write per-latent feathers + per-latent JSONs. Returns the set of token ids
    referenced by any context window — caller writes the vocab.

    One sub-step of :func:`bae.analysis.atlas.write` (which is the single I/O boundary
    for atlas mutation). Don't call this directly from CLI orchestration; route
    via ``atlas.write`` so the manifest + global tables stay in sync."""
    directory.mkdir(parents=True, exist_ok=True)
    for (k,), group in packed.partition_by("latent_id", as_dict=True, maintain_order=True).items():
        group.drop("latent_id").write_ipc(directory / f"latent_{k:05d}.feather",
                                          compat_level=pl.CompatLevel.oldest())
    for row in latents.iter_rows(named=True):
        k = row["latent_id"]
        (directory / f"latent_{k:05d}.json").write_text(json.dumps({
            "latent_id": k,
            "eigvals": row["eigvals"],
            "h_scale": row["h_scale"],
            "histogram": {"counts": row["hist_counts"], "edges": row["hist_edges"]},
            "origin": row["origin"],
            "neighbours": list(zip(row["neighbour_ids"], row["neighbour_sim"], strict=True)),
        }, indent=2))
    return set(packed["context"].explode().unique().to_list())


def write(out: pathlib.Path, payload: dict) -> None:
    """Single I/O boundary; lay out a fresh atlas at ``out``. Atomic via a sibling
    ``.tmp`` directory: a partial write never appears at the final path, so readers
    see either the previous complete atlas or the new complete one.

    ``payload`` keys: ``latents`` (pl.DataFrame), ``packed`` (pl.DataFrame),
    ``support`` (Tensor), ``umap2`` (Tensor), ``vocab`` (dict), ``meta`` (dict).
    Preserves ``curated.json`` and ``clusters.json`` from any existing atlas at ``out``."""
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    # Carry forward Claude labelling + cluster index from any existing atlas — these
    # are user-edited downstream and shouldn't be lost on a re-bake.
    for name in ("curated.json", "clusters.json"):
        existing = out / name
        if existing.exists():
            shutil.copy(existing, tmp / name)

    write_per_latent(tmp, payload["latents"], payload["packed"])

    payload["latents"].select("latent_id", "density", "eff_rank", "importance").with_columns(
        pl.Series("support", payload["support"], dtype=pl.UInt16),
        pl.Series("umap_x", payload["umap2"][:, 0], dtype=pl.Float32),
        pl.Series("umap_y", payload["umap2"][:, 1], dtype=pl.Float32),
    ).write_ipc(tmp / "index.feather", compat_level=pl.CompatLevel.oldest())
    (tmp / "index.json").write_text(json.dumps(payload["meta"], indent=2))
    (tmp / "vocab.json").write_text(json.dumps(payload["vocab"]))
    if not (tmp / "curated.json").exists():
        (tmp / "curated.json").write_text('{"labels": {}}')
    if not (tmp / "clusters.json").exists():
        (tmp / "clusters.json").write_text("[]")

    # Atomic swap: replace `out` with the freshly-written `tmp` in one rename.
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
