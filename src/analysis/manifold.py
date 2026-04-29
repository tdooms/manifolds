"""3D bilinear-form scatter via top-K eigenrepresentation, streamed once.

Each composite's bilinear form ``B_k`` is a sum of ``nnz_per[k]`` symmetrised rank-2
outer products, so its rank is bounded by ``2·nnz_per[k]`` — at our sparsity that's
~32. Storing the top-K eigvec/val pair (K=64) is *exact*, not an approximation, and
shrinks the GPU footprint from O(m·d²) → O(m·d·K) — the difference between OOM and
fitting in a few GB at m=8000 alive composites.

For each token ``x`` and composite ``k``:
    proj_k         = U_topk^T x                                    (K-dim)
    h_k            = Σ_a Λ_k[a] · proj_k[a]²                       (signed)
    intensity_k    = Σ_a |Λ_k[a]| · proj_k[a]²                     (PSD, no cancel)
    feats_k        = proj_k[:3]                                    (top-3 dirs)

The streaming pass maintains a per-composite **weighted reservoir** of size k on the
GPU (Efraimidis–Spirakis A-ES) — no ``(n, m, …)`` accumulator over the full stream.
Importance weight is ``(‖feats‖ + mean_norm).pow(4)`` matching the legacy `multinomial`
sampler; ``mean_norm`` is estimated from the first cache batch (warm-up) instead of a
separate 64-step pre-pass.

Frobenius-cosine neighbours are computed in the same top-K basis via
    ⟨B_i, B_j⟩_F = Σ_a Σ_b Λ_i[a] Λ_j[b] (u_i[a]ᵀ u_j[b])²
which costs O(m² · K²) — fast enough to bake into the constructor.
"""
import json
import pathlib

import polars as pl
import torch
from einops import einsum
from tqdm import tqdm


@torch.no_grad()
def topK_eigh(forms_chunked, K, chunk=256):
    """Top-K eigvecs/vals from a (m, d, d) symmetric forms tensor, computed in
    chunks so the (m, d, d) input never has to fit on a single device. The
    forms argument can either be the full tensor or a callable ``forms_chunked(s, e)``
    yielding the slice ``forms[s:e]`` on demand (used by render.py to avoid
    materialising the full m·d² tensor at scale).
    """
    if callable(forms_chunked):
        # Shape probe via a single-element slice
        sample = forms_chunked(0, 1)
        m_total = forms_chunked.m
        d = sample.shape[1]
        device = sample.device
        del sample
    else:
        m_total, d, _ = forms_chunked.shape
        device = forms_chunked.device

    eigvals = torch.zeros(m_total, d, device=device)
    Utop = torch.zeros(m_total, d, K, device=device)
    Ltop = torch.zeros(m_total, K, device=device)
    for s in range(0, m_total, chunk):
        e = min(s + chunk, m_total)
        F = forms_chunked(s, e) if callable(forms_chunked) else forms_chunked[s:e]
        ev, U = torch.linalg.eigh(F)
        eigvals[s:e] = ev.float()
        idx = ev.abs().topk(K, dim=-1).indices
        Utop[s:e] = U.take_along_dim(idx.unsqueeze(1), dim=2).float()
        Ltop[s:e] = ev.gather(-1, idx).float()
        del F, ev, U
    return eigvals, Utop, Ltop


class Manifold:
    """Online weighted reservoir per composite over a token-flat cache stream.

    Public outputs (all on CPU after construction unless noted):
        eigvals     (m, d)            full spectrum per composite
        feats       (m, k, 3)         sampled-token top-3 projections
        intensity   (m, k)            sampled-token intensity (raw)
        seq_idx     (m, k)            provenance for context lookup
        pos         (m, k)            provenance for context lookup
        hist_counts (m, hist_bins)    histogram of signed h across the full stream
        hist_edges  (m, hist_bins+1)  per-composite, since h scales vary widely
        h_abs_sum   (m,)              Σ |h| per composite — exact Hoyer numerator
        h_sq_sum    (m,)              Σ h² per composite — exact Hoyer denominator²
        n_tokens    int
        nbr_idx     (m, neighbours_top)   neighbour ids per composite, descending cosine
        nbr_cos     (m, neighbours_top)   cosines
    """

    def __init__(self, autoencoder, cache, Utop, Ltop, eigvals,
                 *, k=8000, chunk=256, steps=64, neighbours_top=20, hist_bins=64):
        device = next(autoencoder.parameters()).device
        Utop = Utop.to(device).float()
        Ltop = Ltop.to(device).float()
        m, d, K = Utop.shape

        # Pass 1 — range scan. Per-composite (h_min, h_max) for histogram edges
        # and mean(‖feats‖) for A-ES weight. Avoids the histogram-clipping piles
        # that a global hardcoded range produces; activation scales vary widely
        # between composites (some peak at 1, others at 100s).
        h_min = torch.full((m,), float("inf"), device=device)
        h_max = torch.full((m,), float("-inf"), device=device)
        mean_norm = torch.zeros(m, device=device)
        n_seen = 0
        for _, (acts, _, _) in tqdm(zip(range(steps), iter(cache)),
                                    total=steps, desc="range scan"):
            x = acts.to(device, non_blocking=True).float()
            n_seen += x.shape[0]
            for cs in range(0, m, chunk):
                ce = min(cs + chunk, m)
                proj = einsum(x, Utop[cs:ce], "n a, m a k -> n m k")
                h = einsum(proj, Ltop[cs:ce], proj, "n m k, m k, n m k -> n m")
                h_min[cs:ce] = torch.minimum(h_min[cs:ce], h.amin(0))
                h_max[cs:ce] = torch.maximum(h_max[cs:ce], h.amax(0))
                mean_norm[cs:ce] += proj[:, :, :3].norm(dim=-1).sum(0)
        mean_norm = (mean_norm / n_seen).clamp_min(1e-8)

        # Tiny pad so amax falls strictly inside the last bin (prevents
        # ``bucketize`` from spilling the maximum into an out-of-range bin).
        h_pad = (h_max - h_min).clamp_min(1e-6) * 0.001
        hist_lo = h_min - h_pad
        hist_hi = h_max + h_pad
        edges = torch.linspace(0, 1, hist_bins + 1, device=device).unsqueeze(0)
        edges = hist_lo.unsqueeze(1) + edges * (hist_hi - hist_lo).unsqueeze(1)   # (m, B+1)
        bin_step = (hist_hi - hist_lo) / hist_bins                                # (m,)

        # Pass 2 — reservoir + accumulators + binning.
        heap_keys = torch.full((m, k), float("-inf"), device=device)
        heap_feats = torch.zeros((m, k, 3), device=device)
        heap_intensity = torch.zeros((m, k), device=device)
        heap_seq = torch.zeros((m, k), dtype=torch.int32, device=device)
        heap_pos = torch.zeros((m, k), dtype=torch.int32, device=device)
        h_counts = torch.zeros(m, hist_bins, device=device, dtype=torch.int64)
        h_abs_sum = torch.zeros(m, device=device)
        h_sq_sum = torch.zeros(m, device=device)
        n_tokens = 0

        for _, (acts, s_idx, p_idx) in tqdm(zip(range(steps), iter(cache)),
                                            total=steps, desc="reservoir"):
            x = acts.to(device, non_blocking=True).float()
            s_idx = s_idx.to(device, non_blocking=True).int()
            p_idx = p_idx.to(device, non_blocking=True).int()
            n = x.shape[0]
            n_tokens += n
            for cs in range(0, m, chunk):
                ce = min(cs + chunk, m)
                proj = einsum(x, Utop[cs:ce], "n a, m a k -> n m k")               # (n, c, K)
                L = Ltop[cs:ce]
                h = einsum(proj, L, proj, "n m k, m k, n m k -> n m")              # signed
                intensity = einsum(proj, L.abs(), proj, "n m k, m k, n m k -> n m")
                feats = proj[:, :, :3]                                              # top-3 by |λ|

                bin_idx = ((h - hist_lo[cs:ce]) / bin_step[cs:ce]).long().clamp(0, hist_bins - 1).T.contiguous()
                h_counts[cs:ce].scatter_add_(
                    1, bin_idx, torch.ones_like(bin_idx, dtype=torch.int64))
                h_abs_sum[cs:ce] += h.abs().sum(0)
                h_sq_sum[cs:ce] += h.square().sum(0)

                weight = (feats.norm(dim=-1) + mean_norm[cs:ce]).pow(4)
                u = torch.rand(n, ce - cs, device=device).clamp_min(1e-30)
                new_keys = torch.log(u) / weight                                    # (n, c)

                cand_keys = torch.cat([heap_keys[cs:ce].T, new_keys], dim=0)        # (k+n, c)
                top_keys, top_idx = cand_keys.topk(k, dim=0)
                cand_feats = torch.cat(
                    [heap_feats[cs:ce].permute(1, 0, 2), feats], dim=0)
                cand_intensity = torch.cat([heap_intensity[cs:ce].T, intensity], dim=0)
                ns = s_idx[:, None].expand(n, ce - cs)
                np_ = p_idx[:, None].expand(n, ce - cs)
                cand_seq = torch.cat([heap_seq[cs:ce].T, ns], dim=0)
                cand_pos = torch.cat([heap_pos[cs:ce].T, np_], dim=0)

                heap_keys[cs:ce] = top_keys.T
                heap_feats[cs:ce] = cand_feats.gather(
                    0, top_idx.unsqueeze(-1).expand(k, ce - cs, 3)).permute(1, 0, 2)
                heap_intensity[cs:ce] = cand_intensity.gather(0, top_idx).T
                heap_seq[cs:ce] = cand_seq.gather(0, top_idx).T
                heap_pos[cs:ce] = cand_pos.gather(0, top_idx).T

        # Neighbours via top-K Frobenius cosine.
        # ⟨B_i, B_j⟩_F = Σ_a Σ_b Λ_i[a] Λ_j[b] (u_i[a]ᵀ u_j[b])², chunked to bound peak.
        norms = Ltop.square().sum(dim=-1).sqrt().clamp_min(1e-12)
        sim = torch.empty(m, m, device=device)
        for i in range(0, m, chunk):
            ie = min(i + chunk, m)
            for j in range(i, m, chunk):
                je = min(j + chunk, m)
                M = einsum(Utop[i:ie], Utop[j:je], "i d a, j d b -> i j a b")
                block = einsum(Ltop[i:ie], M.square(), Ltop[j:je],
                               "i a, i j a b, j b -> i j")
                sim[i:ie, j:je] = block
                if i != j:
                    sim[j:je, i:ie] = block.T
                del M, block
        sim /= (norms[:, None] * norms[None, :])
        sim.fill_diagonal_(-2.0)
        nbr_cos, nbr_idx = sim.topk(neighbours_top, dim=-1)
        del sim, norms

        self.eigvals = eigvals.cpu()
        self.feats = heap_feats.cpu()
        self.intensity = heap_intensity.cpu()
        self.seq_idx = heap_seq.cpu()
        self.pos = heap_pos.cpu()
        self.hist_counts = h_counts.cpu()
        self.hist_edges = edges.cpu()                                              # (m, B+1)
        self.h_abs_sum = h_abs_sum.cpu()
        self.h_sq_sum = h_sq_sum.cpu()
        self.n_tokens = n_tokens
        self.nbr_idx = nbr_idx.cpu()
        self.nbr_cos = nbr_cos.cpu()

    def dump(self, directory, sequences, composite_ids, *, hover_context=4):
        """Per composite, write feather + JSON. Returns the set of token ids that
        appear in any sampled context window — caller writes them into vocab.json.
        """
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        seq_len = sequences.shape[1]
        stride = 2 * hover_context + 1
        offsets = torch.arange(-hover_context, hover_context + 1)

        active_ids: set[int] = set()
        for idx, composite_id in enumerate(tqdm(composite_ids, desc="dump")):
            feats = self.feats[idx]
            intensity = self.intensity[idx]
            seq_idx = self.seq_idx[idx].long()
            pos = self.pos[idx].long()

            centre = feats.mean(0)
            centred = feats - centre
            radius = max(centred.norm(dim=-1).amax().item(), 1e-12)
            origin = (-centre / radius).tolist()
            xyz_q = (centred / radius * 32767).round().clamp(-32767, 32767).short()

            i_min, i_max = intensity.amin().item(), intensity.amax().item()
            i_range = max(i_max - i_min, 1e-12)
            intensity_q = ((intensity - i_min) / i_range * 255).round().clamp(0, 255).to(torch.uint8)

            ctx_pos = (pos[:, None] + offsets[None, :]).clamp(0, seq_len - 1)
            ctx_seq = seq_idx[:, None].expand(-1, stride)
            ctx_ids = sequences[ctx_seq, ctx_pos]
            active_ids.update(ctx_ids.flatten().tolist())

            pl.DataFrame({
                "x": xyz_q[:, 0],
                "y": xyz_q[:, 1],
                "z": xyz_q[:, 2],
                "intensity": intensity_q,
                "context": pl.Series("context", ctx_ids.int().tolist(),
                                     dtype=pl.Array(pl.UInt32, stride)),
            }).write_ipc(directory / f"composite_{composite_id:05d}.feather",
                          compat_level=pl.CompatLevel.oldest())

            ev = self.eigvals[idx]
            top32 = ev.abs().topk(min(32, ev.numel())).indices
            eigvals_top = ev[top32].sort(descending=True).values

            (directory / f"composite_{composite_id:05d}.json").write_text(json.dumps({
                "composite_id": int(composite_id),
                "eigvals_top": eigvals_top.tolist(),
                "histogram": {
                    "counts": self.hist_counts[idx].tolist(),
                    "edges": self.hist_edges[idx].tolist(),
                },
                "origin": origin,
                "intensity_min": float(i_min),
                "intensity_max": float(i_max),
                "neighbours_top20": [
                    [int(composite_ids[j]), float(c)]
                    for j, c in zip(self.nbr_idx[idx].tolist(), self.nbr_cos[idx].tolist())
                ],
            }, indent=2))

        return active_ids
