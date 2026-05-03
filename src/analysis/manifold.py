"""3D bilinear-form scatter via top-K eigenrepresentation, streamed once.

Spec
----
Each composite's bilinear form ``B_k`` is a sum of ``nnz_per[k]`` symmetrised
rank-2 outer products. Storing the top-K eigvec/val pair (K=64) is *exact*
(rank(B_k) ≤ 2·nnz_per[k] < K at our sparsity), not an approximation.

Caller contract — composites passed in are **alive**:
    * ``l_top`` has at least one nonzero entry per row (rank ≥ 1)
    * ``u_top[:, :, :3]`` is non-degenerate (mean(‖proj[:3]‖) > 0)

Under that contract, no stats are zero anywhere in the pipeline, so the only
defensive code is a ``clamp_min`` at points where the spec allows the value
to be exactly zero numerically (e.g. ``i_max == i_min`` over a 8K reservoir
sample is mathematically possible if all sampled tokens collide on intensity).

For each token ``x`` and composite ``k``:
    proj_k         = U_topk^T x                                    (K-dim)
    h_k            = Σ_a Λ_k[a] · proj_k[a]²                       (signed)
    intensity_k    = Σ_a |Λ_k[a]| · proj_k[a]²                     (PSD, no cancel)
    feats_k        = proj_k[:3]                                    (top-3 dirs)

The constructor runs two passes over the cache: pass 1 collects per-composite
stats (h_min/max for histogram bins, ‖feats‖ mean for the A-ES weight, Hoyer
numerator/denominator); pass 2 maintains a GPU-resident weighted reservoir of
size k per composite (Efraimidis–Spirakis A-ES) and bins h.

Neighbours are computed in the top-K basis via
    ⟨B_i, B_j⟩_F = Σ_a Σ_b Λ_i[a] Λ_j[b] (u_i[a]ᵀ u_j[b])²
which costs O(m² · K²) — fast enough to bake into the constructor.
"""
import itertools
import json
import pathlib
from collections.abc import Callable

import polars as pl
import torch
from einops import einsum
from tqdm import tqdm

from autoencoders.paths import composite_feather, composite_json


@torch.no_grad()
def topk_eigh(forms: torch.Tensor, K: int, chunk: int = 256):
    """Top-K |eigvec/val| pairs from a stacked symmetric forms tensor ``(m, d, d)``,
    computed chunk-by-chunk so the eigh never sees more than ``chunk`` matrices at once.
    """
    return _topk_eigh_chunked(lambda s, e: forms[s:e], forms.shape[0], K, chunk,
                              device=forms.device)


@torch.no_grad()
def topk_eigh_chunked(forms_fn: Callable, m: int, K: int, chunk: int = 256, *,
                      device: torch.device):
    """Same as :func:`topk_eigh`, but the forms tensor is materialised on demand: ``forms_fn(s, e)``
    yields the chunk ``forms[s:e]``. Used when the full ``(m, d, d)`` would not fit on the device.
    """
    return _topk_eigh_chunked(forms_fn, m, K, chunk, device=device)


def _topk_eigh_chunked(forms_fn: Callable, m: int, K: int, chunk: int, *, device):
    d = forms_fn(0, 1).shape[1]                                             # one-element probe for d
    eigvals = torch.zeros(m, d, device=device)
    u_top = torch.zeros(m, d, K, device=device)
    l_top = torch.zeros(m, K, device=device)
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        forms = forms_fn(s, e)
        ev, eigvecs = torch.linalg.eigh(forms)
        eigvals[s:e] = ev.float()
        idx = ev.abs().topk(K, dim=-1).indices
        u_top[s:e] = eigvecs.take_along_dim(idx.unsqueeze(1), dim=2).float()
        l_top[s:e] = ev.gather(-1, idx).float()
        del forms, ev, eigvecs
    return eigvals, u_top, l_top


class Manifold:
    """Online weighted reservoir per composite over a token-flat cache stream.

    Public outputs (all on CPU after construction unless noted):
        eigvals     (m, d)            full spectrum per composite
        feats       (m, k, 3)         sampled-token top-3 projections
        h           (m, k)            sampled-token signed bilinear value xᵀBx
        seq_idx     (m, k)            provenance for context lookup
        pos         (m, k)            provenance for context lookup
        hist_counts (m, hist_bins)    histogram of signed h across the full stream
        hist_edges  (m, hist_bins+1)  per-composite
        h_abs_sum   (m,)              Σ |h| per composite — exact Hoyer numerator
        h_sq_sum    (m,)              Σ h² per composite — exact Hoyer denominator²
        n_tokens    int
        nbr_idx     (m, neighbours_top)   neighbour ids per composite, descending cosine
        nbr_cos     (m, neighbours_top)   cosines
    """

    def __init__(self, autoencoder, cache, u_top, l_top, eigvals,
                 *, k=8000, chunk=256, steps=64, neighbours_top=20, hist_bins=64):
        device = next(autoencoder.parameters()).device
        u_top = u_top.to(device).float()
        l_top = l_top.to(device).float()
        m, _d, _k = u_top.shape

        h_min = torch.full((m,), float("inf"), device=device)
        h_max = torch.full((m,), float("-inf"), device=device)
        h_sq_sum = torch.zeros(m, device=device)
        h_abs_sum = torch.zeros(m, device=device)
        intensity_sum = torch.zeros(m, device=device)                              # for A-ES weight floor
        n_tokens = 0
        for acts, _, _ in tqdm(itertools.islice(cache, steps), total=steps, desc="stats"):
            x = acts.to(device, non_blocking=True).float()
            n_tokens += x.shape[0]
            for cs in range(0, m, chunk):
                ce = min(cs + chunk, m)
                proj = einsum(x, u_top[cs:ce], "n a, m a k -> n m k")
                lam = l_top[cs:ce]
                h = einsum(proj, lam, proj, "n m k, m k, n m k -> n m")
                intensity = einsum(proj, lam.abs(), proj, "n m k, m k, n m k -> n m")
                h_min[cs:ce] = torch.minimum(h_min[cs:ce], h.amin(0))
                h_max[cs:ce] = torch.maximum(h_max[cs:ce], h.amax(0))
                h_sq_sum[cs:ce] += h.square().sum(0)
                h_abs_sum[cs:ce] += h.abs().sum(0)
                intensity_sum[cs:ce] += intensity.sum(0)
        mean_intensity = (intensity_sum / n_tokens).clamp_min(1e-8)

        edges = torch.linspace(0, 1, hist_bins + 1, device=device).unsqueeze(0)
        edges = h_min.unsqueeze(1) + edges * (h_max - h_min).unsqueeze(1)
        bin_step = ((h_max - h_min) / hist_bins).clamp_min(1e-12)

        kept_keys = torch.full((m, k), float("-inf"), device=device)
        kept_feats = torch.zeros((m, k, 3), device=device)
        kept_h = torch.zeros((m, k), device=device)
        kept_seq = torch.zeros((m, k), dtype=torch.int32, device=device)
        kept_pos = torch.zeros((m, k), dtype=torch.int32, device=device)
        h_counts = torch.zeros(m, hist_bins, device=device, dtype=torch.int64)

        for acts, s_idx, p_idx in tqdm(itertools.islice(cache, steps), total=steps, desc="reservoir"):
            x = acts.to(device, non_blocking=True).float()
            s_idx = s_idx.to(device, non_blocking=True).int()
            p_idx = p_idx.to(device, non_blocking=True).int()
            n = x.shape[0]
            for cs in range(0, m, chunk):
                ce = min(cs + chunk, m)
                proj = einsum(x, u_top[cs:ce], "n a, m a k -> n m k")               # (n, c, K)
                lam = l_top[cs:ce]
                h = einsum(proj, lam, proj, "n m k, m k, n m k -> n m")            # signed xᵀBx
                intensity = einsum(proj, lam.abs(), proj, "n m k, m k, n m k -> n m")  # xᵀ|B|x ≥ 0
                feats = proj[:, :, :3]                                              # top-3 by |λ|

                bin_idx = ((h - h_min[cs:ce]) / bin_step[cs:ce]).long().clamp(0, hist_bins - 1).T.contiguous()
                h_counts[cs:ce].scatter_add_(
                    1, bin_idx, torch.ones_like(bin_idx, dtype=torch.int64))

                # A-ES weight: intensity² with a mean floor. Biases sampling
                # toward tokens that activate the form's eigenstructure (any
                # direction), regardless of sign-cancellation in `h`.
                weight = (intensity + mean_intensity[cs:ce]).square()
                new_keys = torch.rand(n, ce - cs, device=device).log() / weight     # (n, c)

                cand_keys = torch.cat([kept_keys[cs:ce].T, new_keys], dim=0)        # (k+n, c)
                top_keys, top_idx = cand_keys.topk(k, dim=0)
                cand_feats = torch.cat(
                    [kept_feats[cs:ce].permute(1, 0, 2), feats], dim=0)
                cand_h = torch.cat([kept_h[cs:ce].T, h], dim=0)
                ns = s_idx[:, None].expand(n, ce - cs)
                np_ = p_idx[:, None].expand(n, ce - cs)
                cand_seq = torch.cat([kept_seq[cs:ce].T, ns], dim=0)
                cand_pos = torch.cat([kept_pos[cs:ce].T, np_], dim=0)

                kept_keys[cs:ce] = top_keys.T
                kept_feats[cs:ce] = cand_feats.gather(
                    0, top_idx.unsqueeze(-1).expand(k, ce - cs, 3)).permute(1, 0, 2)
                kept_h[cs:ce] = cand_h.gather(0, top_idx).T
                kept_seq[cs:ce] = cand_seq.gather(0, top_idx).T
                kept_pos[cs:ce] = cand_pos.gather(0, top_idx).T

        # Neighbours via rank-truncated Grassmann cosine — ‖U_iᵀU_j‖²_F over only
        # the nonzero-eigval directions, normalised by √(rank_i · rank_j). Pure
        # subspace overlap, eigvalue magnitudes don't enter; truncating to actual
        # rank stops noise eigvecs (top-K is overprovisioned) from diluting the
        # signal across pairs.
        mask = (l_top.abs() > 1e-6).float()
        ranks = mask.sum(dim=-1).clamp_min(1)
        sim = torch.empty(m, m, device=device)
        for i in range(0, m, chunk):
            ie = min(i + chunk, m)
            for j in range(i, m, chunk):
                je = min(j + chunk, m)
                overlap = einsum(u_top[i:ie], u_top[j:je], "i d a, j d b -> i j a b")
                block = einsum(mask[i:ie], overlap.square(), mask[j:je],
                               "i a, i j a b, j b -> i j")
                sim[i:ie, j:je] = block
                if i != j:
                    sim[j:je, i:ie] = block.T
                del overlap, block
        sim /= (ranks[:, None] * ranks[None, :]).sqrt()
        # Top by |similarity| — subspace overlap is symmetric in sign and
        # anti-aligned features are still informative neighbours. Mask self
        # in the abs view so it never wins the topk.
        abs_sim = sim.abs()
        abs_sim.fill_diagonal_(-1.0)
        nbr_idx = abs_sim.topk(neighbours_top, dim=-1).indices
        nbr_cos = sim.gather(1, nbr_idx)
        del sim, abs_sim, mask, ranks

        self.eigvals = eigvals.cpu()
        self.feats = kept_feats.cpu()
        self.h = kept_h.cpu()
        self.seq_idx = kept_seq.cpu()
        self.pos = kept_pos.cpu()
        self.hist_counts = h_counts.cpu()
        self.hist_edges = edges.cpu()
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
            h = self.h[idx]
            seq_idx = self.seq_idx[idx].long()
            pos = self.pos[idx].long()

            center = feats.mean(0)
            centered = feats - center
            radius = max(centered.norm(dim=-1).amax().item(), 1e-12)
            origin = (-center / radius).tolist()
            xyz_q = (centered / radius * 32767).round().short()

            # Signed quantization: int8 in [-127, 127], normalized by max|h|.
            # Frontend reads `h_q / 127 * h_scale` for the actual signed value,
            # or just `h_q / 127` ∈ [-1, 1] for a diverging colormap.
            h_scale = max(h.abs().amax().item(), 1e-12)
            h_q = (h / h_scale * 127).round().to(torch.int8)

            ctx_pos = (pos[:, None] + offsets[None, :]).clamp(0, seq_len - 1)
            ctx_seq = seq_idx[:, None].expand(-1, stride)
            ctx_ids = sequences[ctx_seq, ctx_pos]
            active_ids.update(ctx_ids.flatten().tolist())

            pl.DataFrame({
                "x": xyz_q[:, 0],
                "y": xyz_q[:, 1],
                "z": xyz_q[:, 2],
                "h": h_q,
                "context": pl.Series("context", ctx_ids.int().tolist(),
                                     dtype=pl.Array(pl.UInt32, stride)),
            }).write_ipc(composite_feather(directory, composite_id),
                          compat_level=pl.CompatLevel.oldest())

            composite_json(directory, composite_id).write_text(json.dumps({
                "composite_id": int(composite_id),
                "eigvals": self.eigvals[idx].tolist(),                  # full spectrum, eigh-ascending
                "histogram": {
                    "counts": self.hist_counts[idx].tolist(),
                    "edges": self.hist_edges[idx].tolist(),
                },
                "origin": origin,
                "h_scale": float(h_scale),
                # Subspace-cosine neighbours, descending by |sim|. K = len(list); not encoded
                # in the field name so K can change without the contract lying.
                "neighbours": [
                    [int(composite_ids[j]), float(c)]
                    for j, c in zip(self.nbr_idx[idx].tolist(), self.nbr_cos[idx].tolist())
                ],
            }, indent=2))

        return active_ids
