"""3D bilinear-form scatter on a token-flat cache, streamed once, sampled online.

For each composite k, eigh(B_k) gives the eigvecs; we project x onto the top-3 by |λ| (3D
basis) and color by intensity = xᵀ|B|x ≥ 0 (PSD operator-absolute, no cancellation).

The streaming pass keeps a per-composite weighted reservoir of size k on the GPU
(Efraimidis-Spirakis A-ES, vectorised as a per-step `topk` over `cat([heap_keys, new_keys])`).
No `(n, m, …)` accumulators — memory is O(m · k) regardless of stream length.

Composites are processed in chunks for both eigendecomposition (chunked `eigh` keeps
peak GPU usage bounded) and the inner streaming kernel (each chunk holds its own forms
+ |B| operators while the cache batch streams through).
"""
import json
import pathlib

import polars as pl
import torch
from einops import einsum
from tqdm import tqdm


@torch.no_grad()
def _chunked_eigh(forms, chunk):
    """Top-3-by-|λ| bases, full eigvals, and |B| = U |Λ| Uᵀ — all chunked to bound peak GPU."""
    m, d, _ = forms.shape
    eigvals = forms.new_zeros(m, d)
    bases = forms.new_zeros(m, d, 3)
    abs_forms = forms.new_zeros(m, d, d)
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        ev, U = torch.linalg.eigh(forms[s:e])
        top3 = ev.abs().topk(3, dim=-1).indices
        eigvals[s:e] = ev.float()
        bases[s:e] = U.take_along_dim(top3.unsqueeze(1), dim=2).float()
        abs_forms[s:e] = einsum(U, ev.abs(), U, "m a w, m w, m b w -> m a b").float()
    return eigvals, bases, abs_forms


class Manifold:
    """Online weighted reservoir per composite over a token-flat cache stream.

    Public outputs after construction:
        eigvals       (m, d)             full spectrum per composite
        bases         (m, d, 3)          top-3 |λ| eigvectors per composite (on device)
        feats         (m, k, 3)          sampled-token projections in unit-ball coords
        intensity     (m, k)             sampled-token intensity (raw float)
        seq_idx       (m, k)             provenance for context lookup
        pos           (m, k)             provenance for context lookup
        hist_counts   (m, hist_bins)     histogram of signed h across the full stream
        hist_edges    (hist_bins+1,)     bin edges of the histogram
        h_abs_sum     (m,)               Σ |h| per composite — exact Hoyer numerator
        h_sq_sum      (m,)               Σ h² per composite — exact Hoyer denominator²
        n_tokens      int                total tokens streamed
        forms         (m, d, d)          original bilinear forms, kept on device for similarity
    """

    def __init__(self, autoencoder, cache, forms, *, k=8000, chunk=256,
                 hist_bins=64, hist_range=(-50.0, 50.0), steps=64):
        device = next(autoencoder.parameters()).device
        forms = forms.to(device).float()
        m, d, _ = forms.shape

        eigvals, bases, abs_forms = _chunked_eigh(forms, chunk)

        # Pass 1: mean of the per-composite top-3-projection norm. The legacy
        # importance weight (norm + mean).pow(4) needs the mean upfront.
        mean_acc = forms.new_zeros(m)
        n_acc = 0
        for _, (acts, _, _) in tqdm(zip(range(steps), cache), total=steps, desc="mean-norm"):
            x = acts.to(device, non_blocking=True).float()
            for s in range(0, m, chunk):
                e = min(s + chunk, m)
                feats = einsum(x, bases[s:e], "n a, m a k -> n m k")
                mean_acc[s:e] += feats.norm(dim=-1).sum(dim=0)
            n_acc += x.shape[0]
        mean_norm = (mean_acc / n_acc).clamp_min(1e-8)

        # GPU-resident reservoir: log-space A-ES key u^(1/w) ≡ log(u)/w.
        heap_keys = torch.full((m, k), float("-inf"), device=device)
        heap_feats = torch.zeros((m, k, 3), device=device)
        heap_intensity = torch.zeros((m, k), device=device)
        heap_seq = torch.zeros((m, k), dtype=torch.int32, device=device)
        heap_pos = torch.zeros((m, k), dtype=torch.int32, device=device)

        edges = torch.linspace(hist_range[0], hist_range[1], hist_bins + 1, device=device)
        h_counts = torch.zeros(m, hist_bins, device=device, dtype=torch.int64)
        # Exact Hoyer accumulators (the histogram approximation overcounts magnitude
        # near zero — bin centres are non-zero — and gives wrong density).
        h_abs_sum = torch.zeros(m, device=device)
        h_sq_sum = torch.zeros(m, device=device)
        n_tokens = 0

        for _, (acts, s_idx, p_idx) in tqdm(zip(range(steps), cache), total=steps, desc="reservoir"):
            x = acts.to(device, non_blocking=True).float()
            n = x.shape[0]
            n_tokens += n
            s_idx = s_idx.to(device, non_blocking=True).int()
            p_idx = p_idx.to(device, non_blocking=True).int()

            for cs in range(0, m, chunk):
                ce = min(cs + chunk, m)
                feats = einsum(x, bases[cs:ce], "n a, m a k -> n m k")           # (n, c, 3)
                intensity = einsum(x, abs_forms[cs:ce], x, "n a, m a c, n c -> n m")
                h = einsum(x, forms[cs:ce], x, "n a, m a c, n c -> n m")        # (n, c)

                bin_idx = torch.bucketize(h, edges) - 1
                bin_idx.clamp_(0, hist_bins - 1)
                bin_idx_T = bin_idx.T.contiguous()
                h_counts[cs:ce].scatter_add_(
                    1, bin_idx_T, torch.ones_like(bin_idx_T, dtype=torch.int64))
                h_abs_sum[cs:ce] += h.abs().sum(0)
                h_sq_sum[cs:ce] += h.square().sum(0)

                # A-ES key: log(u) / w (log-space u^(1/w))
                weight = (feats.norm(dim=-1) + mean_norm[cs:ce]).pow(4)
                u = torch.rand(n, ce - cs, device=device).clamp_min(1e-30)
                new_keys = torch.log(u) / weight                                  # (n, c)

                # Top-k merge of the heap and the new candidates per composite.
                cand_keys = torch.cat([heap_keys[cs:ce].T, new_keys], dim=0)     # (k+n, c)
                top_keys, top_idx = cand_keys.topk(k, dim=0)

                cand_feats = torch.cat(
                    [heap_feats[cs:ce].permute(1, 0, 2), feats], dim=0
                )                                                                # (k+n, c, 3)
                cand_intensity = torch.cat([heap_intensity[cs:ce].T, intensity], dim=0)
                new_seq = s_idx[:, None].expand(n, ce - cs)
                new_pos = p_idx[:, None].expand(n, ce - cs)
                cand_seq = torch.cat([heap_seq[cs:ce].T, new_seq], dim=0)
                cand_pos = torch.cat([heap_pos[cs:ce].T, new_pos], dim=0)

                heap_keys[cs:ce] = top_keys.T
                heap_feats[cs:ce] = cand_feats.gather(
                    0, top_idx.unsqueeze(-1).expand(k, ce - cs, 3)
                ).permute(1, 0, 2)
                heap_intensity[cs:ce] = cand_intensity.gather(0, top_idx).T
                heap_seq[cs:ce] = cand_seq.gather(0, top_idx).T
                heap_pos[cs:ce] = cand_pos.gather(0, top_idx).T

        self.eigvals = eigvals.cpu()
        self.bases = bases
        self.feats = heap_feats.cpu()
        self.intensity = heap_intensity.cpu()
        self.seq_idx = heap_seq.cpu()
        self.pos = heap_pos.cpu()
        self.hist_counts = h_counts.cpu()
        self.hist_edges = edges.cpu()
        self.h_abs_sum = h_abs_sum.cpu()
        self.h_sq_sum = h_sq_sum.cpu()
        self.n_tokens = n_tokens
        self.forms = forms

    def dump(self, directory, sequences, composite_ids, *, hover_context=4):
        """Per composite, write feather + JSON. Build the global active vocab as a side effect.

        Returns the set of token ids appearing in any sampled context window — caller
        uses it to write `vocab.json`.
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
            ctx_ids = sequences[ctx_seq, ctx_pos]                                # (k, stride)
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
                    "edges": self.hist_edges.tolist(),
                },
                "origin": origin,
                "intensity_min": float(i_min),
                "intensity_max": float(i_max),
            }, indent=2))

        return active_ids

    def neighbours(self, top=20):
        """Per-composite top-`top` Frobenius-cosine neighbours over `self.forms`."""
        flat = self.forms.flatten(1)
        sim = flat @ flat.T
        norms = flat.norm(dim=-1).clamp_min(1e-12)
        sim = sim / (norms[:, None] * norms[None, :])
        sim.fill_diagonal_(-2.0)
        cos, idx = sim.topk(top, dim=-1)
        return idx.cpu(), cos.cpu()
