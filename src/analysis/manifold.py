"""3D bilinear-form scatter on token-flat cache. ``forms`` is ``(m, d, d)`` symmetric.

For each composite k, eigh(B_k) gives the eigvecs; we project x onto the top-3 by |λ| (3D
basis) and color by intensity = xᵀ|B|x ≥ 0 (PSD operator-absolute, no cancellation).

Stored fields (kept on AE's device until dump):
    h          (n, m)     xᵀ B x per token — the signed composite activation
    feats      (n, m, 3)  top-3-by-|λ| eigvec projections per token
    intensity  (n, m)     xᵀ|B|x per token — non-negative colour signal
    seq_idx    (n,)       global sequence index in the seeded source stream
    pos        (n,)       within-sequence position
    eigvals    (m, d)     full spectrum
"""
import json
import pathlib

import numpy as np
import polars as pl
import torch
from einops import einsum
from tqdm import tqdm


def _decode(tokenizer, ids):
    """Tokenizer artifacts → readable: ``Ġ`` = leading space, ``Ċ`` = newline."""
    return [t.replace("Ġ", " ").replace("Ċ", " ⏎ ")
            for t in tokenizer.convert_ids_to_tokens(ids)]


class Manifold:
    def __init__(self, autoencoder, cache, forms, *, steps):
        device = next(autoencoder.parameters()).device
        forms = forms.float().to(device)

        eigvals, eigvecs = torch.linalg.eigh(forms)
        top3 = eigvals.abs().topk(3, dim=-1).indices
        bases = eigvecs.take_along_dim(top3.unsqueeze(1), dim=2)
        forms_intensity = einsum(eigvecs, eigvals.abs(), eigvecs, "m a w, m w, m b w -> m a b")

        feats, intensity, h_acc, seq_idx, pos = [], [], [], [], []
        for _, (acts, s, p) in tqdm(zip(range(steps), cache), total=steps):
            x = acts.to(device, non_blocking=True).float()
            feats.append(einsum(x, bases, "n a, m a k -> n m k"))
            intensity.append(einsum(x, forms_intensity, x, "n a, m a c, n c -> n m"))
            h_acc.append(einsum(x, forms, x, "n a, m a c, n c -> n m"))
            seq_idx.append(s.to(device, non_blocking=True))
            pos.append(p.to(device, non_blocking=True))

        self.eigvals = eigvals.float()
        self.feats, self.intensity, self.h, self.seq_idx, self.pos = (
            torch.cat(t) for t in (feats, intensity, h_acc, seq_idx, pos)
        )

    def _sample(self, idx, k):
        """Importance-sample tokens by 3D-norm⁴ (mean-shifted to keep near-origin coverage)."""
        feats = self.feats[:, idx, :].float()
        norms = feats.norm(dim=-1)
        sample = torch.multinomial((norms + norms.mean()).pow(4),
                                   min(k, norms.numel()), replacement=False)
        return sample, feats[sample]

    def dump(self, directory, sequences, tokenizer, composite_ids,
             *, k=16384, hist_bins=64, top_k=32, context=10, hover_context=5):
        """Per composite, write a quantized feather, a sister context buffer, and a JSON.

        Wire format:
          ``composite_NNNNN.feather``: int16 xyz (centred + unit-ball scaled here),
              uint8 intensity rescaled into ``[intensity_min, intensity_max]``.
          ``composite_NNNNN_ctx.bin``: flat uint16 buffer, length ``k * (2·hover_context+1)``,
              indices into per-composite ``vocab``. Centre token at ``stride >> 1``.
          ``composite_NNNNN.json``: eigvals, vocab, origin (data-zero in unit-ball coords),
              intensity range, signed-h histogram, top-K tokens with ±context surroundings.
        """
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        seq_len = sequences.shape[1]

        for idx, composite_id in enumerate(composite_ids):
            sample, feats = self._sample(idx, k)
            seq_idx = self.seq_idx[sample].cpu().long()
            pos = self.pos[sample].cpu().long()
            intensity = self.intensity[sample, idx].float().cpu()

            # Centre on the centroid + scale to unit max-radius so the frontend can
            # render every composite identically with no per-load geometry math.
            centre = feats.mean(0)
            centred = feats - centre
            radius = max(centred.norm(dim=-1).amax().item(), 1e-12)
            unit = centred / radius
            origin = (-centre / radius).cpu().tolist()                          # data zero in unit-ball coords
            xyz_q = (unit * 32767).round().clamp(-32767, 32767).short().cpu().numpy()

            i_min, i_max = intensity.amin().item(), intensity.amax().item()
            i_range = max(i_max - i_min, 1e-12)
            intensity_q = ((intensity - i_min) / i_range * 255).round().clamp(0, 255).to(torch.uint8).numpy()

            # Per-row hover context: ±hover_context tokens around each sample, packed
            # into a sister `*_ctx.bin` (flat uint16) — keeps the feather minimal and
            # sidesteps Arrow's nested-list types in JS.
            stride = 2 * hover_context + 1
            offsets = torch.arange(-hover_context, hover_context + 1)
            ctx_pos = (pos[:, None] + offsets[None, :]).clamp(0, seq_len - 1)
            ctx_seq = seq_idx[:, None].expand(-1, stride)
            ctx_strings = _decode(tokenizer, sequences[ctx_seq, ctx_pos].flatten().tolist())
            vocab, codes_flat = np.unique(ctx_strings, return_inverse=True)
            assert len(vocab) < 65536, f"context vocab > uint16 ({len(vocab)})"
            codes_2d = codes_flat.astype(np.uint16).reshape(-1, stride)

            pl.DataFrame({
                "x": xyz_q[:, 0],
                "y": xyz_q[:, 1],
                "z": xyz_q[:, 2],
                "intensity": intensity_q,
            }).write_ipc(directory / f"composite_{composite_id:05d}.feather",
                          compat_level=pl.CompatLevel.oldest())
            (directory / f"composite_{composite_id:05d}_ctx.bin").write_bytes(codes_2d.tobytes())

            # Histogram across the full streamed cache (not the importance-sampled subset).
            counts, edges = torch.histogram(self.h[:, idx].cpu(), bins=hist_bins)

            # Top-K tokens by intensity, each with ±context surrounding tokens.
            full_intensity = self.intensity[:, idx].cpu()
            top = full_intensity.topk(min(top_k, full_intensity.numel())).indices
            top_seq = self.seq_idx[top].cpu().long().tolist()
            top_pos = self.pos[top].cpu().long().tolist()
            top_vals = full_intensity[top].tolist()
            top_payload = []
            for s, p, val in zip(top_seq, top_pos, top_vals):
                lo, hi = max(0, p - context), min(seq_len, p + context + 1)
                ctx = _decode(tokenizer, sequences[s, lo:hi].tolist())
                top_payload.append({"intensity": float(val), "context": ctx, "center": int(p - lo)})

            (directory / f"composite_{composite_id:05d}.json").write_text(json.dumps({
                "composite_id": int(composite_id),
                "eigvals": self.eigvals[idx].cpu().tolist(),
                "histogram": {"counts": counts.tolist(), "edges": edges.tolist()},
                "vocab": vocab.tolist(),
                "context_stride": int(stride),
                "origin": origin,
                "intensity_min": float(i_min),
                "intensity_max": float(i_max),
                "top": top_payload,
            }, indent=2))
