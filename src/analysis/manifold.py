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

    def dump(self, directory, sequences, tokenizer, composite_ids, *, k=16384, hist_bins=64):
        """Per composite, write a feather of sampled-token coords + a JSON of population stats.

        ``sequences``: ``(n_seqs, sequence_length)`` int32 source token IDs (typically
        ``cache.sequences``). Token text is resolved here as ``sequences[seq_idx, pos]`` →
        tokenizer decode; nothing is duplicated per token in the cache itself.

        Per-composite JSON adds a histogram of the signed activation ``h_k`` across the full
        streamed cache pass (not the importance-sampled subset) so the dashboard can show the
        composite's firing distribution.
        """
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for idx, composite_id in enumerate(composite_ids):
            sample, feats = self._sample(idx, k)
            seq_idx = self.seq_idx[sample].cpu()
            pos = self.pos[sample].cpu()
            tokens = [t.replace("Ġ", " ").replace("Ċ", " ⏎ ")
                      for t in tokenizer.convert_ids_to_tokens(sequences[seq_idx.long(), pos.long()].tolist())]
            pl.DataFrame({
                "x": feats[:, 0].cpu(),
                "y": feats[:, 1].cpu(),
                "z": feats[:, 2].cpu(),
                "intensity": self.intensity[sample, idx].float().cpu(),
                "token": tokens,
                "seq_idx": seq_idx,
                "pos": pos,
            }).write_ipc(directory / f"composite_{composite_id:05d}.feather",
                          compat_level=pl.CompatLevel.oldest())

            counts, edges = torch.histogram(self.h[:, idx].cpu(), bins=hist_bins)
            (directory / f"composite_{composite_id:05d}.json").write_text(json.dumps({
                "composite_id": int(composite_id),
                "eigvals": self.eigvals[idx].cpu().tolist(),
                "histogram": {"counts": counts.tolist(), "edges": edges.tolist()},
            }, indent=2))
