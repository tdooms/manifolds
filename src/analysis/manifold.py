"""3D bilinear-form scatter on cached activations.

Compute is one streaming pass over a ``Cache``. ``forms`` is ``(m, d, d)`` symmetric.
The composite is the unit of analysis; per-feature views were dropped — the eigenvalue
spectrum already captures the bilinear-form structure.

Stored fields (all on the AE's device until plot/dump time):
    feats        (n, m, 3)             top-3-by-|λ| eigvec projections per token
    intensity    (n, m)                xᵀ|B|x ≥ 0 per token — colour signal (|B| = V diag(|λ|) Vᵀ
                                       so xᵀ|B|x is non-negative regardless of B's sign structure)
    row, col     (n,), (n,)            (row, col) into ``sequences`` for hover-context lookup
    sequences    (n_seq, t)            raw input_ids
    eigvals      (m, d)                full spectrum
"""
import json
import pathlib

import polars as pl
import torch
from einops import einsum, repeat
from tqdm import tqdm


class Manifold:
    def __init__(self, autoencoder, cache, forms, *, steps=16):
        device = next(autoencoder.parameters()).device
        forms = forms.float().to(device)

        # |B| = V diag(|λ|) Vᵀ is the PSD form for non-cancelling colour: xᵀ|B|x ≥ 0 always.
        eigvals, eigvecs = torch.linalg.eigh(forms)
        top3 = eigvals.abs().topk(3, dim=-1).indices
        bases = eigvecs.take_along_dim(top3.unsqueeze(1), dim=2)
        forms_intensity = einsum(eigvecs, eigvals.abs(), eigvecs, "m a w, m w, m b w -> m a b")

        feats, intensity, row, col, sequences = [], [], [], [], []
        offset = 0
        for _, (acts, batch) in tqdm(zip(range(steps), cache), total=steps):
            acts = acts.to(device, non_blocking=True)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            b, t, _ = acts.shape
            mask = batch["attention_mask"].bool()
            x = autoencoder.preprocess(acts.float())

            feats.append(einsum(x, bases, "b t a, m a k -> b t m k")[mask])
            intensity.append(einsum(x, forms_intensity, x, "b t a, m a c, b t c -> b t m")[mask])
            col.append(repeat(torch.arange(t, device=device), "t -> b t", b=b)[mask])
            row.append((repeat(torch.arange(b, device=device), "b -> b t", t=t) + offset)[mask])
            sequences.append(batch["input_ids"])
            offset += b

        self.eigvals = eigvals.float()
        self.feats, self.intensity, self.row, self.col = (
            torch.cat(s) for s in (feats, intensity, row, col)
        )
        self.sequences = torch.cat(sequences, dim=0)

    def _sample(self, idx, k):
        """Importance-sample tokens by 3D-norm⁴ (mean-shifted to keep near-origin coverage)."""
        feats = self.feats[:, idx, :].float()
        norms = feats.norm(dim=-1)
        sample = torch.multinomial((norms + norms.mean()).pow(4),
                                   min(k, norms.numel()), replacement=False)
        return sample, feats[sample]

    def dump(self, directory, tokenizer, composite_ids, *, k=16384):
        """Write one ``composite_NNNNN.feather`` (5 cols: x, y, z, intensity, token) + ``.json`` per composite.

        The token is decoded inline from ``sequences[row, col]`` for each sampled position —
        no shared sequence file, no per-composite context window. Hover text is just the token.
        """
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for idx, composite_id in enumerate(composite_ids):
            sample, feats = self._sample(idx, k)
            token_ids = self.sequences[self.row[sample], self.col[sample]].cpu().tolist()
            tokens = [t.replace("Ġ", " ").replace("Ċ", " ⏎ ")
                      for t in tokenizer.convert_ids_to_tokens(token_ids)]
            pl.DataFrame({
                "x": feats[:, 0].cpu(),
                "y": feats[:, 1].cpu(),
                "z": feats[:, 2].cpu(),
                "intensity": self.intensity[sample, idx].float().cpu(),
                "token": tokens,
            }).write_ipc(directory / f"composite_{composite_id:05d}.feather",
                          compat_level=pl.CompatLevel.oldest())

            (directory / f"composite_{composite_id:05d}.json").write_text(json.dumps({
                "composite_id": int(composite_id),
                "eigvals": self.eigvals[idx].cpu().tolist(),
            }, indent=2))
