"""3D bilinear-form scatter on cached activations + four diagnostic side panels.

Compute is one streaming pass; render samples then builds plotly. ``forms`` is ``(m, d, d)``
symmetric; ``features`` is a list of ``m`` dicts with keys ``weights, left, right, indices``.
No singleton wrapping in the class — caller passes exact shapes.

Stored fields (all on ``sampler.device`` until plot time):
    feats        (n, m, 3)        top-3-by-|λ| eigvec projections per token
    vals         (n, m)            signed xᵀBx per token (used for the math invariants tests)
    vals_abs     (n, m)            xᵀ|B|x per token — the colour signal (no cancellation)
    ids          (n,)              firing token id
    row          (n,)              which sequence (row in self.sequences) the token belongs to
    col          (n,)              column within that sequence
    sequences    (n_seq, t)        raw input_ids for hover-context windows
    bases        (m, d, 3)         the 3D basis: top-3-|λ| eigvecs of each form
    eigvals      (m, d)            full spectrum (for the spectrum panel)
    top_eigvals  (m, 3)            the eigenvalues at the basis directions (for cancellation panel)
    densities    list[(n_features,)]  per-composite Hoyer density of constituent features
"""
from collections import Counter

import plotly.graph_objects as go
import torch
from einops import einsum, repeat
from plotly.subplots import make_subplots
from tqdm import tqdm


class Manifold:
    def __init__(self, autoencoder, sampler, forms, features, *, steps=16):
        device = sampler.device
        forms = forms.float().to(device)
        _, d, _ = forms.shape

        # Eigendecompose in fp64 (sparse forms have repeated zero eigvals).
        # |B| = V diag(|λ|) Vᵀ is the PSD form for non-cancelling colour: xᵀ|B|x ≥ 0 always.
        eigvals, eigvecs = torch.linalg.eigh(forms.double())
        top3        = eigvals.abs().topk(3, dim=-1).indices
        bases       = eigvecs.gather(2, top3.unsqueeze(1).expand(-1, d, -1)).float()
        top_eigvals = eigvals.gather(1, top3).float()
        forms_abs   = einsum(eigvecs.float(), eigvals.abs().float(), eigvecs.float(),
                             "m a w, m w, m b w -> m a b")

        lefts   = [f["left"].to(device).float()  for f in features]
        rights  = [f["right"].to(device).float() for f in features]
        sum_abs = [torch.zeros(left.size(0), device=device) for left in lefts]
        sum_sq  = [torch.zeros(left.size(0), device=device) for left in lefts]

        feats, vals, vals_abs, ids, row, col, sequences = [], [], [], [], [], [], []
        offset = 0
        for _, (acts, batch) in tqdm(zip(range(steps), sampler), total=steps):
            b, t, _ = acts.shape
            mask = batch["attention_mask"].bool()
            x = autoencoder.preprocess(acts.float())

            feats.append(   einsum(x, bases,     "b t a, m a k -> b t m k")[mask])
            vals.append(    einsum(x, forms,     x, "b t a, m a c, b t c -> b t m")[mask])
            vals_abs.append(einsum(x, forms_abs, x, "b t a, m a c, b t c -> b t m")[mask])
            ids.append(     batch["input_ids"][mask])
            col.append(     repeat(torch.arange(t, device=device), "t -> b t", b=b)[mask])
            row.append(    (repeat(torch.arange(b, device=device), "b -> b t", t=t) + offset)[mask])
            sequences.append(batch["input_ids"])
            offset += b

            for i, (left, right) in enumerate(zip(lefts, rights)):
                f = ((x @ left.T) * (x @ right.T))[mask]
                sum_abs[i] += f.abs().sum(0)
                sum_sq[i]  += f.square().sum(0)

        self.features    = features
        self.bases       = bases
        self.top_eigvals = top_eigvals
        self.eigvals     = eigvals.float()
        self.feats, self.vals, self.vals_abs, self.ids, self.row, self.col = (
            torch.cat(s) for s in (feats, vals, vals_abs, ids, row, col)
        )
        self.sequences = torch.cat(sequences, dim=0)
        denom = self.vals.size(0)**0.5 - 1.0
        self.densities = [(a / b.sqrt().clamp_min(1e-10) - 1.0) / denom for a, b in zip(sum_abs, sum_sq)]

    def _sample(self, idx, k):
        """Importance-sample tokens by 3D-norm⁴ (mean-shifted to keep near-origin coverage)."""
        feats = self.feats[:, idx, :].float()
        norms = feats.norm(dim=-1)
        sample = torch.multinomial((norms + norms.mean()).pow(4),
                                   min(k, norms.numel()), replacement=False)
        return sample, feats[sample]

    def _hover(self, sample, tokenizer, window):
        """Token + ±window-context strings for each sampled position. Tokenizer-bound, returns Python lists."""
        cols = (self.col[sample, None] + torch.arange(-window, window + 1, device=self.col.device)
                ).clamp(0, self.sequences.size(1) - 1)
        rows = self.row[sample, None].expand_as(cols)
        flat = tokenizer.convert_ids_to_tokens(self.sequences[rows, cols].cpu().flatten().tolist())
        windows = [flat[i * (2 * window + 1):(i + 1) * (2 * window + 1)] for i in range(len(sample))]
        contexts = ["".join([*w[:window], f"<b>{w[window]}</b>", *w[window + 1:]])
                          .replace("Ġ", " ").replace("Ċ", " ⏎ ") for w in windows]
        tokens = [w[window].replace("Ġ", " ") for w in windows]
        return tokens, contexts

    def _arrows(self, idx, n_arrows):
        """Top-|D[k,j]| feature axes (l_j+r_j)/‖·‖ projected onto the basis, signed by sign(D[k,j])."""
        feat    = self.features[idx]
        order   = feat["weights"].abs().argsort(descending=True)[:n_arrows]
        weights = feat["weights"][order]
        axis    = torch.nn.functional.normalize(feat["left"][order].float()
                                              + feat["right"][order].float(), dim=-1)
        arrows  = einsum(axis, self.bases[idx], "n a, a k -> n k") * weights.sign()[:, None]
        nan     = torch.full_like(arrows, float("nan"))
        segs    = torch.stack([torch.zeros_like(arrows), arrows, nan], dim=1).flatten(0, 1)
        labels  = [f"feat {j} | D={w:+.3f}"
                   for j, w in zip(feat["indices"][order].tolist(), weights.tolist())]
        hovers  = [s for label in labels for s in (label, label, "")]
        return segs, hovers

    def __call__(self, idx, tokenizer, *, k=16384, window=10, n_arrows=16, title=None):
        sample, feats   = self._sample(idx, k)
        tokens, contexts = self._hover(sample, tokenizer, window)
        segs, arrow_hov = self._arrows(idx, n_arrows)
        segs = segs * feats.abs().max()                                     # scale arrows to cloud radius

        v        = self.vals_abs[sample, idx].float()                       # always density colour
        eig      = self.eigvals[idx]
        spectrum = eig[eig.abs() > 1e-3 * eig.abs().max()].sort().values
        lam      = self.top_eigvals[idx]
        live     = (lam.abs() > 1e-3 * lam.abs().max()).tolist()            # skip rank-deficient axes
        contribs = feats.square() * lam
        top_15   = Counter(tokens).most_common(15)

        fig = make_subplots(
            rows=4, cols=2, column_widths=[0.72, 0.28],
            specs=[[{"type": "scene", "rowspan": 4}, {"type": "xy"}],
                   [None, {"type": "xy"}], [None, {"type": "xy"}], [None, {"type": "xy"}]],
            subplot_titles=("", "eigenvalue spectrum", "per-feature density (Hoyer)",
                            "top-3 eigvec contribution λ·v²", "top tokens in sample"),
            horizontal_spacing=0.05, vertical_spacing=0.06,
        )
        fig.add_trace(go.Scatter3d(
            x=feats[:, 0].cpu(), y=feats[:, 1].cpu(), z=feats[:, 2].cpu(), mode="markers",
            marker=dict(size=3, color=v.cpu(), colorscale="Blues", showscale=False),
            text=tokens, customdata=contexts,
            hovertemplate="<b>%{text}</b><br>%{customdata}<extra></extra>",
        ), row=1, col=1)
        fig.add_trace(go.Scatter3d(
            x=segs[:, 0].cpu(), y=segs[:, 1].cpu(), z=segs[:, 2].cpu(), mode="lines",
            line=dict(color="black", width=4),
            hovertext=arrow_hov, hoverinfo="text", showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0], mode="markers", marker=dict(size=10, color="black"),
            hovertemplate="origin<extra></extra>", showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            y=spectrum.cpu(),
            marker_color=["#d62728" if e > 0 else "#1f77b4" for e in spectrum.tolist()],
            showlegend=False, hovertemplate="λ = %{y:.3f}<extra></extra>",
        ), row=1, col=2)
        fig.add_trace(go.Bar(
            x=[str(int(j)) for j in self.features[idx]["indices"].tolist()],
            y=self.densities[idx].cpu(), marker_color="#2ca02c", showlegend=False,
            hovertemplate="feature %{x}<br>density = %{y:.3f}<extra></extra>",
        ), row=2, col=2)
        for w, alive in enumerate(live):
            if not alive:
                continue                                                    # don't plot a flat-zero histogram
            fig.add_trace(go.Histogram(
                x=contribs[:, w].cpu(), name=f"v{w} (λ={lam[w].item():+.2f})",
                marker_color=("#9467bd", "#17becf", "#bcbd22")[w], opacity=0.55,
                hovertemplate="λv² = %{x:.3f}<br>n = %{y}<extra></extra>",
            ), row=3, col=2)
        fig.add_trace(go.Bar(
            x=[t for t, _ in top_15], y=[n for _, n in top_15],
            marker_color="#ff7f0e", showlegend=False,
            hovertemplate="%{x}<br>n = %{y}<extra></extra>",
        ), row=4, col=2)

        fig.update_scenes(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False)
        fig.update_xaxes(title_text="feature index", title_font_size=9, row=2, col=2)
        fig.update_xaxes(title_text="contribution",  title_font_size=9, row=3, col=2)
        fig.update_xaxes(tickangle=-30, tickfont=dict(size=9), row=4, col=2)
        fig.update_layout(
            title=title, title_x=0.36, title_font_size=14,
            height=900, width=1400, margin=dict(l=0, r=0, t=40 if title else 30, b=20),
            template="plotly_white", barmode="overlay",
            legend=dict(yanchor="top", y=0.46, xanchor="right", x=0.99, font=dict(size=9)),
        )
        return fig
