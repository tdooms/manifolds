import plotly.graph_objects as go
import polars as pl
import torch
from einops import einsum, repeat
from plotly.subplots import make_subplots
from tqdm import tqdm


class Manifold:
    """Dashboard for one or many composites, computed in a single pass over the cache.

    ``form`` is ``[d, d]`` or ``[M, d, d]``; ``features`` is a single dict ``{"weights",
    "left", "right", "indices"}`` or a list of M such dicts. Internally everything is
    batched over M: ``self.vals`` is ``[N, M]``, ``self.feats`` is ``[N, M, 3]``. Single-form
    callers index ``[:, 0]``.

    The sampler must be ``CachedSampler.open(path, layer=..., hook_target=...)``; preprocessing
    is delegated to ``autoencoder.preprocess(x)`` (single source of truth with `forward` /
    `loss_fn`). The sampler already zeros the BOS-sink at pos 0 in its yielded mask.

    Right-column panels: eigenvalue spectrum, per-feature Hoyer density (when ``features``),
    per-eigvec contribution distribution `λ_k · v_k²` over the top-3 |λ| eigvecs (surfaces
    cancellation hidden in the signed `xᵀBx` colour), and top tokens in the sample.
    """

    def __init__(self, autoencoder, sampler, tokenizer, form, *, features=None, steps=16, context_window=10):
        forms = form if form.dim() == 3 else form.unsqueeze(0)
        if features is not None:
            if not isinstance(features, list):
                features = [features]
            assert len(features) == forms.size(0), "features must have one entry per form"

        device = sampler.device
        forms_dev = forms.float().to(device)
        M, d, _ = forms_dev.shape

        # Batched eigh in float64 — sparse forms have many repeated zero eigvals which break
        # LAPACK's float32 path. Forms are tiny (d×d), the cast is cheap.
        eigvals, eigvecs = torch.linalg.eigh(forms_dev.double())                # [M, d], [M, d, d]
        top3 = eigvals.abs().topk(3, dim=-1).indices                            # [M, 3]
        bases = eigvecs.gather(2, top3.unsqueeze(1).expand(-1, d, -1)).float()  # [M, d, 3]
        top_eigvals = eigvals.gather(1, top3).float()                           # [M, 3]
        # |B| = V diag(|λ|) Vᵀ — positive-semidefinite "density" form for non-cancelling colour.
        forms_abs_dev = einsum(eigvecs.float(), eigvals.float().abs(), eigvecs.float(),
                               "m a w, m w, m b w -> m a b")

        L_per = [f["left"].to(device).float()  for f in features] if features else None
        R_per = [f["right"].to(device).float() for f in features] if features else None
        l1 = [torch.zeros(L.size(0), device=device) for L in L_per] if features else None
        l2 = [torch.zeros(L.size(0), device=device) for L in L_per] if features else None

        feats, vals, vals_abs, ids, seq_idx, pos, sequences = [], [], [], [], [], [], []
        seq_offset = 0
        for _, (acts, batch) in tqdm(zip(range(steps), sampler), total=steps):
            B, T, _ = acts.shape
            mask = batch['attention_mask'].bool()                               # cache yielded BOS already zeroed
            x = autoencoder.preprocess(acts.float())

            v3      = einsum(x, bases,         "b t a, m a k -> b t m k")
            xtBx    = einsum(x, forms_dev,     x, "b t a, m a c, b t c -> b t m")
            xtAbsBx = einsum(x, forms_abs_dev, x, "b t a, m a c, b t c -> b t m")

            feats.append(v3[mask])
            vals.append(xtBx[mask])
            vals_abs.append(xtAbsBx[mask])
            ids.append(batch['input_ids'][mask])
            seq_idx.append((repeat(torch.arange(B, device=device), "b -> b t", t=T) + seq_offset)[mask])
            pos.append(repeat(torch.arange(T, device=device), "t -> b t", b=B)[mask])
            sequences.append(batch['input_ids'])
            seq_offset += B

            if features:
                for m in range(M):
                    f = ((x @ L_per[m].T) * (x @ R_per[m].T))[mask]
                    l1[m] += f.abs().sum(0)
                    l2[m] += f.square().sum(0)

        self.tokenizer      = tokenizer
        self.context_window = context_window
        self.features       = features
        self.eigvals        = eigvals.float().cpu()                             # [M, d]
        self.top_eigvals    = top_eigvals.cpu()                                 # [M, 3]
        self.bases          = bases.cpu()                                       # [M, d, 3]
        (self.feats, self.vals, self.vals_abs, self.ids, self.seq_idx, self.pos) = (
            torch.cat(t).cpu() for t in (feats, vals, vals_abs, ids, seq_idx, pos)
        )
        self.sequences      = torch.cat(sequences, dim=0).cpu()
        if features:
            denom = self.vals.size(0)**0.5 - 1.0                                # total valid tokens; no GPU sync
            self.densities = [((a / b.sqrt().clamp_min(1e-10) - 1.0) / denom).cpu() for a, b in zip(l1, l2)]

    def to_dataframe(self, idx=0, k=16384, *, color="density"):
        v = (self.vals_abs if color == "density" else self.vals)[:, idx]
        n = min(k, v.numel())
        # Sample by (‖v‖ + mean(‖v‖))⁴ — quartic concentration on far points like ‖v‖⁴, but the
        # mean-shift inside the power gives near-origin points non-trivial weight too (no gaps).
        norms = self.feats[:, idx, :].float().norm(dim=-1)
        inds = torch.multinomial((norms + norms.mean()).pow(4), n, replacement=False)
        feats = self.feats[inds, idx, :].float()

        W, T = self.context_window, self.sequences.size(1)
        offsets = torch.arange(-W, W + 1)
        positions = (self.pos[inds].unsqueeze(1) + offsets).clamp(0, T - 1)
        seqs = self.seq_idx[inds].unsqueeze(1).expand_as(positions)
        ctx_ids = self.sequences[seqs, positions]

        flat = self.tokenizer.convert_ids_to_tokens(ctx_ids.flatten().tolist())
        contexts = [
            "".join(w[:W] + [f"<b>{w[W]}</b>"] + w[W + 1:]).replace('Ġ', ' ').replace('Ċ', ' ⏎ ')
            for w in (flat[i * (2 * W + 1):(i + 1) * (2 * W + 1)] for i in range(n))
        ]
        tokens = [t.replace('Ġ', ' ') for t in self.tokenizer.convert_ids_to_tokens(self.ids[inds].tolist())]
        return pl.DataFrame({
            "x": feats[:, 0], "y": feats[:, 1], "z": feats[:, 2],
            "value": v[inds].float(), "token": tokens, "context": contexts,
        })

    def _arrows(self, idx, n_arrows=16):
        """Top-|D[k,j]| feature axes (l_j+r_j)/‖·‖ projected into the basis, signed by sign(D[k,j])."""
        if self.features is None:
            return None, None
        feat = self.features[idx]
        order   = feat["weights"].abs().argsort(descending=True)[:n_arrows].cpu()
        weights = feat["weights"][order].cpu()
        L       = feat["left"][order].float().cpu()
        R       = feat["right"][order].float().cpu()
        axis    = torch.nn.functional.normalize(L + R, dim=-1)
        arrows  = einsum(axis, self.bases[idx], "n a, a k -> n k") * weights.sign().unsqueeze(-1)
        meta    = list(zip(feat["indices"][order].tolist(), weights.tolist()))
        return arrows, meta

    def __call__(self, idx=0, k=16384, *, title=None, remove_background=False, color="density"):
        df = self.to_dataframe(idx, k, color=color)
        arrows, arrow_meta = self._arrows(idx)

        fig = make_subplots(
            rows=4, cols=2, column_widths=[0.72, 0.28],
            specs=[
                [{"type": "scene", "rowspan": 4}, {"type": "xy"}],
                [None, {"type": "xy"}], [None, {"type": "xy"}], [None, {"type": "xy"}],
            ],
            subplot_titles=("", "eigenvalue spectrum", "per-feature density (Hoyer)",
                            "top-3 eigvec contribution λ·v²", "top tokens in sample"),
            horizontal_spacing=0.05, vertical_spacing=0.06,
        )

        marker = dict(size=3, color=df["value"].to_numpy(), showscale=False,
                      **(dict(colorscale="Blues") if color == "density"
                         else dict(colorscale="RdBu", cmid=0.0)))
        fig.add_trace(go.Scatter3d(
            x=df["x"].to_numpy(), y=df["y"].to_numpy(), z=df["z"].to_numpy(),
            mode="markers", marker=marker,
            text=df["token"].to_list(),
            customdata=df["context"].to_list(),
            hovertemplate="<b>%{text}</b><br>%{customdata}<extra></extra>",
        ), row=1, col=1)

        if arrows is not None:
            radius = df.select("x", "y", "z").to_torch().abs().max().item()
            xs, ys, zs, hovers = [], [], [], []
            for (tx, ty, tz), (j, w) in zip((arrows * radius).tolist(), arrow_meta):
                xs += [0.0, tx, None]
                ys += [0.0, ty, None]
                zs += [0.0, tz, None]
                hovers += [f"feat {j}", f"feat {j} | D[k,j]={w:+.3f}", ""]
            fig.add_trace(go.Scatter3d(
                x=xs, y=ys, z=zs, mode="lines",
                line=dict(color="black", width=4),
                hovertext=hovers, hoverinfo="text", showlegend=False,
            ), row=1, col=1)
            fig.add_trace(go.Scatter3d(
                x=[0], y=[0], z=[0], mode="markers",
                marker=dict(size=10, color="black"),
                hovertemplate="origin<extra></extra>", showlegend=False,
            ), row=1, col=1)

        eig = self.eigvals[idx]
        keep = eig.abs() > 1e-3 * eig.abs().max()
        eig_sorted = eig[keep].sort().values
        fig.add_trace(go.Bar(
            y=eig_sorted.numpy(),
            marker_color=["#d62728" if v > 0 else "#1f77b4" for v in eig_sorted],
            showlegend=False, hovertemplate="λ = %{y:.3f}<extra></extra>",
        ), row=1, col=2)

        if self.features is not None:
            indices = self.features[idx]["indices"]
            fig.add_trace(go.Bar(
                x=[str(int(i)) for i in indices.tolist()], y=self.densities[idx].numpy(),
                marker_color="#2ca02c",
                showlegend=False, hovertemplate="feature %{x}<br>density = %{y:.3f}<extra></extra>",
            ), row=2, col=2)

        # Per-eigvec contribution histograms — surfaces +λ vs −λ engagement that signed xᵀBx hides.
        xyz = df.select("x", "y", "z").to_torch().float()                       # [n, 3]
        lam = self.top_eigvals[idx]                                             # [3]
        contribs = (xyz.square() * lam).numpy()
        palette = ("#9467bd", "#17becf", "#bcbd22")
        for w in range(3):
            fig.add_trace(go.Histogram(
                x=contribs[:, w], name=f"v{w} (λ={float(lam[w]):+.2f})",
                marker_color=palette[w], opacity=0.55,
                hovertemplate="λv² = %{x:.3f}<br>n = %{y}<extra></extra>",
            ), row=3, col=2)

        counts = df["token"].value_counts(sort=True).head(15)
        fig.add_trace(go.Bar(
            x=counts["token"].to_list(), y=counts["count"].to_list(), marker_color="#ff7f0e",
            showlegend=False, hovertemplate="%{x}<br>n = %{y}<extra></extra>",
        ), row=4, col=2)

        fig.update_scenes(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False)
        fig.update_layout(
            title=title, title_x=0.36, title_font_size=14,
            height=900, width=1400, margin=dict(l=0, r=0, t=40 if title else 30, b=20),
            template="plotly_white", barmode="overlay",
            legend=dict(yanchor="top", y=0.46, xanchor="right", x=0.99, font=dict(size=9)),
        )
        fig.update_xaxes(tickangle=-30, tickfont=dict(size=9), row=4, col=2)
        if self.features is not None:
            fig.update_xaxes(title_text="feature index", title_font_size=9, row=2, col=2)
        fig.update_xaxes(title_text="contribution", title_font_size=9, row=3, col=2)
        if remove_background:
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        return fig
