"""Diagnose outliers in a composite manifold.

Hunts for: residual-stream outlier channels, pre/post-RMSnorm anomalies,
alignment between outlier channels and the form's top eigvecs, and whether
high-|xᵀBx| tokens are also high-‖x‖² tokens.

    uv run python workspace/transient/diagnose.py 1572

Streams from the existing cache; produces ~10 interactive HTML plots in
``artifacts/diagnostics/composite_<K>/``.
"""
import pathlib, sys

import plotly.express as px
import plotly.graph_objects as go
import torch
from einops import einsum
from transformers import AutoTokenizer

from autoencoders import Autoencoder
from autoencoders.utils import CachedSampler

K = int(sys.argv[1]) if len(sys.argv) > 1 else 1572
N_BATCHES = 32                                                          # 32 × ~8k tokens ≈ 250k

torch.set_grad_enabled(False)
out = pathlib.Path(f"artifacts/diagnostics/composite_{K:05d}")
out.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
ae = Autoencoder.load("Qwen/Qwen3-0.6B-Base", "mixed", layer=18,
                     expansion=12, bottleneck=4, hoyer=0.3).cuda().float()
sampler = CachedSampler.open("_activations/qwen3-0.6b-l18-mlp",
                             layer=ae.config.layer, hook_target=ae.config.hook_target)

D = ae.down.weight.float().cuda()
L = ae.left.weight.float().cuda()
R = ae.right.weight.float().cuda()

nnz = int((D[K].abs() > 1e-10).sum().item())
ind = D[K].abs().argsort(descending=True)[:nnz]
weights = D[K, ind].float()
sym = einsum(weights, L[ind], R[ind], "n, n a, n b -> a b")
form = 0.5 * (sym + sym.T)
eigvals, eigvecs = torch.linalg.eigh(form)
top_inds = eigvals.abs().topk(3).indices
basis = eigvecs[:, top_inds]
print(f"composite {K}: nnz={nnz}; top-3 eigvals = {eigvals[top_inds].tolist()}")

prenorm_sq, postnorm_sq, vals, projs, toks, positions = [], [], [], [], [], []
ch_max_pre = ch_max_post = None

for step, (acts, batch) in zip(range(N_BATCHES), sampler):
    mask = batch["attention_mask"].bool()
    pos = torch.arange(acts.shape[1], device=acts.device).expand(acts.shape[0], -1)
    x_raw = acts.float().flatten(0, -2)[mask.flatten()]                  # (T, d_model)
    x_sq = x_raw.pow(2)
    prenorm_sq.append(x_sq.sum(-1).cpu())
    positions.append(pos.flatten()[mask.flatten()].cpu())

    x = x_raw * x_sq.mean(-1, keepdim=True).rsqrt()                      # RMSnorm
    postnorm_sq.append(x.pow(2).sum(-1).cpu())

    pre_max = x_raw.abs().max(0).values
    post_max = x.abs().max(0).values
    ch_max_pre = pre_max if ch_max_pre is None else torch.maximum(ch_max_pre, pre_max)
    ch_max_post = post_max if ch_max_post is None else torch.maximum(ch_max_post, post_max)

    vals.append(einsum(x, form, x, "t a, a b, t b -> t").cpu())
    projs.append(einsum(x, basis, "t a, a k -> t k").cpu())
    toks.append(batch["input_ids"].flatten()[mask.flatten()].cpu())

prenorm_sq = torch.cat(prenorm_sq)
postnorm_sq = torch.cat(postnorm_sq)
vals = torch.cat(vals)
projs = torch.cat(projs)
toks = torch.cat(toks)
positions = torch.cat(positions)
ch_max_pre = ch_max_pre.cpu()
ch_max_post = ch_max_post.cpu()
d_model = ch_max_pre.numel()
is_pos0 = positions == 0

print(f"N={vals.shape[0]:,} tokens | pre ‖x‖² mean={prenorm_sq.mean():.1f} max={prenorm_sq.max():.1f} "
      f"| post ‖x‖² mean={postnorm_sq.mean():.2f} (expect {d_model}) | |val| max={vals.abs().max():.2f}")
print(f"  pos=0:  N={is_pos0.sum().item():,}  pre ‖x‖² mean={prenorm_sq[is_pos0].mean():.1f}  |val| mean={vals[is_pos0].abs().mean():.2f}")
print(f"  pos≥1:  N={(~is_pos0).sum().item():,}  pre ‖x‖² mean={prenorm_sq[~is_pos0].mean():.1f}  |val| mean={vals[~is_pos0].abs().mean():.2f}")

# 01 — Pre-RMSnorm token norm distribution, pos-0 vs pos-1+
fig = go.Figure()
fig.add_trace(go.Histogram(x=prenorm_sq[~is_pos0], nbinsx=200, name=f"pos≥1 (N={(~is_pos0).sum().item():,})", opacity=0.7))
fig.add_trace(go.Histogram(x=prenorm_sq[is_pos0],  nbinsx=200, name=f"pos=0  (N={is_pos0.sum().item():,})", opacity=0.7))
fig.update_layout(title="01 · Pre-RMSnorm ‖x‖² per token, split by position",
                  xaxis_title="‖x‖²", barmode="overlay", yaxis_type="log")
fig.write_html(out / "01_prenorm_token_norms.html", include_plotlyjs="cdn")

# 02 — Per-channel max magnitude (pre-RMSnorm), sorted
px.line(y=ch_max_pre.sort(descending=True).values, log_y=True,
        title=f"02 · Pre-RMSnorm per-channel max |x_i|, sorted (d_model={d_model})",
        labels={"y": "max |x_i| across tokens", "index": "channel rank"}
        ).write_html(out / "02_prenorm_channel_max.html", include_plotlyjs="cdn")

# 03 — Post-RMSnorm token norm sanity (must be exactly d_model)
px.histogram(x=postnorm_sq, nbins=200,
             title=f"03 · Post-RMSnorm ‖x‖² (must equal d_model={d_model} exactly)",
             labels={"x": "‖x‖²"}).write_html(out / "03_postnorm_token_norms.html", include_plotlyjs="cdn")

# 04 — Per-channel max magnitude (post-RMSnorm), sorted
px.line(y=ch_max_post.sort(descending=True).values, log_y=True,
        title=f"04 · Post-RMSnorm per-channel max |x_i|, sorted",
        labels={"y": "max |x_i| across tokens", "index": "channel rank"}
        ).write_html(out / "04_postnorm_channel_max.html", include_plotlyjs="cdn")

# 05 — Form B_K spectrum
px.line(y=eigvals.abs().sort(descending=True).values.cpu(), log_y=True,
        title=f"05 · Form B_{K} eigenvalue spectrum (|λ|, sorted)",
        labels={"y": "|λ|", "index": "eigvec rank"}
        ).write_html(out / "05_form_spectrum.html", include_plotlyjs="cdn")

# 06 — Composite activation distribution, pos-0 vs pos-1+
fig = go.Figure()
fig.add_trace(go.Histogram(x=vals[~is_pos0], nbinsx=200, name="pos≥1", opacity=0.7))
fig.add_trace(go.Histogram(x=vals[is_pos0],  nbinsx=200, name="pos=0",  opacity=0.7))
fig.update_layout(title=f"06 · x^T B_{K} x distribution, split by position",
                  xaxis_title="x^T B x", barmode="overlay", yaxis_type="log")
fig.write_html(out / "06_composite_distribution.html", include_plotlyjs="cdn")

# 07 — Are composite outliers also pre-RMSnorm ‖x‖² outliers?
top_outliers = vals.abs().argsort(descending=True)[:512]
fig = go.Figure()
fig.add_trace(go.Scattergl(x=prenorm_sq, y=vals.abs(), mode="markers",
                           marker=dict(size=2, opacity=0.3, color="steelblue"),
                           name="all tokens", hoverinfo="skip"))
fig.add_trace(go.Scattergl(x=prenorm_sq[top_outliers], y=vals[top_outliers].abs(),
                           mode="markers", marker=dict(size=6, color="red"),
                           text=[tokenizer.decode([t.item()]) for t in toks[top_outliers]],
                           hovertemplate="‖x‖²=%{x:.1f}<br>|val|=%{y:.2f}<br>tok=%{text}<extra></extra>",
                           name="top-512 |val|"))
fig.update_layout(title="07 · Composite outliers vs pre-RMSnorm ‖x‖²",
                  xaxis_title="pre-RMSnorm ‖x‖²", yaxis_title="|x^T B x|", height=600)
fig.write_html(out / "07_outlier_correlation.html", include_plotlyjs="cdn")

# 08 — Top eigvec components alignment with d_model channels
top_eig = eigvecs[:, top_inds[0]].cpu()
order = top_eig.abs().sort(descending=True).indices
fig = go.Figure()
fig.add_trace(go.Bar(y=top_eig[order].abs(), name="|eigvec component|"))
fig.add_trace(go.Bar(y=(ch_max_post[order] / ch_max_post.max()), name="channel-max (normed)", opacity=0.5))
fig.update_layout(title=f"08 · Top eigvec of B_{K} (sorted by |component|) with channel-max overlay",
                  barmode="overlay", xaxis_title="rank by |eigvec component|", height=400)
fig.write_html(out / "08_eigvec_channel_alignment.html", include_plotlyjs="cdn")

# 09 — Per-channel scatter: post-RMSnorm channel max vs |top eigvec component|
fig = px.scatter(x=ch_max_post, y=top_eig.abs(),
                 hover_data={"channel": list(range(d_model))},
                 title=f"09 · Per-channel: post-RMSnorm max |x_i| vs |top eigvec(B_{K}) component|",
                 labels={"x": "post-RMSnorm channel max", "y": "|top eigvec component|"})
fig.write_html(out / "09_eigvec_vs_channel_outlier.html", include_plotlyjs="cdn")

# 10 — Eigvec projection histograms (top-3 axes), pos-0 vs pos-1+
fig = go.Figure()
for k in range(3):
    fig.add_trace(go.Histogram(x=projs[~is_pos0, k], nbinsx=200, opacity=0.4,
                               name=f"axis {k} pos≥1 (λ={eigvals[top_inds[k]]:+.2f})"))
    fig.add_trace(go.Histogram(x=projs[is_pos0,  k], nbinsx=200, opacity=0.7,
                               name=f"axis {k} pos=0",
                               marker=dict(line=dict(width=1, color="black"))))
fig.update_layout(title=f"10 · Top-3 eigvec projections of x onto B_{K}'s axes, split by position",
                  barmode="overlay", yaxis_type="log", xaxis_title="(eigvec_k · x)", height=500)
fig.write_html(out / "10_eigvec_projections.html", include_plotlyjs="cdn")

# 11 — Pre-RMSnorm ‖x‖² as a function of in-sequence position
fig = px.scatter(x=positions, y=prenorm_sq, opacity=0.05, render_mode="webgl",
                 title="11 · Pre-RMSnorm ‖x‖² vs in-sequence position",
                 labels={"x": "position in sequence", "y": "‖x‖²"})
fig.write_html(out / "11_norm_vs_position.html", include_plotlyjs="cdn")

# Console: top outlier tokens
print(f"\ntop 40 tokens by |x^T B_{K} x|:")
top = vals.abs().topk(40)
for v, idx in zip(top.values.tolist(), top.indices.tolist()):
    tok = tokenizer.decode([toks[idx].item()])
    print(f"  |val|={v:8.2f}  ‖x‖²_raw={prenorm_sq[idx]:8.1f}  tok={tok!r}")

print(f"\nplots in {out}/")
