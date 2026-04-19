"""Manifold discovery, taking the geometry seriously.

Pipeline:
  1. Compute per-feature kurtosis over a dataset slice.
  2. Estimate the universal direction μ̂ shared across composites' top eigvecs;
     build the projector P = I − μ̂μ̂ᵀ.  (Removes structural noise from every form.)
  3. Per composite k, compute form-shape score:
        score_k = μ_k · σ_k · (1 + δ_k)
       where
        μ_k = D-weighted mean of feature kurtoses  (selectivity content)
        σ_k = top-3 |λ| / Σ|λ|     after  P B P    (3-D capture-fraction)
        δ_k ∈ [0, 8/9]             from top-3 signature   (Sylvester indefiniteness)
  4. Shortlist top-50; for each, project the activations onto top-3 (μ̂-projected) eigvecs.
     Compute Levina–Bickel intrinsic dim, cov-eigvalue ratios, Hopkins on the cloud.
  5. Re-rank by  score_k · (3 − ID_k) · multimodality_k  → render top-10 as 3-D scatter.

Run:    python -m workspace.manifolds
Output: artifacts/manifolds/{summary.csv, <rank>_composite_<k>.html}
"""
import json
import pathlib

import numpy as np
import pandas as pd
import plotly.express as px
import torch
from datasets import Dataset, load_dataset
from safetensors.torch import load_model
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from autoencoders.base import Autoencoder, Config
from autoencoders.utils import Hooked, Input

WEIGHTS  = "_weights/qwen3-0.6b-base/mixed-v2-l18-x16-b2-h10"
MODEL    = "Qwen/Qwen3-0.6B-Base"
DATASET  = ("HuggingFaceFW/fineweb-edu", "sample-10BT")
N_DOCS   = 2**11
SEQ_LEN  = 128
BATCH    = 16
K_SHORTLIST = 50
N_RENDER    = 10
N_PTS    = 2**14
TOP_BY_H = 1024            # "manifold" tokens for ID / cov / multimodality stats
T_CHUNK  = 4096
OUT_DIR  = pathlib.Path("artifacts/manifolds")
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- small helpers --------------------------------------------------

def collect(model, hooked, ds):
    A, I, O, M = [], [], [], []
    for batch in tqdm(ds.iter(batch_size=BATCH), total=N_DOCS // BATCH, desc="LLM"):
        b = {k: v.to(DEVICE)[..., :SEQ_LEN] for k, v in batch.items() if k in ("input_ids", "attention_mask")}
        out, acts = hooked(**b, output=True)
        A.append(acts.float().flatten(0, 1).cpu())
        I.append(b["input_ids"].flatten(0, 1).cpu())
        O.append(out.logits.argmax(-1).flatten(0, 1).cpu())
        M.append(b["attention_mask"].flatten(0, 1).cpu())
    keep = torch.cat(M).bool()
    acts = torch.cat(A)[keep]
    inp  = torch.cat(I)[keep]
    pred = torch.cat(O)[keep]
    acts = acts * acts.square().mean(-1, keepdim=True).rsqrt()
    return torch.cat([torch.ones_like(acts[:, :1]), acts], dim=1).to(DEVICE), inp, pred


def feature_kurt(acts_aug, L, R):
    T = acts_aug.shape[0]; d_f = L.shape[0]
    s = [torch.zeros(d_f, device=DEVICE) for _ in range(4)]
    for t0 in tqdm(range(0, T, T_CHUNK), desc="kurt"):
        a = acts_aug[t0:t0 + T_CHUNK]
        f = (a @ L.T) * (a @ R.T)
        s[0] += f.sum(0); s[1] += f.pow(2).sum(0); s[2] += f.pow(3).sum(0); s[3] += f.pow(4).sum(0)
    m1, m2, m3, m4 = (sk / T for sk in s)
    var = (m2 - m1.pow(2)).clamp(min=1e-12)
    m4c = m4 - 4 * m1 * m3 + 6 * m1.pow(2) * m2 - 3 * m1.pow(4)
    return m4c / var.pow(2) - 3


def levina_bickel_id(pts: torch.Tensor, k: int = 10) -> float:
    """k-NN MLE intrinsic-dim estimator (Levina–Bickel 2005, eq 4).

    For each point i: m̂_k(i) = (k−1) / Σ_{j=1..k−1} log(T_k(i) / T_j(i)).
    Global: mean of m̂_k(i) over points.
    """
    if pts.shape[0] < k + 2:
        return float("nan")
    d = torch.cdist(pts, pts)
    d.fill_diagonal_(float("inf"))
    nn, _ = d.topk(k, largest=False)                                       # (n, k) k smallest
    log_ratio = torch.log(nn[:, k - 1:k] / nn[:, :k - 1].clamp(min=1e-12)) # (n, k-1)
    local_id = (k - 1) / log_ratio.sum(dim=1).clamp(min=1e-12)             # (n,)
    return float(local_id.mean())


def hopkins(pts: torch.Tensor, n_samples: int = 200) -> float:
    """Hopkins statistic ∈ [0, 1]; 0.5 = uniform, → 1 = clustered, → 0 = regular grid."""
    n, d = pts.shape
    if n < n_samples * 2:
        return float("nan")
    rng = np.random.default_rng(0)
    sub = pts[torch.tensor(rng.choice(n, size=n_samples, replace=False))]
    box = pts.max(0).values - pts.min(0).values
    rand = pts.min(0).values + box * torch.rand(n_samples, d)
    d_pts  = torch.cdist(sub,  pts).topk(2, largest=False).values[:, 1]   # nearest *other* point
    d_rand = torch.cdist(rand, pts).topk(1, largest=False).values[:, 0]
    return float(d_rand.sum() / (d_rand.sum() + d_pts.sum()))


def cluster_form_components(L, R, D_row):
    """B = Σ_j D_row[j] · (l_j r_jᵀ + r_j l_jᵀ)/2 — full composite form."""
    B = (L * D_row[:, None]).T @ R
    return 0.5 * (B + B.T)


def signed_h(v_proj, evs_top):
    """h(x) = x⊤ B x  using top-3 eigvecs only (signed; sign drives the colouring)."""
    return (v_proj.pow(2) * evs_top).sum(-1)


# ---------- main pipeline --------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)

    # AE weights
    cfg = Config(**json.load(open(f"{WEIGHTS}/config.json")))
    ae = Autoencoder._subclasses[("mixed", 2)](cfg).to(DEVICE)
    load_model(ae, f"{WEIGHTS}/model.safetensors", strict=False)
    D = ae.down.weight.detach().float()                                          # (d_c, d_f)
    L = torch.cat([ae.left.bias.detach()[:, None],  ae.left.weight.detach()],  dim=1).float()
    R = torch.cat([ae.right.bias.detach()[:, None], ae.right.weight.detach()], dim=1).float()
    d_c, d_f = D.shape
    n = L.shape[1]
    print(f"loaded {WEIGHTS}: d_c={d_c}, d_f={d_f}, n={n}")

    # LLM activations
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype="auto", device_map=DEVICE)
    tokenize = lambda b: tokenizer(b["text"], truncation=True, padding=True, max_length=SEQ_LEN)
    raw = load_dataset(*DATASET, split="train", streaming=True).with_format("torch")
    ds = Dataset.from_list(list(raw.take(N_DOCS))).with_format("torch").map(tokenize, batched=True)
    hooked = Hooked(model, Input(model.model.layers[cfg.layer].mlp))
    acts_aug, inp, pred = collect(model, hooked, ds)
    del model, hooked; torch.cuda.empty_cache()
    T = acts_aug.shape[0]
    print(f"{T} unpadded tokens × {n}")

    # 1. per-feature kurtosis
    kurt = feature_kurt(acts_aug, L, R)
    finite = torch.isfinite(kurt)
    print(f"feature kurt: median={kurt[finite].median():.0f}  p99={kurt[finite].quantile(0.99):.0f}  max={kurt[finite].max():.0f}")

    # 2. Universal SUBSPACE estimated *empirically* from random composites' top eigvecs,
    # not from B_univ (which has no spectral gap). For 32 random composites, eigh,
    # collect top-3 eigvecs each → PCA → leading directions = the structural-noise
    # subspace shared across composites. Project them out for every form.
    MU_DIM = 12
    print("estimating universal subspace empirically ...")
    rng_idx = torch.randperm(d_c)[:32].tolist()
    sample_eigvecs = []
    for k in rng_idx:
        B = cluster_form_components(L, R, D[k])
        ev, vc = torch.linalg.eigh(B)
        sample_eigvecs.append(vc[:, ev.abs().argsort(descending=True)[:5]])
    E_sample = torch.cat(sample_eigvecs, dim=1)                       # (n, 32*5)
    # PCA: leading right-singular-vectors of E_sample = directions where many top eigvecs lie
    U_pca, S_pca, _ = torch.linalg.svd(E_sample, full_matrices=False)
    V_mu = U_pca[:, :MU_DIM]
    P = torch.eye(n, device=DEVICE) - V_mu @ V_mu.T
    print(f"  PCA singular values of {E_sample.shape[1]} sampled top-eigvecs: top-{MU_DIM+2} = {S_pca[:MU_DIM+2].tolist()}")
    print(f"  projecting out {MU_DIM} empirical universal directions")

    # 3. per-composite scoring
    print(f"per-composite scoring ({d_c} eigh's) ...")
    mu_k = (D.abs() @ kurt) / D.abs().sum(-1).clamp(min=1e-9)         # (d_c,)
    sigma_k = torch.empty(d_c, device=DEVICE)
    delta_k = torch.empty(d_c, device=DEVICE)
    eigvals_top = torch.empty(d_c, 3, device=DEVICE)
    eigvecs_top = torch.empty(d_c, n, 3, device=DEVICE)

    for k in tqdm(range(d_c), desc="eigh"):
        B = cluster_form_components(L, R, D[k])
        Bp = P @ B @ P                                                # μ̂-projected form
        evs, vecs = torch.linalg.eigh(Bp)
        order = evs.abs().argsort(descending=True)
        eigvals_top[k] = evs[order[:3]]
        eigvecs_top[k] = vecs[:, order[:3]]
        sigma_k[k] = evs[order[:3]].abs().sum() / evs.abs().sum().clamp(min=1e-9)
        sg = eigvals_top[k].sign()
        n_pos = int((sg > 0).sum())
        n_neg = int((sg < 0).sum())
        delta_k[k] = 4.0 * n_pos * n_neg / 9.0

    score_k = mu_k * sigma_k * (1.0 + delta_k)
    print(f"score components:")
    print(f"  μ_k    median={mu_k.median():.0f}      p99={mu_k.quantile(0.99):.0f}      max={mu_k.max():.0f}")
    print(f"  σ_k    median={sigma_k.median():.3f}    p99={sigma_k.quantile(0.99):.3f}    max={sigma_k.max():.3f}")
    print(f"  δ_k>0  fraction={float((delta_k > 0).float().mean()):.2%}")
    print(f"  score  median={score_k.median():.1f}    p99={score_k.quantile(0.99):.1f}    max={score_k.max():.1f}")

    shortlist = score_k.argsort(descending=True)[:K_SHORTLIST].tolist()

    # 3b. anti-alignment regression test on the shortlist
    E = torch.stack([eigvecs_top[k][:, 0] for k in shortlist])
    flip = E.gather(1, E.abs().argmax(1, keepdim=True)).sign()
    E = E * flip
    C = (E @ E.T).abs()
    off = (C - torch.eye(K_SHORTLIST, device=DEVICE)).flatten()
    print(f"top-1 eigvec |cos| across shortlist (after μ̂-projection): "
          f"median={off.median():.3f}  max={off.max():.3f}  (random ≈ {(2/(3.14159*n))**0.5:.3f})")

    # 4. cloud statistics on the shortlist
    print(f"projecting + cloud stats on {K_SHORTLIST} candidates ...")
    rows = []
    for k in tqdm(shortlist, desc="cloud"):
        v = (acts_aug @ eigvecs_top[k]).cpu()                          # (T, 3)
        h = signed_h(v, eigvals_top[k].cpu())                          # (T,)
        # restrict cloud stats to "manifold tokens" (top |h|)
        top_idx = h.abs().topk(min(TOP_BY_H, T)).indices
        v_top = v[top_idx]
        # cov-eigvalue anisotropy
        v_c = v_top - v_top.mean(0)
        cov_evs = torch.linalg.eigvalsh(v_c.T @ v_c).flip(0)            # descending
        cov_evs = cov_evs.clamp(min=1e-12)
        s2_s1 = (cov_evs[1] / cov_evs[0]).item()
        s3_s1 = (cov_evs[2] / cov_evs[0]).item()
        # Levina-Bickel intrinsic dim
        idim = levina_bickel_id(v_top.float(), k=10)
        # Hopkins
        hop = hopkins(v_top.float())
        rows.append(dict(k=int(k), score=float(score_k[k]),
                         mu_k=float(mu_k[k]), sigma_k=float(sigma_k[k]), delta_k=float(delta_k[k]),
                         s2_s1=s2_s1, s3_s1=s3_s1, intrinsic_dim=idim, hopkins=hop))

    df = pd.DataFrame(rows)
    print("\ncloud-quality stats on shortlist:")
    print(df.describe()[["s2_s1", "s3_s1", "intrinsic_dim", "hopkins"]].to_string())
    # Soft filter: keep clouds that aren't collapsed lines and aren't saturated blobs
    df_keep = df[(df.s2_s1 > 0.10) & (df.s3_s1 < 0.85) & df.intrinsic_dim.between(0.8, 2.9)]
    if len(df_keep) < N_RENDER:
        print(f"only {len(df_keep)} pass strict filter; falling back to top by score for the rest")
        df_keep = df.sort_values("score", ascending=False)
    df = df_keep.copy()
    df["final"] = df.score * (3 - df.intrinsic_dim).clip(lower=0.05) * df.hopkins.fillna(0.5)
    df = df.sort_values("final", ascending=False).reset_index(drop=True)
    print(f"after cloud filter + score combine: {len(df)} candidates")

    # 5. render top-N
    rng = torch.Generator().manual_seed(0)
    final_rows = []
    for rank, row in df.head(N_RENDER).iterrows():
        k = int(row["k"])
        v = (acts_aug @ eigvecs_top[k]).cpu()
        h = signed_h(v, eigvals_top[k].cpu())
        weights = h.abs().pow(0.5) + 1e-12
        n_pts = min(N_PTS, T)
        idx = torch.multinomial(weights, n_pts, replacement=False, generator=rng)
        in_t  = tokenizer.convert_ids_to_tokens(inp[idx].tolist())
        out_t = tokenizer.convert_ids_to_tokens(pred[idx].tolist())
        labels = [(a + " → " + b).replace("Ġ", " ") for a, b in zip(in_t, out_t)]

        sig = (int((eigvals_top[k] > 0).sum()), int((eigvals_top[k] < 0).sum()))
        title = (f"composite {k} | μ_k={row['mu_k']:.0f} σ_k={row['sigma_k']:.2f} "
                 f"sig={sig} ID={row['intrinsic_dim']:.2f} σ₂/σ₁={row['s2_s1']:.2f}")
        fig = px.scatter_3d(
            pd.DataFrame(dict(x=v[idx, 0].numpy(), y=v[idx, 1].numpy(), z=v[idx, 2].numpy(),
                              value=h[idx].numpy(), token=labels)),
            x="x", y="y", z="z", color="value", hover_name="token",
            hover_data={"x": False, "y": False, "z": False, "value": False, "token": False},
            color_continuous_midpoint=0.0, color_continuous_scale="RdBu",
            height=720, width=720, title=title,
        )
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=40), coloraxis_showscale=False,
                          scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False))
        out = OUT_DIR / f"{rank:02d}_composite_{k:04d}.html"
        fig.write_html(str(out), include_plotlyjs=True)

        top = h.abs().topk(5).indices
        toks = [t.replace("Ġ", "_") for t in tokenizer.convert_ids_to_tokens(inp[top].tolist())]
        final_rows.append(dict(rank=rank, **row.to_dict(), top_tokens=toks, file=str(out)))
        print(f"  rank {rank:2d}  k={k:4d}  ID={row['intrinsic_dim']:.2f}  "
              f"σ₂/σ₁={row['s2_s1']:.2f}  σ₃/σ₁={row['s3_s1']:.2f}  fires on: {toks}")

    pd.DataFrame(final_rows).to_csv(OUT_DIR / "summary.csv", index=False)
    print(f"\nsaved {len(final_rows)} 3-D manifolds to {OUT_DIR}")


if __name__ == "__main__":
    main()
