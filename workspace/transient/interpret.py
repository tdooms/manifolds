"""Quick textual interpretation of one composite: top-firing tokens with context, plus
per-constituent-feature top firers and a token-contrast table that classifies the composite
as lexical-contrast (different tokens at +/−) vs context-contrast (same token at +/−).

    uv run python workspace/transient/interpret.py 2450
"""
import sys
from collections import Counter

import torch
from transformers import AutoTokenizer

from autoencoders import Autoencoder
from autoencoders.utils.cache import CachedSampler

K = int(sys.argv[1]) if len(sys.argv) > 1 else 2450
TOPK_COMPOSITE = 30                                                         # tokens to show for composite
TOPK_FEATURE   = 8                                                          # tokens to show per feature
N_FEATURES     = 8                                                          # constituent features to inspect
TOPK_CONTRAST  = 20                                                         # top tokens in the contrast table
EXTREME_FRAC   = 0.005                                                      # fraction of tail counted as "extreme" per side
STEPS          = 32                                                         # cache batches to stream
W              = 12                                                         # context window

torch.set_grad_enabled(False)
ae = Autoencoder.load("Qwen/Qwen3-0.6B-Base", "mixed", layer=18, expansion=16, bottleneck=4, hoyer=0.1).cuda().float()
D, L, R = ae.down.weight.float(), ae.left.weight.float(), ae.right.weight.float()
sampler = CachedSampler.open("_activations/qwen3-0.6b-l18-mlp", layer=18, hook_target="mlp")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")

ind = D[K].abs().argsort(descending=True)[:int((D[K].abs() > 1e-10).sum())]
weights = D[K, ind]
L_sub, R_sub = L[ind], R[ind]
sym = torch.einsum("n, na, nb -> ab", weights, L_sub, R_sub)
form = 0.5 * (sym + sym.T)

vals_all, feats_all, ids_all, seqs_all, pos_all = [], [], [], [], []
seq_offset = 0
for _, (acts, batch) in zip(range(STEPS), sampler):
    B, T, _ = acts.shape
    mask = batch["attention_mask"].bool()
    x = ae.preprocess(acts.float())
    val = torch.einsum("bta, ac, btc -> bt", x, form, x)
    f   = (x @ L_sub.T) * (x @ R_sub.T)                                     # [B, T, n_features]
    vals_all.append(val[mask].cpu())
    feats_all.append(f[mask].cpu())
    ids_all.append(batch["input_ids"][mask].cpu())
    seqs_all.append(batch["input_ids"].cpu())
    pos_all.append(torch.arange(T, device=acts.device).expand(B, -1)[mask].cpu()
                   + 0)                                                     # only positions; seq_idx encoded below

    # seq index: encode sequence (with offset across batches) on the masked tokens
    seqs_idx_local = (torch.arange(B, device=acts.device).unsqueeze(1).expand(-1, T)[mask].cpu() + seq_offset)
    pos_all[-1] = (pos_all[-1], seqs_idx_local)
    seq_offset += B

vals  = torch.cat(vals_all)
feats = torch.cat(feats_all)
ids   = torch.cat(ids_all)
sequences = torch.cat(seqs_all, dim=0)                                      # [n_seq, T]
pos       = torch.cat([p for p, _ in pos_all])
seq_idx   = torch.cat([s for _, s in pos_all])

def context(i):
    s, p = seq_idx[i].item(), pos[i].item()
    lo, hi = max(0, p - W), min(sequences.size(1), p + W + 1)
    toks = tokenizer.convert_ids_to_tokens(sequences[s, lo:hi].tolist())
    toks[p - lo] = f"<{toks[p - lo]}>"
    return "".join(toks).replace("Ġ", " ").replace("Ċ", " ⏎ ")

print(f"\n=== composite {K} | nnz={len(ind)} | N tokens={len(vals):,} ===")

# Token contrast table — same vs different tokens on each sign of xᵀBx.
n_extreme = max(50, int(EXTREME_FRAC * len(vals)))
pos_inds = vals.topk(n_extreme, largest=True).indices
neg_inds = vals.topk(n_extreme, largest=False).indices
pos_counts = Counter(ids[pos_inds].tolist())
neg_counts = Counter(ids[neg_inds].tolist())
both_tids = set(pos_counts) & set(neg_counts)

print(f"\n--- token contrast (extreme-tail tokens, n={n_extreme} per side) ---")
print(f"  {'token':<22} {'n+':>5} {'n−':>5}  flavour")
top = (pos_counts + neg_counts).most_common(TOPK_CONTRAST)
for tid, _ in top:
    np_, nn_ = pos_counts.get(tid, 0), neg_counts.get(tid, 0)
    tok = repr(tokenizer.decode([tid]))[:22]
    flavour = "context (↔)" if np_ and nn_ else f"lexical ({'+' if np_ else '−'})"
    print(f"  {tok:<22} {np_:>5} {nn_:>5}  {flavour}")

# Count-weighted balance: 2·Σ min(n+, n−) / Σ (n+ + n−). 1 = perfectly bidirectional, 0 = sign-pure.
total = sum(pos_counts.get(tid, 0) + neg_counts.get(tid, 0) for tid, _ in top)
overlap = sum(min(pos_counts.get(tid, 0), neg_counts.get(tid, 0)) for tid, _ in top)
contrast = 2 * overlap / max(1, total)
verdict = ("CONTEXT-CONTRAST" if contrast > 0.5
           else "LEXICAL-CONTRAST" if contrast < 0.1
           else "MIXED")
print(f"  → contrast = {contrast:.3f}  → {verdict}")

print(f"\nTop {TOPK_COMPOSITE} positive xᵀBx:")
top_pos = vals.topk(TOPK_COMPOSITE)
for v, i in zip(top_pos.values.tolist(), top_pos.indices.tolist()):
    print(f"  {v:+8.2f}   {context(i)}")

print(f"\nTop {TOPK_COMPOSITE} negative xᵀBx:")
top_neg = vals.topk(TOPK_COMPOSITE, largest=False)
for v, i in zip(top_neg.values.tolist(), top_neg.indices.tolist()):
    print(f"  {v:+8.2f}   {context(i)}")

print(f"\n--- per-constituent-feature top firers (top-{N_FEATURES} by |D[k,j]|) ---")
for slot, j in enumerate(ind[:N_FEATURES].tolist()):
    print(f"\n  feat {j}  D[k,j]={weights[slot].item():+.3f}")
    f_j = feats[:, slot]
    pos_top = f_j.topk(TOPK_FEATURE)
    print(f"    top + (max f={pos_top.values[0]:+.3f}):")
    for v, i in zip(pos_top.values.tolist(), pos_top.indices.tolist()):
        print(f"      {v:+8.3f}   {context(i)}")
    neg_top = f_j.topk(TOPK_FEATURE, largest=False)
    print(f"    top − (min f={neg_top.values[0]:+.3f}):")
    for v, i in zip(neg_top.values.tolist(), neg_top.indices.tolist()):
        print(f"      {v:+8.3f}   {context(i)}")
