"""Per-composite Frobenius cross-Gram via tensor-network contraction. Building blocks
for paper-Frobenius (Hilbert-Schmidt cosine) and Hungarian-aligned (matched-trace)
similarity metrics."""
from itertools import combinations

import torch
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm


@torch.no_grad()
def cross(a, b, *, ma: str = "a", mb: str = "b") -> torch.Tensor:
    """F[k, k'] = ⟨B_k_a, B_k'_b⟩_F as a (K_a, K_b) tensor."""
    return (a.network(ma) | b.network(mb)).contract(
        all, output_inds=[f"h:{ma}", f"h:{mb}"], optimize="auto-hq",
    ).data


@torch.no_grad()
def pairwise(aes, topk: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """(frobenius, hungarian) similarity matrices over an AE list. One cross-Gram per pair.

    * **Frobenius**: ``2·‖F_ab‖_F / (‖F_aa‖_F + ‖F_bb‖_F)`` — Hilbert-Schmidt cosine.
    * **Hungarian**: top-K composites pre-aligned via one-to-one bipartite matching;
      ``2·Σ_k F_ab[k, π*(k)] / (Σ_k‖B_k‖²_F + Σ_k‖B'_k‖²_F)`` over the top-K subset.
    """
    n = len(aes)
    self_hs, self_tr_top, tops = [], [], []
    for ae in tqdm(aes, desc="self"):
        s = cross(ae, ae, ma="a", mb="a2").float()
        self_hs.append(s.norm().item())
        diag = s.diag()
        top = diag.argsort(descending=True)[:topk]
        self_tr_top.append(diag[top].sum().item())
        tops.append(top)
    self_hs = torch.tensor(self_hs)
    self_tr_top = torch.tensor(self_tr_top)

    frob, hung = torch.eye(n), torch.eye(n)
    for i, j in tqdm(list(combinations(range(n), 2)), desc="cross"):
        f = cross(aes[i], aes[j]).float()
        frob[i, j] = frob[j, i] = 2 * f.norm() / (self_hs[i] + self_hs[j])
        sub = f[tops[i]][:, tops[j]].cpu().numpy()
        row, col = linear_sum_assignment(sub, maximize=True)
        hung[i, j] = hung[j, i] = 2 * sub[row, col].sum() / (self_tr_top[i] + self_tr_top[j])
    return frob, hung
