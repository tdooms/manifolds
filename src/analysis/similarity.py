"""Per-composite Frobenius cross-Gram via tensor-network contraction. Building blocks
for paper-Frobenius (Hilbert-Schmidt cosine) and Hungarian-aligned (matched-trace)
similarity metrics.

Each AE owns its TN representation via :meth:`Autoencoder.network` — see
``Composite.network`` and ``Primitive.network`` for the polarisation diagrams. This
module just contracts."""
from itertools import combinations

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor
from tqdm import tqdm


@torch.no_grad()
def cross(a, b, *, ma: str = "a", mb: str = "b") -> Tensor:
    """F[k, k'] = ⟨B_k_a, B_k'_b⟩_F as a (K_a, K_b) tensor."""
    return (a.network(ma) | b.network(mb)).contract(
        all, output_inds=[f"h:{ma}", f"h:{mb}"], optimize="auto-hq",
    ).data


@torch.no_grad()
def self_similarity(ae) -> Tensor:
    """Softened Frobenius cosine over an AE's bilinear forms. ``|F|`` ignores sign
    cancellation; ``.sqrt()`` after cosine-norm tames the high tail (rank-2-ish forms
    otherwise read as harshly distant)."""
    F = cross(ae, ae).abs()
    norms = F.diag().sqrt().clamp_min(1e-12)
    return (F / (norms[:, None] * norms[None, :])).sqrt()


def neighbours(sim: Tensor, k: int = 20) -> tuple[Tensor, Tensor]:
    """Top-k similar latents per row, self excluded. ``(indices, similarities)``."""
    s = sim.clone().fill_diagonal_(-1)
    top = s.topk(min(k, s.shape[0] - 1), dim=-1)
    return top.indices, top.values


def umap_layout(sim: Tensor, n_neighbors: int = 15) -> Tensor:
    """2D UMAP on the precomputed ``1 - sim`` distance. Returns ``(m, 2)``."""
    from umap import UMAP
    d = (1 - sim).cpu().numpy()
    n = min(n_neighbors, d.shape[0] - 1)
    return torch.from_numpy(UMAP(n_components=2, metric="precomputed",
                                 random_state=0, n_neighbors=n).fit_transform(d))


@torch.no_grad()
def pairwise(aes, topk: int = 1024) -> tuple[Tensor, Tensor]:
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
