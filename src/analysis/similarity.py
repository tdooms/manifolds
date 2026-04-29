"""Weight-only similarity primitives for bilinear AEs.

All helpers operate on the polarised quimb tensor network of the symmetric per-composite
forms ``B_k`` (built by :meth:`autoencoders.v2.mixed.Mixed.network`):

* :func:`frobenius` — pure Frobenius Gram ``F[k, k'] = ⟨B_k_a, B_k'_b⟩_F``.
* :func:`gram` — Wick / Isserlis-corrected Gram, ``tr(B)·tr(B') + 2·F`` (data-aware
  inner product under ``x ~ N(0, I)``).
* :func:`permutation_similarity` — Hungarian-matched per-composite similarity (paper
  Appendix I): how well one AE's composites can be reassigned 1-to-1 to another's.
  Stricter than the global Frobenius cosine — answers "do these AEs have the same
  *individual* composites" rather than "the same total reconstruction map".
* :func:`pairwise_similarity` — Frobenius-cosine matrix
  ``2·‖M_ij‖_F / (‖M_ii‖_F + ‖M_jj‖_F)`` across a list of AEs.

Used by ``figures/`` modules and downstream consumers that want weight-based AE
comparison without a data distribution.
"""
import torch
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def frobenius(a, b) -> torch.Tensor:
    """Pure Frobenius Gram between composites: ``F[k, k'] = ⟨B_k_a, B_k'_b⟩_F``.

    Single TN contraction with ``i:0`` / ``i:1`` straight between the two networks.
    """
    return (a.network("a") | b.network("b")).contract(
        all, output_inds=["h:a", "h:b"], optimize="auto-hq",
    ).data


@torch.no_grad()
def gram(a, b) -> torch.Tensor:
    """Wick / Isserlis-corrected Gram: ``tr(B_k_a)·tr(B_k'_b) + 2·F[k, k']``.

    Two TN contractions:

    1. :func:`frobenius` between the two networks.
    2. each network ``reindex({"i:1": "i:0"})`` (close the form on its diagonal) →
       ``v[k] = tr(B_k)`` per AE, outer product across the two AEs.

    The third Wick pattern collapses to (1) because polarisation produces a symmetric
    form, so it folds into the ``2·`` factor.
    """
    frob = frobenius(a, b)
    v_a = a.network("a").reindex({"i:1": "i:0"}).contract(all, output_inds=["h:a"], optimize="auto-hq").data
    v_b = b.network("b").reindex({"i:1": "i:0"}).contract(all, output_inds=["h:b"], optimize="auto-hq").data
    return v_a[:, None] * v_b[None, :] + 2 * frob


@torch.no_grad()
def permutation_similarity(a, b, *, inner=frobenius) -> float:
    """Hungarian-matched composite-to-composite similarity (paper Appendix I).

    Builds the cross-Gram ``M[k_a, k_b]`` via ``inner`` (defaults to Frobenius), finds
    the best one-to-one assignment maximising ``Σ_k M[k, π(k)]²``, and returns

        sim = ‖M[matched]‖_F / ‖M‖_F                                     (∈ [0, 1])

    The argmax objective ``Σ M²`` matches the reported metric exactly — using ``Σ |M|``
    instead would give a different optimum and report the wrong matched-mass fraction.

    Stricter than :func:`pairwise_similarity` (which compares total reconstruction
    operators): a high score here means the AEs have not just similar reconstruction
    *spans* but similar *individual* composites up to a permutation.
    """
    cross_sq = inner(a, b).pow(2).float().cpu().numpy()
    row, col = linear_sum_assignment(cross_sq, maximize=True)               # ~minutes at d_composites=8192
    return float(cross_sq[row, col].sum() / cross_sq.sum()) ** 0.5


@torch.no_grad()
def pairwise_similarity(aes, *, inner=gram) -> torch.Tensor:
    """``(n × n)`` Frobenius cosine across a list of AEs:

        sim[i, j] = 2·‖M_ij‖_F / (‖M_ii‖_F + ‖M_jj‖_F)

    where ``M_ij = inner(aes[i], aes[j])``. Uses ``Σ M²`` (sum, not mean) so the
    formula reduces to a clean ratio of Frobenius norms regardless of whether the
    AEs share a composite count. Defaults to the Wick-corrected :func:`gram`; pass
    ``inner=frobenius`` for the pure-weight version.
    """
    n = len(aes)
    sq = torch.zeros(n, n)
    for i in range(n):
        for j in range(i, n):
            sq[i, j] = sq[j, i] = inner(aes[i], aes[j]).float().pow(2).sum().item()
    norms = sq.diag().sqrt()
    return (2 * sq.sqrt()) / (norms[:, None] + norms[None, :])
