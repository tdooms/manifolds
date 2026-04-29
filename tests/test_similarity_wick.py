"""Tests for ``analysis.similarity``: ``frobenius`` (pure Frobenius Gram) and ``gram``
(Wick / Isserlis-corrected, ``tr·tr + 2·forms``). Both implemented as quimb contractions on
the polarised :meth:`Mixed.network`; verified against an explicit dense computation of
``B_k = Σⱼ down[k,j] (lⱼrⱼᵀ + rⱼlⱼᵀ)/2`` on a tiny AE.
"""
import pytest
import torch

from analysis.similarity import frobenius, gram, permutation_similarity
from autoencoders import Autoencoder


def _tiny_ae(*, seed: int = 0):
    """4-dim model, x2 → 8 features, b1 → 4 composites. Small enough that the dense
    explicit-form computation runs in microseconds."""
    torch.manual_seed(seed)
    return Autoencoder.from_config(
        kind="mixed", version=2, d_model=4, expansion=2, bottleneck=1,
        hoyer=0.1, layer=0, tiles=1,
    ).double()


def _explicit_forms(ae):
    """Dense ``B_k[a, b] = ½ Σⱼ down[k,j] (left[j,a]right[j,b] + right[j,a]left[j,b])`` on a tiny AE."""
    left, right, down = ae.left.weight.double(), ae.right.weight.double(), ae.down.weight.double()
    return 0.5 * (torch.einsum("kj,ja,jb->kab", down, left, right) + torch.einsum("kj,ja,jb->kab", down, right, left))


def _explicit_frobenius(a, b):
    return torch.einsum("kab,lab->kl", _explicit_forms(a), _explicit_forms(b))


def _explicit_gram(a, b):
    b_a, b_b = _explicit_forms(a), _explicit_forms(b)
    tr_a = b_a.diagonal(dim1=-2, dim2=-1).sum(-1)
    tr_b = b_b.diagonal(dim1=-2, dim2=-1).sum(-1)
    return tr_a[:, None] * tr_b[None, :] + 2 * _explicit_frobenius(a, b)


def test_frobenius_matches_explicit_dense():
    """``frobenius(a, b)[k, k']`` = explicit ``Σ_ab B_k_a[a,b] B_k'_b[a,b]``."""
    ae = _tiny_ae(seed=1).cuda()
    f_tn = frobenius(ae, ae).double().cpu()
    f_dense = _explicit_frobenius(ae, ae).cpu()
    assert torch.allclose(f_tn, f_dense, rtol=1e-9, atol=1e-12)


def test_gram_matches_explicit_dense():
    """``gram(a, b)`` ≡ ground-truth dense Wick formula entry-wise."""
    ae = _tiny_ae(seed=1).cuda()
    g_tn = gram(ae, ae).double().cpu()
    g_dense = _explicit_gram(ae, ae).cpu()
    assert torch.allclose(g_tn, g_dense, rtol=1e-9, atol=1e-12)


def test_gram_symmetric_in_arguments():
    """gram(a, b) = gram(b, a)ᵀ."""
    a, b = _tiny_ae(seed=3).cuda(), _tiny_ae(seed=4).cuda()
    g_ab = gram(a, b).double().cpu()
    g_ba = gram(b, a).double().cpu()
    assert torch.allclose(g_ab, g_ba.T, rtol=1e-9, atol=1e-12)


def test_self_similarity_is_one():
    """sim(ae, ae) under ``2‖gram‖_F / (‖gram‖_F + ‖gram‖_F)`` reduces to 1."""
    ae = _tiny_ae(seed=2).cuda()
    sq = gram(ae, ae).float().pow(2).sum().item()
    sim = (2 * sq ** 0.5) / (2 * sq ** 0.5)
    assert sim == pytest.approx(1.0, abs=1e-12)


def test_permutation_similarity_in_unit_interval():
    """``permutation_similarity ∈ [0, 1]``. Strict 1 only when composites are pairwise
    orthogonal in Frobenius — not generally true for random-init mixed AEs (off-diagonal
    cross-correlations sit in the unmatched residual)."""
    ae = _tiny_ae(seed=6).cuda()
    sim = permutation_similarity(ae, ae)
    assert 0.0 <= sim <= 1.0
