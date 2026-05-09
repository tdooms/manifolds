"""Test ``analysis.similarity.cross``: the per-composite Frobenius cross-Gram via tensor-network
contraction. Verified against an explicit dense computation of
``B_k = Σⱼ down[k,j] (lⱼrⱼᵀ + rⱼlⱼᵀ)/2`` on a tiny AE.
"""
import torch

from analysis.similarity import cross


def _explicit_forms(ae):
    """Dense ``B_k[a, b] = ½ Σⱼ down[k,j] (left[j,a] right[j,b] + right[j,a] left[j,b])``."""
    left, right, down = ae.left.weight.double(), ae.right.weight.double(), ae.down.weight.double()
    return 0.5 * (torch.einsum("kj,ja,jb->kab", down, left, right)
                  + torch.einsum("kj,ja,jb->kab", down, right, left))


def _explicit_frobenius(a, b):
    return torch.einsum("kab,lab->kl", _explicit_forms(a), _explicit_forms(b))


def test_cross_matches_explicit_self(tiny_ae):
    """``cross(a, a)[k, k']`` = explicit ``Σ_ab B_k[a,b] B_k'[a,b]``."""
    ae = tiny_ae(kind="composite").cuda() if torch.cuda.is_available() else tiny_ae(kind="composite")
    f_tn = cross(ae, ae, ma="a", mb="a2").double().cpu()
    f_dense = _explicit_frobenius(ae, ae).cpu()
    assert torch.allclose(f_tn, f_dense, rtol=1e-9, atol=1e-12)


def test_cross_symmetric_in_arguments(tiny_ae):
    """cross(a, b) = cross(b, a)ᵀ — Frobenius inner is symmetric in its operands."""
    a = tiny_ae(kind="composite")
    b = tiny_ae(kind="composite")
    if torch.cuda.is_available():
        a, b = a.cuda(), b.cuda()
    f_ab = cross(a, b, ma="a", mb="b").double().cpu()
    f_ba = cross(b, a, ma="b", mb="a").double().cpu()
    assert torch.allclose(f_ab, f_ba.T, rtol=1e-9, atol=1e-12)
