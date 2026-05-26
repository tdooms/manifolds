"""Bilinear-form operations on a trained Composite AE.

Both ``forms(ae, ids)`` (compute the symmetric ``B_k`` for a chunk of latent ids) and
``canonicalize(ae)`` (gauge-fix the L, R, C weights post-training) live here as free
functions rather than methods on Composite — they're analysis / rendering primitives,
not encoder behaviour. The AE class stays minimal.
"""
import torch
from einops import einsum
from torch import Tensor

from bae import Autoencoder


def forms(ae: Autoencoder, ids: Tensor) -> Tensor:
    """Symmetric bilinear forms ``B_k = Σⱼ C[k,j]·(lⱼrⱼᵀ + rⱼlⱼᵀ)/2`` for the requested
    composite ids. Caller chunks over ``ids`` to bound the ``(m, d_hidden, d_model)``
    intermediate."""
    c = ae.composition.weight[ids]
    sym = einsum(c, ae.left.weight, ae.right.weight, "m h, h a, h b -> m a b")
    return 0.5 * (sym + sym.transpose(-2, -1))


@torch.no_grad()
def canonicalize(ae: Autoencoder) -> None:
    """Gauge fix on the materialised weights of a Composite AE: ``‖L_j‖ = ‖R_j‖ = 1``,
    ``⟨L_j, R_j⟩ ≥ 0``; the absorbed scale moves into ``C``. Forward, loss, and ``B_k``
    are invariant under this map. Mutates ``ae`` in place — run once before rendering
    so displayed signs and magnitudes are canonical."""
    L, R = ae.left.weight, ae.right.weight
    nl = L.norm(dim=1, keepdim=True).clamp_min(1e-30)
    nr = R.norm(dim=1, keepdim=True).clamp_min(1e-30)
    sign = (L * R).sum(-1, keepdim=True).sign()
    sign[sign == 0] = 1                                                     # exactly-orthogonal feature: keep R as-is
    L.div_(nl)
    R.div_(nr).mul_(sign)
    ae.composition.weight.mul_((nl * nr * sign).flatten().to(ae.composition.weight))
