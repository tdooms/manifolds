"""Data-aware variance uniformisation for the bilinear stage of a Composite AE.

Standard LSUV (Mishkin & Matas 2016) rescales per-layer outputs to unit variance.
For a Composite AE the relevant "layer" is the bilinear product

    f_j = (L_j · x) · (R_{W,j} · x)             (per row j of the hidden stage)

whose variance over a batch depends on **both** ``L_j`` and ``R_{W,j}`` jointly.
Rescaling them separately (as a naive per-Linear LSUV would) does *not* fix
``var(f_j)``: under ``L_j → s_L · L_j``, ``R_{W,j} → s_R · R_{W,j}`` we have

    var(f_j)  →  (s_L · s_R)² · var(f_j)

so the right correction is on the **pair**. The gauge freedom
``(αL, βR) → (αβ)·(L,R)`` lets us split symmetrically with ``s_L = s_R``.

Composition (``C``) is left untouched: standard orthogonal init for ``C`` is
preserved. ``offset`` is also untouched. One pass suffices — the bilinear is
exactly degree-2 homogeneous in the row scales, so no iteration is needed.

Usage:
    >>> from workspace.research.lsuv import lsuv_init
    >>> acts, *_ = next(iter(cache))
    >>> lsuv_init(autoencoder, acts.to(device))
"""
import torch
from torch import Tensor


@torch.no_grad()
def lsuv_init(autoencoder, x: Tensor, target_var: float | None = None,
              eps: float = 1e-12) -> Tensor:
    """Rescale ``(left[j], right[j])`` pairs so ``var(f_j)`` matches a target.

    Args:
        autoencoder: a Composite (or subclass) with ``left.weight`` and
            ``right.weight`` of shape ``(R, d_model)`` each.
        x: activation batch with last dim ``d_model``. Leading dims are
            flattened for the variance estimate.
        target_var: per-row target variance for ``f_j``. ``None`` (default)
            uses the geometric mean of the *pre*-rescale variances, which
            uniformises rows while preserving overall magnitude — closest to
            "fix the asymmetry, don't change the scale". Pass a float to set
            an absolute target (1.0 is the canonical LSUV target).
        eps: floor on per-row variance to avoid division-by-zero on a row
            that produced exact-zero ``f_j`` on this batch.

    Returns:
        The pre-rescale per-row variance vector ``(R,)`` — useful to inspect
        the asymmetry that was corrected. The autoencoder is modified
        in-place.

    Math (sanity):
        Let ``u_j = L_j·x``, ``v_j = R_{W,j}·x`` (random scalars on the batch).
        Under ``L_j → s·L_j``, ``R_{W,j} → s·R_{W,j}``: ``f_j → s² · u_j v_j``
        and ``var(f_j) → s⁴ · var(u_j v_j)``. Solving ``s⁴ · v_old = v_target``
        gives ``s = (v_target / v_old)^{1/4}``.
    """
    L = autoencoder.left.weight                                                # (R, d_m)
    R_W = autoencoder.right.weight                                             # (R, d_m)
    x_flat = x.reshape(-1, x.shape[-1]).float()                                # (N, d_m)
    f = (x_flat @ L.float().T) * (x_flat @ R_W.float().T)                      # (N, R)
    var = f.var(dim=0).clamp_min(eps)                                          # (R,)

    if target_var is None:
        target = var.log().mean().exp()                                        # geometric mean
    else:
        target = torch.tensor(target_var, device=var.device, dtype=var.dtype)

    scale = (target / var).pow(0.25).to(L.dtype)                               # (R,)
    L.mul_(scale.unsqueeze(1))
    R_W.mul_(scale.unsqueeze(1))
    return var
