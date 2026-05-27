"""Modular-dualization init for a Composite AE — Bernstein & Newhouse 2024.

Per `ae_optimization_theory.md` §3.4: the modern (2024–2025) prescription for
initialising a Linear (fan_in `d_in`, fan_out `d_out`) under an operator-norm
LMO optimizer like Muon is

    ‖W‖_op  =  √(d_out / d_in)                                              (10)

— the "modular dualization at init" rule. Combined with Muon's polar update
(unit operator norm), this keeps the *relative* per-step perturbation
constant in width: ``‖ΔW‖_op / ‖W‖_op = lr / √(d_out / d_in)`` is the
width-transferable knob, not lr alone.

For our Composite (R = 16384, d_m = 1024, d_ℓ = 8192):

    L      (R, d_m):    fan_in = d_m,  fan_out = R       → ‖L‖_op = √(R/d_m)   = 4
    R_W    (R, d_m):    fan_in = d_m,  fan_out = R       → ‖R_W‖_op = √(R/d_m) = 4
    C      (d_ℓ, R):    fan_in = R,    fan_out = d_ℓ     → ‖C‖_op = √(d_ℓ/R)   = √0.5

Standard ``torch.nn.init.orthogonal_`` produces ``‖W‖_op = 1`` (orthonormal
columns for fat matrices). The fix is one extra scalar multiply per matrix.
Closed-form, data-free, width-aware — strictly more principled than LSUV's
"rescale to match this batch's variance" recipe and what Bernstein–Newhouse
and Pethick et al. (arXiv:2502.07529) prescribe.

References:
- Bernstein, Newhouse 2024, *Modular Duality in Deep Learning*, arXiv:2410.21265
- Pethick et al. 2025, *Training Deep Learning Models with Norm-Constrained
  LMOs*, arXiv:2502.07529

Compare to :func:`workspace.research.lsuv.lsuv_init` — that's the data-aware
sibling that addresses anisotropy of the input distribution, an orthogonal
problem to operator-norm scaling.
"""
import math

import torch


@torch.no_grad()
def spectral_init(autoencoder) -> dict[str, float]:
    """In-place rescale of `(L, R_W, C)` to the modular-dualization spectral
    targets. Assumes the matrices have already been initialised orthogonal
    by the Composite constructor (``‖W‖_op = 1``); we just multiply each by
    the target operator norm.

    Returns the applied scalars per factor (for inspection/logging).
    """
    L = autoencoder.left.weight                                                # (R, d_m)
    R_W = autoencoder.right.weight                                             # (R, d_m)
    C = autoencoder.composition.weight                                         # (d_ℓ, R)

    R_dim, d_m = L.shape
    d_l, R_dim_check = C.shape
    assert R_dim == R_dim_check, (
        f"composition.weight (d_ℓ={d_l}, R={R_dim_check}) and left.weight "
        f"(R={R_dim}, d_m={d_m}) disagree on R"
    )

    s_L = math.sqrt(R_dim / d_m)                                               # √(d_out/d_in)
    s_C = math.sqrt(d_l / R_dim)
    L.mul_(s_L)
    R_W.mul_(s_L)
    C.mul_(s_C)
    return {"s_L": s_L, "s_R_W": s_L, "s_C": s_C}
