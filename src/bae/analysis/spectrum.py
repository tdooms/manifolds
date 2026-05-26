"""Per-composite spectral analysis derived from AE bilinear forms.

Pure compute: takes an AE plus latent ids, returns per-latent metrics. No streaming,
no plotly, no I/O.
"""
import torch
from torch import Tensor

from bae.analysis import EPSILON, ZERO_THRESHOLD
from bae.analysis.forms import forms


def eigvalsh_per_latent(ae, ids: Tensor, *, chunk: int = 128) -> Tensor:
    """Full per-latent spectrum of ``B_k`` by batched ``torch.linalg.eigvalsh``.
    Chunked because the full ``(m, d_model, d_model)`` tensor doesn't fit. Returns ``(m, d_model)``."""
    m = len(ids)
    d_model = ae.config.d_model
    eigvals = torch.empty(m, d_model, device=ae.composition.weight.device)
    for s in range(0, m, chunk):
        eigvals[s:s + chunk] = torch.linalg.eigvalsh(forms(ae, ids[s:s + chunk]))
    return eigvals


def trace_norm_share(eigvals: Tensor) -> Tensor:
    """``E_r[k, r] = Σ_{i≤r} |λ_i| / Σ_i |λ_i|`` — top-r share of ``B_k``'s trace norm
    (linear in λ, matching how λ enters B). Returns ``(m, d_model)``."""
    desc = eigvals.abs().sort(dim=-1, descending=True).values
    total = desc.sum(-1, keepdim=True).clamp_min(EPSILON)
    return desc.cumsum(-1) / total


def encoder_support(ae, ids: Tensor) -> Tensor:
    """Per-latent count of nonzero encoder features ``‖C[k]‖₀``. Returns ``(m,)`` int."""
    return (ae.composition.weight.abs() > ZERO_THRESHOLD).sum(-1)[ids.to(ae.composition.weight.device)]
