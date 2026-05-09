"""Reconstruction-error conversions for the bilinear AE."""
from torch import Tensor


def product_nmse(s: Tensor, n: Tensor) -> Tensor:
    """Paper §D: convert vector NMSE ``s = ‖x̂-x‖²/‖x‖²`` and recon-norm
    ``n = ‖x̂‖²/‖x‖²`` to product-space NMSE ``S = ‖x̂x̂ᵀ-xxᵀ‖²/‖x‖⁴``, via

        S = ½(1-n)² + s(1+n) - ½s²

    Dtype-agnostic; works on torch tensors and polars Series alike."""
    return 0.5 * (1 - n) ** 2 + s * (1 + n) - 0.5 * s ** 2
