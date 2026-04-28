from itertools import product

import torch
from jaxtyping import Float
from torch import Tensor


def density(x: Float[Tensor, "... x"], dim: int = -1):
    """Computes Hoyer's density measure (1=dense, 0=sparse) along a specified dim.

    L2 is clamp_min'd so an all-zero feature reports density 0 (= maximally sparse) rather
    than NaN — reachable when sparsifier zeros a row's D entries and L_j ⊥ R_j for that j.
    """
    size = x.size(dim) if isinstance(dim, int) else product(x.size(d) for d in dim)
    return (x.norm(p=1, dim=dim) / x.norm(p=2, dim=dim).clamp_min(1e-10) - 1.0) / (size**0.5 - 1.0)


def tiled_product(
    x: Float[Tensor, "... hid"],
    left: Float[Tensor, "hid feat"],
    right: Float[Tensor, "hid feat"],
    tiles: int,
    inds: list,
):
    """Efficient tiled evaluation of a feature-kernel product."""
    x     = x.view(*x.shape[:-1], tiles, -1)
    right = right.view(tiles, -1, right.shape[1])
    left  = left.view(tiles, -1, left.shape[1])

    sub = lambda i: (x[..., i, :], left[i], right[i])
    pattern = "...h, hl, hr, ...k, kl, kr -> ..."
    return sum(((i != j) + 1) * torch.einsum(pattern, *sub(i), *sub(j)) for i, j in inds)


def tiled_masked_product(
    x: Float[Tensor, "... hid"],
    left: Float[Tensor, "hid feat"],
    right: Float[Tensor, "hid feat"],
    tiles: int,
    inds: list,
):
    """Efficient tiled evaluation of a masked feature-kernel product.

    Computes ``x⊤ ((LL⊤) ⊙ (RR⊤) ⊙ G) x`` where G is the per-feature
    cumulative-prefix Gram with G[i,j] = (d - max(i,j)) / d.
    """
    d     = right.shape[0]                              # capture before the view
    x     = x.view(*x.shape[:-1], tiles, -1)
    right = right.view(tiles, -1, right.shape[1])
    left  = left.view(tiles, -1, left.shape[1])

    like = dict(dtype=x.dtype, device=x.device)
    sub = lambda i: (x[..., i, :], left[i], right[i])
    pattern = "...h, hl, hr, ...k, kl, kr, hk -> ..."
    return sum(((i != j) + 1) * torch.einsum(pattern, *sub(i), *sub(j), gram_block(d, tiles, i, j, **like))
               for i, j in inds)


def composite_kernel(
    down: Float[Tensor, "comp hid"],
    left: Float[Tensor, "hid feat"],
    right: Float[Tensor, "hid feat"],
    tiles: int,
    inds: list,
):
    """K = down ((LL⊤) ⊙ (RR⊤)) down⊤ via tiling. Returns (d_composites, d_composites)."""
    d_c   = down.shape[0]
    down  = down.view(d_c, tiles, -1)
    right = right.view(tiles, -1, right.shape[1])
    left  = left.view(tiles, -1, left.shape[1])

    kernel = torch.zeros(d_c, d_c, device=down.device, dtype=down.dtype)
    pattern = "ah, hl, hr, bk, kl, kr -> ab"
    for i, j in inds:
        block = torch.einsum(pattern, down[:, i, :], left[i], right[i], down[:, j, :], left[j], right[j])
        kernel = kernel + (block if i == j else block + block.T)
    return kernel


def gram_block(total: int, tiles: int, i: int, j: int, dtype=torch.bfloat16, device=None):
    """Compute a part of the lower-triangular gram matrix (L^T L)."""
    assert total % tiles == 0, "Total must be divisible by tiles"
    size = total // tiles

    i = torch.arange(size * i, size * (i+1), device=device, dtype=torch.long)
    j = torch.arange(size * j, size * (j+1), device=device, dtype=torch.long)
    return (total - torch.maximum(i[:, None], j[None, :])).to(dtype) / total
