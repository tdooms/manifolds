from itertools import product

import torch
from jaxtyping import Float
from torch import Tensor


def density(x: Float[Tensor, "... x"], dim: int = -1):
    """Hoyer density along ``dim``: 1 = dense (uniform), 0 = sparse (one-hot). L2 clamp keeps
    all-zero features at 0 instead of NaN.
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
    """``xᵀ ((LLᵀ) ⊙ (RRᵀ)) x`` evaluated tile-by-tile to bound peak memory."""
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
    """``xᵀ ((LLᵀ) ⊙ (RRᵀ) ⊙ G) x`` with prefix Gram ``G[i,j] = (d − max(i,j))/d``."""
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
    """``K = D ((LLᵀ) ⊙ (RRᵀ)) Dᵀ`` — d_composites × d_composites composite kernel, tiled."""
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
    """One ``(size, size)`` block of the cumulative-prefix Gram ``G[a,b] = (d − max(a,b))/d``."""
    assert total % tiles == 0, "Total must be divisible by tiles"
    size = total // tiles

    i = torch.arange(size * i, size * (i+1), device=device, dtype=torch.long)
    j = torch.arange(size * j, size * (j+1), device=device, dtype=torch.long)
    return (total - torch.maximum(i[:, None], j[None, :])).to(dtype) / total
