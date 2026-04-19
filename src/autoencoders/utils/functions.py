import torch

from itertools import product
from jaxtyping import Float
from torch import Tensor

def density(x: Float[Tensor, "... x"], dim: int = -1):
    """Computes Hoyer's density measure (1=dense, 0=sparse) along a specified dim."""
    size = x.size(dim) if isinstance(dim, int) else product(x.size(d) for d in dim)
    return (x.norm(p=1, dim=dim) / x.norm(p=2, dim=dim) - 1.0) / (size**0.5 - 1.0)

def tiled_product(
    x: Float[Tensor, "... hid"],
    l: Float[Tensor, "hid l"],
    r: Float[Tensor, "hid r"],
    tiles: int,
    inds: list
):
    """Efficient tiled evaluation of a feature-kernel product."""
    
    # View matrices as tiles to be computed iteratively
    x = x.view(*x.shape[:-1], tiles, -1)
    r = r.view(tiles, -1, r.shape[1])
    l = l.view(tiles, -1, l.shape[1])
    
    # Define the einsum pattern and its constituent matrices
    sub = lambda i: (x[..., i, :], l[i], r[i])
    pattern = "...h, hl, hr, ...k, kl, kr -> ..."
    return sum(((i != j) + 1) * torch.einsum(pattern, *sub(i), *sub(j)) for i, j in inds)

def tiled_masked_product(
    x: Float[Tensor, "... hid"],
    l: Float[Tensor, "hid l"],
    r: Float[Tensor, "hid r"],
    tiles: int,
    inds: list
):
    """Efficient tiled evaluation of a masked feature-kernel product.

    Computes ``x⊤ ((LL⊤) ⊙ (RR⊤) ⊙ G) x`` where G is the per-feature
    cumulative-prefix Gram with G[i,j] = (d - max(i,j)) / d.
    """
    d = r.shape[0]                                # capture before the view
    x = x.view(*x.shape[:-1], tiles, -1)
    r = r.view(tiles, -1, r.shape[1])
    l = l.view(tiles, -1, l.shape[1])

    like = dict(dtype=x.dtype, device=x.device)
    sub = lambda i: (x[..., i, :], l[i], r[i])
    pattern = "...h, hl, hr, ...k, kl, kr, hk -> ..."
    return sum(((i != j) + 1) * torch.einsum(pattern, *sub(i), *sub(j), gram_block(d, tiles, i, j, **like)) for i, j in inds)

def composite_kernel(
    D: Float[Tensor, "comp hid"],
    l: Float[Tensor, "hid l"],
    r: Float[Tensor, "hid r"],
    tiles: int,
    inds: list,
):
    """K = D ((LL⊤) ⊙ (RR⊤)) D⊤ via tiling. Returns (d_composites, d_composites)."""
    d_c = D.shape[0]
    D = D.view(d_c, tiles, -1)
    r = r.view(tiles, -1, r.shape[1])
    l = l.view(tiles, -1, l.shape[1])

    K = torch.zeros(d_c, d_c, device=D.device, dtype=D.dtype)
    pattern = "ah, hl, hr, bk, kl, kr -> ab"
    for i, j in inds:
        block = torch.einsum(pattern, D[:, i, :], l[i], r[i], D[:, j, :], l[j], r[j])
        K = K + (block if i == j else block + block.T)
    return K


def gram_block(total: int, tiles: int, i: int, j: int, dtype=torch.bfloat16, device=None):
    """Compute a part of the lower-triangular gram matrix (L^T L)."""
    assert total % tiles == 0, "Total must be divisible by tiles"
    size = total // tiles
    
    i = torch.arange(size * i, size * (i+1), device=device, dtype=torch.long)
    j = torch.arange(size * j, size * (j+1), device=device, dtype=torch.long)
    return (total - torch.maximum(i[:, None], j[None, :])).to(dtype) / total