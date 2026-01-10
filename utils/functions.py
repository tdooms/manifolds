from itertools import product
from torch import Tensor
from jaxtyping import Float


def generalized_effective_dimension(v: Float[Tensor, "... x"], p: float = 4.0) ->  Float[Tensor, "..."]:
    """Computes the rough amount of 'big' elements in a vector."""
    vp = v.abs().pow(p)
    return vp.sum(dim=-1).pow(2) / vp.pow(2).sum(dim=-1)

def effective_dimension(tensor, dim=-1):
    return tensor.abs().sum(dim=dim).pow(2) / tensor.pow(2).sum(dim=dim)

def inverted_participation_ratio(tensor, dim: int = -1):
    tensor = tensor / tensor.norm(p=2, dim=dim, keepdim=True)
    return 1.0 / (tensor.pow(4).sum(dim=dim))