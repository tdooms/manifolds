import torch

from torch import nn
from quimb.tensor import Tensor, TensorNetwork

from itertools import combinations_with_replacement
from autoencoders.base import Autoencoder, Config
from autoencoders.utils import tiled_product
    

class Manifold(Autoencoder, kind="manifold", version=0):
    """A tensor-based autoencoder class which mixes its features."""
    def __init__(self, config) -> None:
        super().__init__(config)

        self.left = nn.Linear(config.d_model, config.d_features, bias=True)
        self.right = nn.Linear(config.d_model, config.d_features, bias=True)
        
        self.down = nn.Linear(config.d_features, config.d_bottleneck, bias=False)
        self.proj = nn.Linear(config.d_model, config.d_bottleneck, bias=False)
        
        torch.nn.init.orthogonal_(self.left.weight.data)
        torch.nn.init.orthogonal_(self.right.weight.data)
        torch.nn.init.orthogonal_(self.down.weight.data)
        torch.nn.init.orthogonal_(self.proj.weight.data)
        
        torch.nn.init.zeros_(self.left.bias.data)
        torch.nn.init.zeros_(self.right.bias.data)
        
        self.eye = nn.Buffer(torch.eye(config.d_model + 1)[1:], persistent=False)
        self.ct = nn.Buffer(torch.ones(config.d_model)[:, None] * torch.tensor([1] + [0]*config.d_model)[None, :], persistent=False)

    @staticmethod
    def from_config(**kwargs):
        return Manifold(Config(kind="manifold", version=1, **kwargs))
    
    def network(self, mod='inp'):
        return TensorNetwork()

    def forward(self, x):
        x = x * x.square().sum(dim=-1, keepdim=True).rsqrt()
        return (self.left(x) * self.right(x))

    # @torch.compile(fullgraph=True)
    def loss_fn(self, x, mask, scale):
        # Mask input and compute features and their hoyer density
        x = x * x.square().sum(dim=-1, keepdim=True).rsqrt()
        f = self.left(x) * self.right(x)
        h = (self.down(f) + self.proj(x)).flatten(0, -2).square()

        density = (h.norm(p=1, dim=0) / h.norm(p=2, dim=0) - 1.0).mean() / (h.size(0)**0.5 - 1.0)
        reg = scale * self.config.alpha * density

        # Compute the reconstruction error terms
        l = torch.cat([self.left.bias[:, None], self.left.weight], dim=1)
        l = torch.cat([self.eye, l], dim=0)
        
        r = torch.cat([self.right.bias[:, None], self.right.weight], dim=1)
        r = torch.cat([self.ct, r], dim=0)
        
        d = torch.cat([self.proj.weight, self.down.weight], dim=1)
        
        k = d @ ((l @ l.T) * (r @ r.T)) @ d.T
        recons = torch.einsum("bi,ij,bj->b", h, k.square(), h)
        cross = h.square().sum(-1)

        # Compute the mean of the reconstruction errors
        error = ((recons - 2 * cross + 16.0) * mask.flatten()).sum() / (16.0 * mask.sum())
        return error + reg, dict(mse=error, reg=density)