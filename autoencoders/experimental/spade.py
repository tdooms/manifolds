import torch

from torch import nn
from quimb.tensor import Tensor

from autoencoders.base import Autoencoder, Config

class Spade(Autoencoder, kind="spade", version=0):
    """A tensor-based autoencoder class which mixes its features."""
    def __init__(self, config) -> None:
        super().__init__(config)

        self.anchors = nn.Parameter(torch.empty(config.d_features, config.d_model))
        self.decoder = nn.Parameter(torch.empty(config.d_model, config.d_features))
        
        torch.nn.init.xavier_uniform_(self.anchors.data)
        torch.nn.init.orthogonal_(self.decoder.data)

    @staticmethod
    def from_config(**kwargs):
        return Spade(Config(kind="spade", version=0, **kwargs))

    def network(self, mod='inp'):
        raise NotImplementedError()

    def forward(self, x):
        cross = nn.functional.linear(x, self.anchors)
        inner = self.anchors.square().sum(-1)[None, :]
        
        # Assumes normalisation of x
        return 1.0 - 2 * cross + inner

    # @torch.compile(fullgraph=True)
    def loss_fn(self, x, mask, scale):
        x = x * x.square().sum(dim=-1, keepdim=True).rsqrt()
        x = x.flatten(0, -2)
        f = self(x)
        
        # density = (f.norm(p=1, dim=0) / f.norm(p=2, dim=0) - 1.0).mean() / (f.size(0)**0.5 - 1.0)
        density = f.abs().mean()
        error = ((x - nn.functional.linear(f, self.decoder)) * mask.flatten()[:, None]).pow(2).mean()
        
        return 0 + self.config.alpha * density, dict(mse=error, reg=density)