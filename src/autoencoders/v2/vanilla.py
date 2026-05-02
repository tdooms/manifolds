"""Vanilla bilinear AE: features ``f = (Lx)·(Rx)``, no bottleneck. Reconstruction is the
rank-1 sum ``Σⱼ fⱼ (lⱼ ⊗ rⱼ)``. Hoyer regulariser on per-feature firing density.
"""
import torch
from quimb.tensor import Tensor

from autoencoders.utils import density, tiled_product
from autoencoders.v2._bilinear import BilinearAE


class Vanilla(BilinearAE, kind="vanilla"):
    def network(self, mod="inp"):
        """B_k = (l_k r_kᵀ + r_k l_kᵀ)/2 as a TN. Composite axis = feature axis (`h:{mod}`)
        kept open as a hyperedge across both polarised legs."""
        u = self._polarised()
        return (
            Tensor(u, inds=[f"s:{mod}", f"h:{mod}", "i:0"], tags=["U"])
            & Tensor(u, inds=[f"s:{mod}", f"h:{mod}", "i:1"], tags=["U"])
            & Tensor(torch.tensor([1, -1], **self._like()) / 4.0, inds=[f"s:{mod}"], tags=["S"])
        )

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        f = self.left(x) * self.right(x)
        recon_sq = tiled_product(f, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = f.square().sum(-1)
        target = x.square().sum(-1).square()
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        dens = density(f, dim=0).mean()
        return error + scale * self.config.hoyer * dens, {"train/mse": error, "train/hoyer": dens}
