"""Mixed AE + closed-form composite-rank penalty.

Penalises both composite alignment and composite-mass concentration via a single
gauge-invariant quantity in [0, 1]:

    penalty = 1 - tr(K)² / (n · tr(K²))     where  K = D · ((LLᵀ) ⊙ (RRᵀ)) · Dᵀ

= 1 minus the participation ratio of the composite-Gram eigenvalues, normalised
by ``n = d_composites``. PR is maximised (= n) when eigenvalues are uniform — i.e.
composite bilinear forms ``B_k = Σ_j D[k,j] l_j r_jᵀ`` are mutually orthogonal
and equally massive. Aliased pairs (twins) and mass concentration both reduce
PR linearly and the penalty rises ≈ proportionally.
"""
import torch

from autoencoders.base import Config
from autoencoders.utils import composite_kernel, density, tiled_product
from autoencoders.v2.mixed import HOYER_POWER, Mixed

LAMBDA_PENALTY = 0.3                                                        # weight on (1 - PR(K)/n) ∈ [0, 1)


class MixedDecorr(Mixed, kind="mixed-decorr", version=2):
    @staticmethod
    def from_config(**kwargs):
        return MixedDecorr(Config(kind="mixed-decorr", version=2, **kwargs))

    @torch.compile(fullgraph=True)
    def loss_fn(self, x, scale):
        assert x.dim() == 2, "MixedDecorr.loss_fn expects flat (n, d_model)"
        f = self.left(x) * self.right(x)
        h = self.down(f)
        g = h @ self.down.weight

        recon_sq = tiled_product(g, self.left.weight, self.right.weight, self.tiles, self.inds)
        cross = h.square().sum(-1)
        target = x.square().sum(-1).square()
        error = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()

        d = density(h + self.offset, dim=0)
        hoyer_pen = d.pow(HOYER_POWER).mean()

        K = composite_kernel(self.down.weight, self.left.weight, self.right.weight, self.tiles, self.inds)
        n = K.shape[0]
        K_sq_sum = K.pow(2).sum()
        mass_k = K.diagonal()
        penalty = 1.0 - mass_k.sum().pow(2) / (n * K_sq_sum.clamp_min(1e-8))

        reg = scale * (self.config.hoyer * hoyer_pen + LAMBDA_PENALTY * penalty)

        with torch.no_grad():
            m_bar = mass_k.mean()
            m_bar2 = m_bar.pow(2).clamp_min(1e-8)
            mass_j = self.left.weight.pow(2).sum(1) * self.right.weight.pow(2).sum(1) * self.down.weight.pow(2).sum(0)
            metrics = {
                "train/mse": error, "train/hoyer": d.mean(), "train/penalty": penalty,
                "train/concentration": mass_k.var() / m_bar2,                                   # σ²/m̄² — mass non-uniformity
                "train/alignment": (K_sq_sum - mass_k.pow(2).sum()) / (n * m_bar2),             # S/(n·m̄²) — composite alignment
                "train/dead_composites": (mass_k < 0.01 * m_bar).float().mean(),                # fraction with mass < 1% of mean
                "train/dead_features": (mass_j < 0.01 * mass_j.mean()).float().mean(),
            }
        return error + reg, metrics
