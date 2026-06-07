"""AuroraLR — Aurora in the (L+R, L−R) eigen-chart of a bilinear atom. The canonical
bae optimizer for the bilinear factor pair. Vendored from the standalone
``tensor-optimizers`` repo (kept in-tree so canonical training has no external dep);
reuses :func:`bae.train.aurora.aurora` for the per-chart update.

A bilinear atom is a difference of squares:

    (l·x)(r·x) = ½((u·x)² − (v·x)²),   u = (l+r)/√2,  v = (l−r)/√2

so the represented form is `B = sym(l rᵀ) = ½(u uᵀ − v vᵀ)`, and `(u, v)` are its
eigen-directions. In that **fixed orthogonal chart** the L↔R bilinear coupling
diagonalises — exactly when `‖l‖ = ‖r‖` (then `u ⊥ v` and `u, v` are the true
eigenvectors), approximately otherwise, the benign slack Aurora's leverage-uniform
polar already keeps small. So rather than *preconditioning* the coupling (the whole
Khatri-Rao / Compositional-Muon apparatus), we *change chart*: run plain Aurora on
`U = L+R` and `V = L−R` independently, then rotate the update back to `(L, R)`.

Purely optimizer-side: the model keeps `(L, R)`; the √2 Hadamard rotation is fixed
and free; momentum lives in the chart. It's the symmetric special case of
Compositional Muon — where you can *diagonalise* the partner coupling instead of
whitening it — and it's Muon in spirit: a cheap, fixed, approximate geometric move,
no exact projection or constraint (cf. the Finsler / Stiefel-heuristic line of work).
"""
import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer

from bae.train.aurora import aurora

_INV_SQRT2 = 2 ** -0.5


class AuroraLR(Optimizer):
    """Aurora on the `(L+R, L−R)` chart of the bilinear factor pair.

    ``L``, ``R_W`` are the two bilinear factors — same shape, rank atoms on axis 0,
    paired row-wise (row ``k`` of each is atom ``k``). The composition ``C`` is NOT
    handled here; route it through a separate optimizer. Identical hyperparameters to
    :class:`bae.train.aurora.Aurora` — the only difference is the fixed chart."""

    def __init__(self, L: Tensor, R_W: Tensor, *, lr: float = 0.03,
                 weight_decay: float = 1e-3, momentum: float = 0.95, nesterov: bool = True) -> None:
        assert L.ndim == 2 and R_W.shape == L.shape, f"L, R_W must match: {tuple(L.shape)} vs {tuple(R_W.shape)}"
        super().__init__([L, R_W], {"lr": lr, "weight_decay": weight_decay,
                                    "momentum": momentum, "nesterov": nesterov})

    @torch.no_grad()
    def step(self):                                                            # type: ignore[override]
        for group in self.param_groups:
            L, R_W = group["params"]
            lr, wd = group["lr"], group["weight_decay"]
            mu, nesterov = group["momentum"], group["nesterov"]
            if L.grad is None or R_W.grad is None:
                raise RuntimeError("AuroraLR needs gradients on both (L, R_W).")

            # Rotate weights and gradients into the eigen-chart (fixed √2 Hadamard, involutory).
            U = (L + R_W) * _INV_SQRT2
            V = (L - R_W) * _INV_SQRT2
            gU = (L.grad + R_W.grad) * _INV_SQRT2
            gV = (L.grad - R_W.grad) * _INV_SQRT2

            # Plain Aurora on each chart factor; momentum lives in the chart. aurora()
            # updates U/V (and the buffers) in place — same step Aurora would take, here
            # on U=L+R and V=L−R instead of on L and R.
            sU, sV = self.state[L], self.state[R_W]
            if "m" not in sU:
                sU["m"] = torch.zeros_like(L, memory_format=torch.preserve_format)
                sV["m"] = torch.zeros_like(R_W, memory_format=torch.preserve_format)
            aurora(U, gU, sU["m"], eta=lr, weight_decay=wd, mu=mu, nesterov=nesterov)
            aurora(V, gV, sV["m"], eta=lr, weight_decay=wd, mu=mu, nesterov=nesterov)

            # Rotate the updated chart weights back to (L, R_W).
            L.copy_((U + V) * _INV_SQRT2)
            R_W.copy_((U - V) * _INV_SQRT2)
