"""Aurora optimizer — polar primitive + Aurora update + isotropic-leverage claim.

Tests the vendored official Tilde implementation (see :mod:`bae.aurora`). The headline
test (:func:`test_isotropic_leverage`) is the direct experimental claim from the
`Aurora blog post <https://blog.tilderesearch.com/blog/aurora>`_: Aurora's update should
have a tighter row-leverage distribution than plain :func:`polar` when the input is
anisotropic, with the mean closer to the target ``n/m``.
"""
import torch
from torch.optim import Muon

from bae.aurora import Aurora, aurora, polar


def test_polar_orthogonal_columns():
    """polar(M) has orthonormal columns: UᵀU ≈ I_n (left-semi-orthogonal). Loose tolerance
    because the 12-step simple-quintic is bf16 and approximate."""
    torch.manual_seed(0)
    M = torch.randn(2048, 128)
    U = polar(M)
    gram = U.float().T @ U.float()
    assert torch.allclose(gram, torch.eye(128), atol=0.1)


def test_polar_handles_wide_input():
    """Wide inputs (m < n) should be transposed in/out; output shape == input shape."""
    torch.manual_seed(0)
    M = torch.randn(64, 512)
    U = polar(M)
    assert U.shape == M.shape


def test_isotropic_leverage():
    """The headline Aurora claim: when the input gradient has anisotropic row norms,
    Aurora's update should have a tighter row-leverage distribution than plain polar."""
    torch.manual_seed(0)
    m, n = 2048, 128

    G = torch.randn(m, n)
    weights = torch.ones(m)
    weights[: m // 4] = 0.01                                                  # 25% deeply suppressed rows
    G.mul_(weights[:, None])

    # Plain polar (Muon's effective direction):
    muon_U = polar(G).float()
    lev_muon = muon_U.norm(dim=1).pow(2)

    # Aurora's update: run one full step on W=0 with eta=1, wd=0; recover update = -W.
    W = torch.zeros_like(G)
    mom = torch.zeros_like(G)
    aurora(W, G.clone(), mom, eta=1.0, weight_decay=0.0)
    aurora_U = -W.float()
    lev_aurora = aurora_U.norm(dim=1).pow(2)

    # Relative spread (Aurora applies aspect-ratio scaling, so compare normalised).
    spread_muon = lev_muon.std() / lev_muon.mean()
    spread_aurora = lev_aurora.std() / lev_aurora.mean()
    assert spread_aurora < 0.5 * spread_muon, (
        f"Aurora relative-spread {spread_aurora:.4f} not tight vs Muon {spread_muon:.4f}"
    )


def test_step_runs_and_decreases_loss():
    """End-to-end: an Aurora step on a synthetic regression should decrease the loss.
    Same protocol as a Muon-trained baseline — both must converge to the target."""
    torch.manual_seed(0)
    target = torch.randn(512, 64)
    w_aurora = torch.zeros_like(target).requires_grad_()
    w_muon = torch.zeros_like(target).requires_grad_()
    opt_aurora = Aurora([w_aurora], lr=0.05, weight_decay=0)
    opt_muon = Muon([w_muon], lr=0.05, weight_decay=0)

    losses_aurora, losses_muon = [], []
    for _ in range(200):
        for w, opt, log in [(w_aurora, opt_aurora, losses_aurora), (w_muon, opt_muon, losses_muon)]:
            opt.zero_grad()
            loss = (w - target).square().mean()
            loss.backward()
            opt.step()
            log.append(loss.item())

    assert losses_aurora[-1] < 0.25 * losses_aurora[0]
    assert losses_muon[-1] < 0.25 * losses_muon[0]
