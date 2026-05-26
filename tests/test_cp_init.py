import torch

from bae import Autoencoder
from bae.composite import balance_cp_gauge_


def _basis(ae):
    return torch.einsum(
        "kj,jd,je->kde",
        ae.composition.weight.float(),
        ae.left.weight.float(),
        ae.right.weight.float(),
    )


def test_balance_cp_gauge_preserves_composite_function_and_importance():
    torch.manual_seed(0)
    ae = Autoencoder.from_config(
        kind="composite",
        d_model=8,
        d_hidden=16,
        d_latent=8,
        alpha=0.0,
        tiles=1,
    )

    x = torch.randn(5, 8)
    latent_before = ae.encode(x).detach().float()
    basis_before = _basis(ae)
    importance_before = ae.importance(ae.composition.weight).detach().float()

    balance_cp_gauge_(
        ae.left.weight.data,
        ae.right.weight.data,
        ae.composition.weight.data,
    )

    latent_after = ae.encode(x).detach().float()
    basis_after = _basis(ae)
    importance_after = ae.importance(ae.composition.weight).detach().float()

    assert torch.allclose(latent_after, latent_before, atol=1e-5, rtol=1e-5)
    assert torch.allclose(basis_after, basis_before, atol=1e-5, rtol=1e-5)
    assert torch.allclose(importance_after, importance_before, atol=1e-5, rtol=1e-5)


def test_balance_cp_gauge_equalizes_per_atom_storage_norms():
    torch.manual_seed(1)
    ae = Autoencoder.from_config(
        kind="composite",
        d_model=8,
        d_hidden=16,
        d_latent=8,
        alpha=0.0,
        tiles=1,
    )

    balance_cp_gauge_(
        ae.left.weight.data,
        ae.right.weight.data,
        ae.composition.weight.data,
    )

    l_norm = ae.left.weight.float().norm(dim=1)
    r_norm = ae.right.weight.float().norm(dim=1)
    c_norm = ae.composition.weight.float().norm(dim=0)

    assert torch.allclose(l_norm, r_norm, atol=1e-6, rtol=1e-6)
    assert torch.allclose(l_norm, c_norm, atol=1e-6, rtol=1e-6)
