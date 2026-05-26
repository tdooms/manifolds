import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from bae import Autoencoder
from bae.composite import balance_cp_gauge_


def _copy_cp_(dst, src) -> None:
    with torch.no_grad():
        dst.left.weight.copy_(src.left.weight)
        dst.right.weight.copy_(src.right.weight)
        dst.composition.weight.copy_(src.composition.weight)


def _sym_forms(ae) -> torch.Tensor:
    atoms = torch.einsum(
        "jd,je->jde",
        ae.left.weight.double(),
        ae.right.weight.double(),
    )
    atoms = 0.5 * (atoms + atoms.transpose(-1, -2))
    return torch.einsum("kj,jde->kde", ae.composition.weight.double(), atoms)


def _tr0_forms(ae) -> torch.Tensor:
    atoms = torch.einsum(
        "jd,je->jde",
        ae.left.weight.double(),
        ae.right.weight.double(),
    )
    atoms = 0.5 * (atoms + atoms.transpose(-1, -2))
    eye = torch.eye(ae.config.d_model, dtype=atoms.dtype, device=atoms.device)
    trace = atoms.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    atoms = atoms - trace[:, None, None] * eye[None, :, :] / ae.config.d_model
    return torch.einsum("kj,jde->kde", ae.composition.weight.double(), atoms)


def _centered_targets(x: torch.Tensor) -> torch.Tensor:
    xx = torch.einsum("nd,ne->nde", x, x)
    return xx - xx.mean(dim=0, keepdim=True)


def _sym_mse(ae, x: torch.Tensor) -> torch.Tensor:
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    latent = ae.encode(x)
    recon_sq, cross, target = ae.reconstruction(latent, x)
    return (recon_sq - 2 * cross + target).mean()


def _mse(ae, x: torch.Tensor) -> torch.Tensor:
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    latent = ae.encode(x)
    recon_sq, cross, target = ae.reconstruction(latent, x)
    return (recon_sq - 2 * cross + target).mean()


@given(d_model=st.integers(min_value=2, max_value=16),
       d_hidden=st.integers(min_value=2, max_value=16),
       d_latent=st.integers(min_value=1, max_value=8),
       n_tokens=st.integers(min_value=1, max_value=16),
       seed=st.integers(min_value=0, max_value=2**31 - 1))
@settings(deadline=None, max_examples=30)
def test_symcomposite_reconstruction_matches_materialized_symmetric_forms(
    d_model, d_hidden, d_latent, n_tokens, seed,
):
    """Load-bearing correctness invariant: ``reconstruction()`` returns the same
    recon_sq / cross / target that you'd get from explicitly materialising the
    symmetric forms ``B_k`` and computing ⟨xx^T, B_k⟩. Property: holds across any
    (d_model, d_hidden, d_latent, n_tokens, seed)."""
    torch.manual_seed(seed)
    ae = Autoencoder.from_config(
        kind="symcomposite", d_model=d_model, d_hidden=d_hidden, d_latent=d_latent,
        alpha=0.0, tiles=1,
    ).double()
    x = torch.randn(n_tokens, d_model, dtype=torch.float64)

    latent = ae.encode(x)
    recon_sq, cross, target = ae.reconstruction(latent, x)
    forms = _sym_forms(ae)
    materialized = torch.einsum("nk,kde->nde", latent.double(), forms)

    assert torch.allclose(recon_sq.double(), materialized.square().sum(dim=(-2, -1)), atol=1e-5, rtol=1e-5)
    assert torch.allclose(cross.double(), latent.double().square().sum(dim=-1), atol=1e-12, rtol=1e-12)
    assert torch.allclose(target.double(), x.square().sum(dim=-1).square(), atol=1e-12, rtol=1e-12)


def test_symcomposite_loss_is_storage_loss_minus_antisymmetric_energy():
    torch.manual_seed(1)
    storage = Autoencoder.from_config(
        kind="composite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    sym = Autoencoder.from_config(
        kind="symcomposite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    _copy_cp_(sym, storage)
    x = torch.randn(11, 6, dtype=torch.float64)

    latent_storage = storage.encode(x)
    latent_sym = sym.encode(x)
    storage_recon_sq, storage_cross, storage_target = storage.reconstruction(latent_storage, x)
    sym_recon_sq, storage_recon_from_sym, sym_cross, sym_target = sym.reconstruction_parts(latent_sym, x)

    storage_loss = storage_recon_sq - 2 * storage_cross + storage_target
    sym_loss = sym_recon_sq - 2 * sym_cross + sym_target

    assert torch.allclose(latent_sym, latent_storage, atol=1e-12, rtol=1e-12)
    assert torch.allclose(storage_recon_from_sym, storage_recon_sq, atol=1e-5, rtol=1e-5)
    assert torch.all(sym_loss <= storage_loss + 1e-5)
    assert torch.allclose(
        (storage_loss - sym_loss).double(),
        (storage_recon_sq - sym_recon_sq).double(),
        atol=1e-5,
        rtol=1e-5,
    )


def test_symcomposite_importance_is_symmetric_atom_norm_and_gauge_invariant():
    torch.manual_seed(2)
    ae = Autoencoder.from_config(
        kind="symcomposite", d_model=5, d_hidden=9, d_latent=4, alpha=0.0, tiles=1,
    ).double()

    left = ae.left.weight
    right = ae.right.weight
    l2 = left.square().sum(dim=1)
    r2 = right.square().sum(dim=1)
    dot = (left * right).sum(dim=1)
    expected_norm = (0.5 * (l2 * r2 + dot.square())).sqrt()
    score_before = ae.importance(ae.composition.weight).detach().clone()

    assert torch.allclose(score_before, ae.composition.weight.abs() * expected_norm[None, :])

    p = torch.linspace(0.5, 1.7, ae.config.d_hidden, dtype=torch.float64)
    q = torch.linspace(1.9, 0.6, ae.config.d_hidden, dtype=torch.float64)
    with torch.no_grad():
        ae.left.weight.mul_(p[:, None])
        ae.right.weight.mul_(q[:, None])
        ae.composition.weight.div_((p * q)[None, :])

    assert torch.allclose(ae.importance(ae.composition.weight), score_before, atol=1e-6, rtol=1e-6)


def test_symcomposite_gauge_init_preserves_symmetric_importance():
    torch.manual_seed(3)
    ae = Autoencoder.from_config(
        kind="symcomposite", d_model=5, d_hidden=9, d_latent=4, alpha=0.0, tiles=1,
    ).double()
    score_before = ae.importance(ae.composition.weight).detach().clone()

    balance_cp_gauge_(
        ae.left.weight.data,
        ae.right.weight.data,
        ae.composition.weight.data,
    )

    assert torch.allclose(ae.importance(ae.composition.weight), score_before, atol=1e-6, rtol=1e-6)


def test_symcomposite_exact_c_scale_solve_lowers_current_batch_mse():
    torch.manual_seed(4)
    ae = Autoencoder.from_config(
        kind="symcomposite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    x = torch.randn(13, 6, dtype=torch.float64)
    with torch.no_grad():
        ae.composition.weight.mul_(0.2)

    before = _sym_mse(ae, x)
    metrics = ae.solve_composition_scale_(x)
    after = _sym_mse(ae, x)

    assert metrics["c_scale_solve_factor"] > 0.0
    assert after <= before + 1e-6


def test_symcenter_reconstruction_matches_materialized_centered_symmetric_forms():
    torch.manual_seed(9)
    ae = Autoencoder.from_config(
        kind="symcentercomposite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    x = torch.randn(7, 6, dtype=torch.float64)

    latent = ae.encode(x)
    recon_sq, cross, target = ae.reconstruction(latent, x)
    forms = _sym_forms(ae)
    materialized = torch.einsum("nk,kde->nde", latent.double(), forms)
    centered = _centered_targets(x)

    assert torch.allclose(recon_sq.double(), materialized.square().sum(dim=(-2, -1)), atol=1e-5, rtol=1e-5)
    assert torch.allclose(cross.double(), (materialized * centered).sum(dim=(-2, -1)), atol=1e-5, rtol=1e-5)
    assert torch.allclose(cross.double(), latent.double().square().sum(dim=-1), atol=1e-5, rtol=1e-5)
    assert torch.allclose(target.double(), centered.square().sum(dim=(-2, -1)), atol=1e-12, rtol=1e-12)


def test_symcenter_batch_centering_weakly_lowers_same_operator_mse():
    torch.manual_seed(10)
    sym = Autoencoder.from_config(
        kind="symcomposite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    centered = Autoencoder.from_config(
        kind="symcentercomposite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    _copy_cp_(centered, sym)
    x = torch.randn(23, 6, dtype=torch.float64)

    assert _mse(centered, x) <= _mse(sym, x) + 1e-6


def test_symcenter_exact_c_scale_solve_lowers_current_batch_mse():
    torch.manual_seed(11)
    ae = Autoencoder.from_config(
        kind="symcentercomposite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    x = torch.randn(13, 6, dtype=torch.float64)
    with torch.no_grad():
        ae.composition.weight.mul_(0.2)

    before = _mse(ae, x)
    metrics = ae.solve_composition_scale_(x)
    after = _mse(ae, x)

    assert metrics["c_scale_solve_factor"] > 0.0
    assert after <= before + 1e-6


def test_symtr0_reconstruction_matches_materialized_traceless_forms():
    torch.manual_seed(5)
    ae = Autoencoder.from_config(
        kind="symtr0composite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    x = torch.randn(7, 6, dtype=torch.float64)

    latent = ae.encode(x)
    recon_sq, cross, target = ae.reconstruction(latent, x)
    forms = _tr0_forms(ae)
    materialized = torch.einsum("nk,kde->nde", latent.double(), forms)
    xx = torch.einsum("nd,ne->nde", x, x)
    eye = torch.eye(ae.config.d_model, dtype=torch.float64)
    tr0_target = xx - x.square().sum(dim=-1)[:, None, None] * eye[None, :, :] / ae.config.d_model

    assert torch.allclose(recon_sq.double(), materialized.square().sum(dim=(-2, -1)), atol=1e-5, rtol=1e-5)
    assert torch.allclose(cross.double(), (materialized * tr0_target).sum(dim=(-2, -1)), atol=1e-5, rtol=1e-5)
    assert torch.allclose(cross.double(), latent.double().square().sum(dim=-1), atol=1e-5, rtol=1e-5)
    assert torch.allclose(target.double(), tr0_target.square().sum(dim=(-2, -1)), atol=1e-12, rtol=1e-12)


def test_symtr0_loss_removes_trace_and_antisymmetric_energy():
    torch.manual_seed(6)
    ae = Autoencoder.from_config(
        kind="symtr0composite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    x = torch.randn(11, 6, dtype=torch.float64)

    latent = ae.encode(x)
    tr0_recon_sq, sym_recon_sq, storage_recon_sq, cross, target = ae.reconstruction_parts(latent, x)
    tr0_loss = tr0_recon_sq - 2 * cross + target
    sym_storage_loss = sym_recon_sq - 2 * cross + target
    raw_storage_loss = storage_recon_sq - 2 * cross + target

    assert torch.all(tr0_loss <= sym_storage_loss + 1e-5)
    assert torch.all(sym_storage_loss <= raw_storage_loss + 1e-5)
    assert torch.allclose((sym_storage_loss - tr0_loss).double(), (sym_recon_sq - tr0_recon_sq).double())
    assert torch.allclose((raw_storage_loss - sym_storage_loss).double(), (storage_recon_sq - sym_recon_sq).double())


def test_symtr0_importance_is_traceless_atom_norm_and_gauge_invariant():
    torch.manual_seed(7)
    ae = Autoencoder.from_config(
        kind="symtr0composite", d_model=5, d_hidden=9, d_latent=4, alpha=0.0, tiles=1,
    ).double()

    left = ae.left.weight
    right = ae.right.weight
    l2 = left.square().sum(dim=1)
    r2 = right.square().sum(dim=1)
    tau = (left * right).sum(dim=1)
    expected_norm = (0.5 * l2 * r2 + (0.5 - 1.0 / ae.config.d_model) * tau.square()).sqrt()
    score_before = ae.importance(ae.composition.weight).detach().clone()

    assert torch.allclose(score_before, ae.composition.weight.abs() * expected_norm[None, :])

    p = torch.linspace(0.5, 1.7, ae.config.d_hidden, dtype=torch.float64)
    q = torch.linspace(1.9, 0.6, ae.config.d_hidden, dtype=torch.float64)
    with torch.no_grad():
        ae.left.weight.mul_(p[:, None])
        ae.right.weight.mul_(q[:, None])
        ae.composition.weight.div_((p * q)[None, :])

    assert torch.allclose(ae.importance(ae.composition.weight), score_before, atol=1e-6, rtol=1e-6)


def test_symtr0_exact_c_scale_solve_lowers_current_batch_mse():
    torch.manual_seed(8)
    ae = Autoencoder.from_config(
        kind="symtr0composite", d_model=6, d_hidden=10, d_latent=5, alpha=0.0, tiles=1,
    ).double()
    x = torch.randn(13, 6, dtype=torch.float64)
    with torch.no_grad():
        ae.composition.weight.mul_(0.2)

    before = _mse(ae, x)
    metrics = ae.solve_composition_scale_(x)
    after = _mse(ae, x)

    assert metrics["c_scale_solve_factor"] > 0.0
    assert after <= before + 1e-6
