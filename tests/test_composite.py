import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from bae import Autoencoder
from bae.composite import balance_cp_gauge_


def _sym_forms(ae) -> torch.Tensor:
    atoms = torch.einsum(
        "jd,je->jde",
        ae.left.weight.double(),
        ae.right.weight.double(),
    )
    atoms = 0.5 * (atoms + atoms.transpose(-1, -2))
    return torch.einsum("kj,jde->kde", ae.composition.weight.double(), atoms)


@given(d_model=st.integers(min_value=2, max_value=16),
       d_hidden=st.integers(min_value=2, max_value=16),
       d_latent=st.integers(min_value=1, max_value=8),
       n_tokens=st.integers(min_value=1, max_value=16),
       seed=st.integers(min_value=0, max_value=2**31 - 1))
@settings(deadline=None, max_examples=30)
def test_composite_reconstruction_matches_materialized_symmetric_forms(
    d_model, d_hidden, d_latent, n_tokens, seed,
):
    """Load-bearing correctness invariant: ``reconstruction()`` returns the same
    recon_sq / cross / target that you'd get from explicitly materialising the
    symmetric forms ``B_k = Σⱼ C[k,j] · sym(lⱼ rⱼᵀ)`` and computing
    ``‖Σₖ hₖ Bₖ‖²``. Holds across any (d_model, d_hidden, d_latent, n_tokens, seed)."""
    torch.manual_seed(seed)
    ae = Autoencoder.from_config(
        kind="composite", d_model=d_model, d_hidden=d_hidden, d_latent=d_latent,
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


def test_composite_importance_is_symmetric_atom_norm_and_gauge_invariant():
    """``|C[k,j]| · ‖sym(lⱼ rⱼᵀ)‖_F`` per entry, invariant under
    ``(lⱼ, rⱼ) → (s·lⱼ, rⱼ/s)`` (and the absorbing ``C/(pq)`` rescale)."""
    torch.manual_seed(2)
    ae = Autoencoder.from_config(
        kind="composite", d_model=5, d_hidden=9, d_latent=4, alpha=0.0, tiles=1,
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


def test_composite_gauge_init_preserves_symmetric_importance():
    """``balance_cp_gauge_`` is a pure coordinate change: per-atom rescale that
    leaves represented forms invariant. Sparsifier importance must therefore be
    bit-for-bit (modulo eps) unchanged by it."""
    torch.manual_seed(3)
    ae = Autoencoder.from_config(
        kind="composite", d_model=5, d_hidden=9, d_latent=4, alpha=0.0, tiles=1,
    ).double()
    score_before = ae.importance(ae.composition.weight).detach().clone()

    balance_cp_gauge_(
        ae.left.weight.data,
        ae.right.weight.data,
        ae.composition.weight.data,
    )

    assert torch.allclose(ae.importance(ae.composition.weight), score_before, atol=1e-6, rtol=1e-6)
