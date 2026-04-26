"""v2 forward / loss invariants under the canonical centering preprocess (``x − μ``).

The loss is per-token-normalised by ``‖x‖⁴``, so a zero output saturates the per-token error
at 1 regardless of the activation scale. Preprocess is exactly ``x − ae.mu`` and forward
factors as ``(left ∘ preprocess) · (right ∘ preprocess)``.
"""
import pytest
import torch

from autoencoders import Autoencoder


def test_zero_output_saturates_at_one(device):
    d_model = 64
    ae = Autoencoder.from_config(
        "vanilla", version=2, d_model=d_model, expansion=4, hoyer=0.0, layer=0
    ).to(device)

    # Force zero feature output ⇒ recon = 0 and per-token error = target/target = 1.
    with torch.no_grad():
        ae.left.weight.zero_()
        ae.right.weight.zero_()

    x = torch.randn(2, 8, d_model, device=device)
    mask = torch.ones(2, 8, device=device)
    _, metrics = ae.loss_fn(x, mask, torch.tensor(0.0, device=device))

    assert metrics["train/mse"].item() == pytest.approx(1.0, rel=1e-5)


def test_preprocess_subtracts_mu(device):
    """``ae.preprocess(x)`` is exactly ``x − ae.mu`` — single source of truth across forward, loss, analysis."""
    d_model = 64
    ae = Autoencoder.from_config(
        "vanilla", version=2, d_model=d_model, expansion=4, hoyer=0.0, layer=0
    ).to(device).double()

    with torch.no_grad():
        ae.mu.copy_(torch.randn(d_model, device=device, dtype=torch.float64))

    x = torch.randn(4, d_model, device=device, dtype=torch.float64)
    assert torch.equal(ae.preprocess(x), x - ae.mu)


def test_feature_equals_weight_inner_product(device):
    """Forward ``f = left(x) * right(x)`` factors through ``ae.preprocess`` with no hidden steps."""
    ae = Autoencoder.from_config(
        "vanilla", version=2, d_model=32, expansion=4, hoyer=0.0, layer=0
    ).to(device).double()

    x = torch.randn(4, 32, device=device, dtype=torch.float64)
    pre = ae.preprocess(x)

    f = ae(x)
    f_explicit = (pre @ ae.left.weight.T) * (pre @ ae.right.weight.T)

    assert torch.allclose(f, f_explicit, atol=1e-12)
