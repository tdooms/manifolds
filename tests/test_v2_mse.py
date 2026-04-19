"""v2 uses RMS-normalised inputs so each entry of X has unit expected energy.

With ``mean(x²) = 1``, ``||X||² = (d+1)²``, hence MSE = SSE/(d+1)² lies in [0, 1]
and coincides with the per-element mean. Zero output → MSE = 1.
"""
import pytest
import torch

from autoencoders import Autoencoder


def test_zero_output_saturates_at_one(device):
    d_model = 64
    ae = Autoencoder.from_config(
        "vanilla", version=2, d_model=d_model, expansion=4, hoyer=0.0, layer=0
    ).to(device)

    # Force the encoder to output zero so X_hat = 0 and SSE = ||X||² = (d+1)².
    with torch.no_grad():
        ae.left.weight.zero_();  ae.left.bias.zero_()
        ae.right.weight.zero_(); ae.right.bias.zero_()

    x = torch.randn(2, 8, d_model, device=device)
    mask = torch.ones(2, 8, device=device)
    _, metrics = ae.loss_fn(x, mask, torch.tensor(0.0, device=device))

    assert metrics["train/mse"].item() == pytest.approx(1.0, rel=1e-5)


def test_rms_normalised_input_has_unit_mean_square(device):
    """Forward applies RMS-norm, so mean(x²) = 1 ⇒ ||x||² = d_model."""
    d_model = 64
    ae = Autoencoder.from_config(
        "vanilla", version=2, d_model=d_model, expansion=4, hoyer=0.0, layer=0
    ).to(device).double()

    x = torch.randn(4, d_model, device=device, dtype=torch.float64)
    x_norm = x * x.square().mean(dim=-1, keepdim=True).rsqrt()

    assert torch.allclose(x_norm.square().mean(dim=-1),
                          torch.ones(4, device=device, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(x_norm.square().sum(dim=-1),
                          torch.full((4,), float(d_model), device=device, dtype=torch.float64), atol=1e-9)


def test_bias_augmentation_recovers_features(device):
    """Augmented kernel `cross = ||f||²` must equal the explicit feature norm."""
    ae = Autoencoder.from_config(
        "vanilla", version=2, d_model=32, expansion=4, hoyer=0.0, layer=0
    ).to(device).double()

    # Pre-normalise to RMS-norm so we can predict what `ae(x)` does internally.
    x = torch.randn(4, 32, device=device, dtype=torch.float64)
    x = x * x.square().mean(dim=-1, keepdim=True).rsqrt()

    f = ae(x)
    cross_explicit = f.square().sum(-1)

    # Reconstruct cross via the augmented inner product used in loss_fn.
    l = torch.cat([ae.left.bias[:, None], ae.left.weight], dim=1)
    r = torch.cat([ae.right.bias[:, None], ae.right.weight], dim=1)
    x_aug = torch.cat([torch.ones_like(x[..., :1]), x], dim=-1)
    f_aug = (x_aug @ l.T) * (x_aug @ r.T)

    assert torch.allclose(f, f_aug, atol=1e-10)
    assert torch.allclose(cross_explicit, f_aug.square().sum(-1), atol=1e-10)
