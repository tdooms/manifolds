"""v2 forward / loss invariants. Forward is ``f = left(x) * right(x)`` with no preprocess;
the loss is per-token-normalised by ``‖x‖⁴`` so a zero output saturates at 1 regardless
of activation scale.
"""
import pytest
import torch

from autoencoders import Autoencoder


def test_zero_output_saturates_at_one(device):
    d_model = 64
    ae = Autoencoder.from_config(
        "vanilla", version=2, d_model=d_model, expansion=4, hoyer=0.0, layer=0
    ).to(device)

    with torch.no_grad():
        ae.left.weight.zero_()
        ae.right.weight.zero_()

    x = torch.randn(16, d_model, device=device)
    _, metrics = ae.loss_fn(x, torch.tensor(0.0, device=device))
    assert metrics["train/mse"].item() == pytest.approx(1.0, rel=1e-5)


def test_feature_equals_weight_inner_product(device):
    """Forward ``f = (left·x) ⊙ (right·x)`` is the bare bilinear product — no centering, no preprocess."""
    ae = Autoencoder.from_config(
        "vanilla", version=2, d_model=32, expansion=4, hoyer=0.0, layer=0
    ).to(device).double()

    x = torch.randn(4, 32, device=device, dtype=torch.float64)
    f = ae(x)
    f_explicit = (x @ ae.left.weight.T) * (x @ ae.right.weight.T)
    assert torch.allclose(f, f_explicit, atol=1e-12)


def test_mixed_cross_term_equals_h_squared(device):
    """For Mixed, ``g·f = ‖h‖²`` where g = D⊤h, h = Df. This is why ``cross = h.square().sum(-1)``
    in the loss — it's literally the inner product ⟨recon, xx⊤⟩ via the rank-1 expansion.
    """
    ae = Autoencoder.from_config(
        "mixed", version=2, d_model=32, expansion=4, bottleneck=2, hoyer=0.0, layer=0
    ).to(device).double()
    x = torch.randn(8, 32, device=device, dtype=torch.float64)
    f = (x @ ae.left.weight.T) * (x @ ae.right.weight.T)
    h = ae.down(f)
    g = h @ ae.down.weight                                                  # D⊤h
    assert torch.allclose((g * f).sum(-1), h.square().sum(-1), atol=1e-10)


def test_offset_does_not_leak_into_forward(device):
    """``self.offset`` lives only in the regulariser path. ``forward(x)`` is offset-invariant."""
    ae = Autoencoder.from_config(
        "mixed", version=2, d_model=32, expansion=4, bottleneck=2, hoyer=0.0, layer=0
    ).to(device).double()
    x = torch.randn(4, 32, device=device, dtype=torch.float64)
    f0 = ae(x).clone()

    with torch.no_grad():
        ae.offset.copy_(torch.randn_like(ae.offset) * 5.0)
    f1 = ae(x)
    assert torch.equal(f0, f1)


@pytest.mark.parametrize("hoyer", [0.0, 0.3, 1.0])
def test_train_hoyer_metric_logs_mean_density(device, hoyer):
    """``train/hoyer`` is the *unweighted* mean per-composite density — the comparable scalar
    across runs regardless of HOYER_POWER and α. The loss internally uses ``d.pow(p).mean()``
    for sharper aggregation; the metric stays as ``d.mean()``.
    """
    from autoencoders.utils import density
    ae = Autoencoder.from_config(
        "mixed", version=2, d_model=32, expansion=4, bottleneck=2, hoyer=hoyer, layer=0
    ).to(device).double()
    x = torch.randn(16, 32, device=device, dtype=torch.float64)
    _, metrics = ae.loss_fn(x, torch.tensor(1.0, device=device))

    f = (x @ ae.left.weight.T) * (x @ ae.right.weight.T)
    h = ae.down(f)
    expected = density(h + ae.offset, dim=0).mean()
    assert torch.allclose(metrics["train/hoyer"], expected, atol=1e-10)
