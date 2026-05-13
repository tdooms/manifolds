"""Save / load roundtrip preserves weights and config."""
import pytest
import torch

from autoencoders import Autoencoder


@pytest.mark.parametrize("kind", ["atomic", "composite", "topk"])
def test_save_load_roundtrip(tmp_path, device, kind):
    """``save(folder)`` writes ``config.json`` + ``model.safetensors``; ``from_path(folder)``
    reads them back. No global path conventions — the caller owns the destination."""
    kw = dict(kind=kind, d_model=32, d_latent=64, hoyer=0.1)
    if kind == "composite":
        kw["d_hidden"] = 128
    if kind == "topk":
        kw["k"] = 8
    ae = Autoencoder.from_config(**kw).to(device)
    folder = tmp_path / ae.name
    ae.save(folder)
    rebuilt = Autoencoder.from_path(folder).to(device)

    for (k, a), (_, b) in zip(ae.state_dict().items(), rebuilt.state_dict().items()):
        assert torch.equal(a.cpu(), b.cpu()), f"mismatch on {k}"

    assert ae.name == rebuilt.name == folder.name                            # name round-trips through save/load
