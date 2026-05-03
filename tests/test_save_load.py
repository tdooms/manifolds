"""Save / load roundtrip preserves weights and config."""
import json

import pytest
import torch
from safetensors.torch import load_model

from autoencoders import Autoencoder
from autoencoders.base import Config
from autoencoders.paths import WEIGHTS


@pytest.mark.parametrize("kind", ["identity", "sparse", "topk"])
def test_save_load_roundtrip(tmp_path, monkeypatch, device, kind):
    """Redirect WEIGHTS to tmp_path so the canonical ``WEIGHTS/<base>/<name>/`` layout lands
    under the test fixture instead of the real repo's ``_weights/``."""
    monkeypatch.setattr("autoencoders.base.WEIGHTS", tmp_path)
    kw = dict(kind=kind, d_model=32, d_latent=64, hoyer=0.1, layer=0)
    if kind == "sparse":
        kw["d_hidden"] = 128
    if kind == "topk":
        kw["k"] = 8
    ae = Autoencoder.from_config(**kw).to(device)
    ae.save("test-base")

    folder = tmp_path / "test-base" / ae.name
    cfg = Config(**json.loads((folder / "config.json").read_text()))
    rebuilt = Autoencoder._subclasses[kind](cfg).to(device)
    load_model(rebuilt, str(folder / "model.safetensors"), strict=True)

    for (k, a), (_, b) in zip(ae.state_dict().items(), rebuilt.state_dict().items()):
        assert torch.equal(a.cpu(), b.cpu()), f"mismatch on {k}"

    assert ae.name == rebuilt.name == folder.name                            # name round-trips through save/load
    _ = WEIGHTS                                                              # touch import for static analyzers
