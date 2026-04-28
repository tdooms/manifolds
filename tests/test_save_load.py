"""Save / load roundtrip preserves weights and config."""
import json

import pytest
import torch
from safetensors.torch import load_model

from autoencoders import Autoencoder
from autoencoders.base import Config
from autoencoders.paths import WEIGHTS


@pytest.mark.parametrize("kind,version", [("vanilla", 2), ("mixed", 2)])
def test_save_load_roundtrip(tmp_path, monkeypatch, device, kind, version):
    """Redirect WEIGHTS to tmp_path so the canonical ``WEIGHTS/<base>/<name>/`` layout lands
    under the test fixture instead of the real repo's ``_weights/``."""
    monkeypatch.setattr("autoencoders.base.WEIGHTS", tmp_path)
    ae = Autoencoder.from_config(
        kind, version=version, d_model=32, expansion=4, bottleneck=2,
        hoyer=0.1, layer=0,
    ).to(device)
    ae.save("test-base")

    folder = tmp_path / "test-base" / ae.config.name
    cfg = Config(**json.loads((folder / "config.json").read_text()))
    rebuilt = Autoencoder._subclasses[(kind, version)](cfg).to(device)
    load_model(rebuilt, str(folder / "model.safetensors"), strict=False)

    for (k, a), (_, b) in zip(ae.state_dict().items(), rebuilt.state_dict().items()):
        assert torch.equal(a.cpu(), b.cpu()), f"mismatch on {k}"

    assert ae.config.name == cfg.name == folder.name                        # name round-trips through save/load
    _ = WEIGHTS                                                             # touch import for static analyzers
