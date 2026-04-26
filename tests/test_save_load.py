"""Save / load roundtrip preserves weights and config."""
import json

import pytest
import torch
from safetensors.torch import load_model

from autoencoders import Autoencoder
from autoencoders.base import Config


@pytest.mark.parametrize("kind,version", [("vanilla", 2), ("mixed", 2)])
def test_save_load_roundtrip(tmp_path, device, kind, version):
    ae = Autoencoder.from_config(
        kind, version=version, d_model=32, expansion=4, bottleneck=2,
        hoyer=0.1, layer=0,
    ).to(device)

    ae.save("test-base", root=str(tmp_path), push_to_hub=False)

    folder = tmp_path / "test-base" / ae.config.name
    cfg = Config(**json.loads((folder / "config.json").read_text()))
    rebuilt = Autoencoder._subclasses[(kind, version)](cfg).to(device)
    load_model(rebuilt, str(folder / "model.safetensors"), strict=False)

    for (k, a), (_, b) in zip(ae.state_dict().items(), rebuilt.state_dict().items()):
        assert torch.equal(a.cpu(), b.cpu()), f"mismatch on {k}"
