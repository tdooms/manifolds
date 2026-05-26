"""Save / load roundtrip preserves weights and config."""
import json

import pytest
import torch
from safetensors.torch import save_model

from bae import Autoencoder


@pytest.mark.parametrize("kind", ["atomic", "composite", "baseline"])
def test_save_load_roundtrip(tmp_path, device, kind):
    """``save(folder)`` writes ``config.json`` + ``model.safetensors``; ``from_path(folder)``
    reads them back. No global path conventions — the caller owns the destination."""
    kw = dict(kind=kind, d_model=32, d_latent=64, alpha=0.1)
    if kind == "composite":
        kw["d_hidden"] = 128
    if kind == "baseline":
        kw["k"] = 8
    ae = Autoencoder.from_config(**kw).to(device)
    folder = tmp_path / ae.name
    ae.save(folder)
    rebuilt = Autoencoder.from_path(folder).to(device)

    for (k, a), (_, b) in zip(ae.state_dict().items(), rebuilt.state_dict().items()):
        assert torch.equal(a.cpu(), b.cpu()), f"mismatch on {k}"

    assert ae.name == rebuilt.name == folder.name                            # name round-trips through save/load


def test_from_path_translates_legacy_topk_alias_and_drops_provenance_fields(tmp_path):
    """Pre-``bae`` checkpoints used ``kind="topk"`` and inlined ``layer`` / ``hook`` /
    ``model_name`` provenance into ``config.json``. ``_kind_aliases`` rewrites the kind
    and ``_legacy_config_fields`` drops the extras so the rebuild round-trips to Baseline."""
    ae = Autoencoder.from_config(kind="baseline", d_model=8, d_latent=16, alpha=0.0, k=4)
    folder = tmp_path / "legacy"
    folder.mkdir()
    save_model(ae, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({
        "kind": "topk",                                 # pre-rename name → aliases to "baseline"
        "d_model": 8, "d_latent": 16, "alpha": 0.0, "k": 4, "tags": [], "tiles": 1,
        "layer": 12, "hook": "mlp", "model_name": "qwen3.5-0.8b",  # legacy provenance
    }))

    rebuilt = Autoencoder.from_path(folder)

    assert rebuilt.config.kind == "baseline"
    assert rebuilt.config.k == 4
    # Legacy provenance is preserved into a sibling source.json rather than dropped.
    source = json.loads((folder / "source.json").read_text())
    assert source == {"layer": 12, "hook": "mlp", "model_name": "qwen3.5-0.8b"}


def test_from_path_preserves_existing_source_json(tmp_path):
    """If the directory already has a ``source.json``, ``from_path`` does not overwrite
    it — the writer is one-shot migration, not a continuous sync."""
    ae = Autoencoder.from_config(kind="baseline", d_model=8, d_latent=16, alpha=0.0, k=4)
    folder = tmp_path / "current"
    folder.mkdir()
    save_model(ae, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({
        "kind": "baseline", "d_model": 8, "d_latent": 16, "alpha": 0.0, "k": 4,
        "tags": [], "tiles": 1, "layer": 99, "hook": "stale",                     # contradict source.json
    }))
    canonical = {"layer": 12, "hook": "mlp", "model_name": "qwen3.5-0.8b"}
    (folder / "source.json").write_text(json.dumps(canonical))

    Autoencoder.from_path(folder)

    assert json.loads((folder / "source.json").read_text()) == canonical
