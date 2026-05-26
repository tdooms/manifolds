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


def _write_legacy_checkpoint(folder, ae, extras):
    """Helper: stage a pre-bae checkpoint with kind="topk" + inlined provenance."""
    folder.mkdir()
    save_model(ae, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps({
        "kind": "topk",                                 # pre-rename name → aliases to "baseline"
        "d_model": 8, "d_latent": 16, "alpha": 0.0, "k": 4, "tags": [], "tiles": 1,
        **extras,
    }))


def test_from_path_aliases_topk_and_captures_legacy_provenance(tmp_path):
    """Pre-``bae`` checkpoints used ``kind="topk"`` and inlined ``layer`` / ``hook`` /
    ``model_name`` into ``config.json``. ``from_path`` aliases the kind and attaches the
    legacy fields to the in-memory AE — read-only on disk so ``from_hub`` doesn't mutate
    HuggingFace's snapshot cache and parallel ``from_path`` calls don't race."""
    ae = Autoencoder.from_config(kind="baseline", d_model=8, d_latent=16, alpha=0.0, k=4)
    folder = tmp_path / "legacy"
    _write_legacy_checkpoint(folder, ae, {"layer": 12, "hook": "mlp", "model_name": "qwen3.5-0.8b"})

    rebuilt = Autoencoder.from_path(folder)

    assert rebuilt.config.kind == "baseline"
    assert rebuilt.config.k == 4
    assert rebuilt._legacy_provenance == {"layer": 12, "hook": "mlp", "model_name": "qwen3.5-0.8b"}
    assert not (folder / "source.json").exists()                              # from_path is read-only


def test_save_writes_source_json_from_captured_legacy_provenance(tmp_path):
    """When an AE loaded from a legacy directory is saved, save() writes the captured
    provenance into a sibling source.json at the new location — preserving LM provenance
    across the from_path → save round-trip."""
    ae = Autoencoder.from_config(kind="baseline", d_model=8, d_latent=16, alpha=0.0, k=4)
    legacy = tmp_path / "legacy"
    _write_legacy_checkpoint(legacy, ae, {"layer": 12, "hook": "mlp", "model_name": "qwen3.5-0.8b"})

    rebuilt = Autoencoder.from_path(legacy)
    out = tmp_path / "out"
    rebuilt.save(out)

    assert json.loads((out / "source.json").read_text()) == {
        "layer": 12, "hook": "mlp", "model_name": "qwen3.5-0.8b",
    }


def test_save_does_not_overwrite_existing_source_json(tmp_path):
    """If the target directory already has a ``source.json``, ``save`` leaves it alone —
    the in-memory legacy fields don't clobber a curator-installed canonical file."""
    ae = Autoencoder.from_config(kind="baseline", d_model=8, d_latent=16, alpha=0.0, k=4)
    legacy = tmp_path / "legacy"
    _write_legacy_checkpoint(legacy, ae, {"layer": 99, "hook": "stale"})

    rebuilt = Autoencoder.from_path(legacy)
    out = tmp_path / "out"
    out.mkdir()
    canonical = {"layer": 12, "hook": "mlp", "model_name": "qwen3.5-0.8b"}
    (out / "source.json").write_text(json.dumps(canonical))
    rebuilt.save(out)

    assert json.loads((out / "source.json").read_text()) == canonical
