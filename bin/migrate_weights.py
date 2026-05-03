"""One-shot migration of pre-refactor checkpoint folders to the new layout.

Per checkpoint folder ``<...>/<kind>-v2-<rest>``:
    - Rename folder to ``<...>/<kind>-<rest>`` (drop the ``-v2-`` segment).
    - Rewrite ``config.json``:
        d_hidden = d_model * expansion          # Composite (mixed/dense/mixed-weighted) only
        d_latent = d_model * (bottleneck if Composite else expansion)
        drop:    version, expansion, bottleneck, hoyer_w
        keep:    layer, kind, d_model, hoyer, hook, tags, tiles, k, penalty

After the rename pass, walks every ``vanilla``/``topk`` folder under ``_weights/<base>/``
(and ``production/``) and patches ``model.safetensors`` to include an ``offset`` tensor of
zeros sized ``(d_latent,)``. The new uniform ``loss_fn`` reads ``self.offset`` for every
kind; old vanilla/topk checkpoints predate the parameter so strict-load fails without it.

Walks every immediate subfolder of ``_weights/<base>/`` (and ``production/``) plus
``artifacts/manifolds/<base>/`` (also has ``production/``). Dry-run by default; pass
``--apply`` to mutate.
"""
import argparse
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file

COMPOSITE_KINDS = {"mixed", "dense", "mixed-weighted"}
KNOWN_KINDS = COMPOSITE_KINDS | {"vanilla", "topk"}
OFFSETLESS_KINDS = {"vanilla", "topk"}


def migrate_folder(folder: pathlib.Path, apply: bool) -> None:
    cfg_path = folder / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None

    new_name = folder.name.replace("-v2-", "-", 1)
    new_folder = folder.with_name(new_name)

    if cfg is None:
        # Manifold folder — no config.json; only rename.
        print(f"rename: {folder.name} -> {new_name}")
        if apply and folder != new_folder:
            folder.rename(new_folder)
        return

    kind = cfg["kind"]
    if kind not in KNOWN_KINDS:
        print(f"skip (unknown kind {kind!r}): {folder.name}")
        return

    d_model = cfg["d_model"]
    expansion = cfg["expansion"]
    bottleneck = cfg["bottleneck"]

    new_cfg = {
        "layer": cfg["layer"],
        "kind": kind,
        "d_model": d_model,
        "d_hidden": d_model * expansion if kind in COMPOSITE_KINDS else None,
        "d_latent": d_model * (bottleneck if kind in COMPOSITE_KINDS else expansion),
        "hoyer": cfg["hoyer"],
        "hook": cfg["hook"],
        "tags": cfg["tags"],
        "k": cfg.get("k"),
        "penalty": cfg.get("penalty", 0.1),
        "tiles": cfg["tiles"],
    }

    print(f"rename: {folder.name} -> {new_name}")
    print(f"  config: d_hidden={new_cfg['d_hidden']}, d_latent={new_cfg['d_latent']}  "
          f"(was expansion={expansion}, bottleneck={bottleneck})")

    if apply:
        cfg_path.write_text(json.dumps(new_cfg, indent=2))
        if folder != new_folder:
            folder.rename(new_folder)


def walk(root: pathlib.Path, apply: bool) -> None:
    if not root.exists():
        print(f"skip (missing): {root}")
        return
    for base in sorted(root.iterdir()):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            if child.name == "production":
                for grand in sorted(child.iterdir()):
                    if grand.is_dir() and "-v2-" in grand.name:
                        migrate_folder(grand, apply)
            elif "-v2-" in child.name:
                migrate_folder(child, apply)


def inject_offset(folder: pathlib.Path, apply: bool) -> None:
    """Add ``offset = zeros(d_latent)`` to ``model.safetensors`` if missing. Idempotent."""
    cfg = json.loads((folder / "config.json").read_text())
    if cfg["kind"] not in OFFSETLESS_KINDS:
        return
    sd_path = folder / "model.safetensors"
    with safe_open(str(sd_path), framework="pt") as f:
        if "offset" in f.keys():
            return
        sd = {k: f.get_tensor(k) for k in f.keys()}

    sd["offset"] = torch.zeros(cfg["d_latent"], dtype=next(iter(sd.values())).dtype)
    print(f"  inject offset: {folder.relative_to(folder.parents[2])}")
    if apply:
        tmp = sd_path.with_suffix(".safetensors.tmp")
        save_file(sd, str(tmp))
        tmp.replace(sd_path)


def walk_offsets(root: pathlib.Path, apply: bool) -> None:
    if not root.exists():
        return
    for base in sorted(root.iterdir()):
        if not base.is_dir():
            continue
        candidates = list(base.iterdir()) + list((base / "production").iterdir() if (base / "production").is_dir() else [])
        for folder in sorted(candidates):
            if folder.is_dir() and (folder / "config.json").exists():
                inject_offset(folder, apply)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true", help="actually mutate (default: dry-run)")
    args = ap.parse_args()

    repo = pathlib.Path(__file__).resolve().parents[1]
    walk(repo / "_weights", args.apply)
    walk(repo / "artifacts" / "manifolds", args.apply)
    print("\noffset injection (vanilla/topk):")
    walk_offsets(repo / "_weights", args.apply)

    if not args.apply:
        print("\n[dry-run] no changes written. Pass --apply to execute.")


if __name__ == "__main__":
    main()
