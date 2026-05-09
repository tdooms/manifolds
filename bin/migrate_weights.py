"""One-shot migration of pre-refactor checkpoint folders to the new layout.

Renames map directly to the *current* kind names (``composite``/``quadratic``/``atomic``/
``topk``), so a checkpoint at any point in the rename history converges in one pass:

    pre-refactor              first pass            current
    ──────────────            ──────────            ───────
    mixed-v2-l*  ─┐                                  ┌─►  composite-l*
    sparse-l*    ─┴─►  composite-l*  ─────────────┐  │
    vanilla-v2-l* ─┐                              │  │
    identity-l*   ─┴─►  atomic-l*  ───────────────┼──┴─►  atomic-l*
    dense-l*     ──────►  quadratic-l*  ──────────┴──────►  quadratic-l*
    mixed-weighted-v2-l*  ──►  composite-weighted-l*
    mixed-decorr-v2-l*    ──►  composite-decorr-l* (load-only orphan)

Per folder:
    - Rename folder + rewrite ``config.json``:
        d_hidden = d_model * expansion          # Composite (composite/quadratic/...) only
        d_latent = d_model * (bottleneck if Composite else expansion)
        kind     = renamed per the table above
        drop:    version, expansion, bottleneck, hoyer_w
        keep:    layer, d_model, hoyer, hook, tags, tiles, k, penalty

After the rename pass, walks every ``atomic``/``topk`` folder under ``_weights/<base>/``
(and ``production/``) and patches ``model.safetensors`` to include an ``offset`` tensor of
zeros sized ``(d_latent,)``. The new uniform ``loss_fn`` reads ``self.offset`` for every
kind; old atomic/topk checkpoints predate the parameter so strict-load fails without it.

Walks every immediate subfolder of ``_weights/<base>/`` (and ``production/``) plus
``artifacts/manifolds/<base>/`` (also has ``production/``). Idempotent — re-runs are
no-ops. Dry-run by default; pass ``--apply`` to mutate.
"""
import argparse
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Old → current kind names. Identity-mapped kinds (composite/quadratic/atomic/topk) absent.
KIND_RENAME = {
    # Pre-refactor names (mixed-v2-...) → current.
    "mixed":          "composite",
    "vanilla":        "atomic",
    "mixed-weighted": "composite-weighted",
    "mixed-decorr":   "composite-decorr",
    # Intermediate names (the refactor that briefly used sparse/dense/identity).
    "sparse":          "composite",
    "dense":           "quadratic",
    "identity":        "atomic",
    "sparse-weighted": "composite-weighted",
    "sparse-decorr":   "composite-decorr",
}
COMPOSITE_KINDS = {"composite", "quadratic", "composite-weighted", "composite-decorr"}
KNOWN_KINDS = COMPOSITE_KINDS | {"atomic", "topk"}                          # registered + composite-decorr (load-only)
OFFSETLESS_KINDS = {"atomic", "topk"}


def _rename_folder_segment(name: str) -> str:
    """``mixed-l18-x16-...`` → ``sparse-l18-x16-...``; also drops a leading ``-v2-`` if
    still present from a partial earlier migration. Idempotent on already-renamed folders."""
    name = name.replace("-v2-", "-", 1)
    for old, new in sorted(KIND_RENAME.items(), key=lambda kv: -len(kv[0])):
        if name.startswith(old + "-"):
            return new + name[len(old):]
    return name


def migrate_folder(folder: pathlib.Path, apply: bool) -> None:
    cfg_path = folder / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else None

    new_name = _rename_folder_segment(folder.name)
    new_folder = folder.with_name(new_name)
    name_changed = folder != new_folder

    if cfg is None:
        # Manifold folder — no config.json; rename only.
        if name_changed:
            if new_folder.exists():
                print(f"skip (collision: dst exists): {folder.name} -> {new_name}")
                return
            print(f"rename: {folder.name} -> {new_name}")
            if apply:
                folder.rename(new_folder)
        return

    old_kind = cfg["kind"]
    new_kind = KIND_RENAME.get(old_kind, old_kind)

    # Already had v1 fields stripped (post-pass-1) but may still need kind rename.
    already_migrated = "expansion" not in cfg
    kind_changed = old_kind != new_kind
    if already_migrated and not name_changed and not kind_changed:
        return
    if already_migrated:
        if name_changed and new_folder.exists():
            print(f"skip (collision: dst exists): {folder.name} -> {new_name}")
            return
        print(f"rename: {folder.name} -> {new_name}  (kind: {old_kind!r} -> {new_kind!r})")
        if apply:
            cfg["kind"] = new_kind
            cfg_path.write_text(json.dumps(cfg, indent=2))
            if name_changed:
                folder.rename(new_folder)
        return

    if new_kind not in KNOWN_KINDS:
        print(f"skip (unknown kind {old_kind!r}): {folder.name}")
        return

    d_model = cfg["d_model"]
    expansion = cfg["expansion"]
    bottleneck = cfg["bottleneck"]

    new_cfg = {
        "layer": cfg["layer"],
        "kind": new_kind,
        "d_model": d_model,
        "d_hidden": d_model * expansion if new_kind in COMPOSITE_KINDS else None,
        "d_latent": d_model * (bottleneck if new_kind in COMPOSITE_KINDS else expansion),
        "hoyer": cfg["hoyer"],
        "hook": cfg["hook"],
        "tags": cfg["tags"],
        "k": cfg.get("k"),
        "penalty": cfg.get("penalty", 0.1),
        "tiles": cfg["tiles"],
    }

    print(f"rename: {folder.name} -> {new_name}")
    print(f"  config: kind={new_kind!r}, d_hidden={new_cfg['d_hidden']}, "
          f"d_latent={new_cfg['d_latent']}")

    if apply:
        cfg_path.write_text(json.dumps(new_cfg, indent=2))
        if name_changed:
            folder.rename(new_folder)


def _is_candidate(folder: pathlib.Path) -> bool:
    """A folder is a migration candidate if its name still uses an old kind prefix or
    legacy ``-v2-`` segment, OR its config.json still carries an old kind."""
    name = folder.name
    if "-v2-" in name or any(name.startswith(old + "-") for old in KIND_RENAME):
        return True
    cfg_path = folder / "config.json"
    if cfg_path.exists():
        return json.loads(cfg_path.read_text()).get("kind") in KIND_RENAME
    return False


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
                    if grand.is_dir() and _is_candidate(grand):
                        migrate_folder(grand, apply)
            elif _is_candidate(child):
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


def migrate_figure_caches(repo: pathlib.Path, apply: bool) -> None:
    """Rename per-kind cache files (pareto/<kind>.feather, similarity/<kind>.safetensors)
    and rewrite the column names inside layers*/layers.feather. Goes via tmp + atomic
    rename to avoid the polars/safetensors mmap-then-write footgun."""
    cache = repo / "artifacts" / "figures" / "cache"
    if not cache.exists():
        return
    print()
    # Per-kind cache files: rename file in place if its stem is an old kind.
    for d in sorted(cache.iterdir()):
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            if f.suffix not in (".feather", ".safetensors"):
                continue
            new_name = KIND_RENAME.get(f.stem)
            if new_name is None:
                continue
            dst = f.with_name(new_name + f.suffix)
            print(f"figure cache rename: {f.relative_to(repo)} -> {dst.name}")
            if apply and not dst.exists():
                f.rename(dst)
    # Rewrite the layers*/layers.feather column names — use polars + tmp + replace.
    try:
        import polars as pl
    except ImportError:
        return
    for f in sorted(cache.glob("layers*/layers.feather")):
        df = pl.read_ipc(f)
        rename = {old: new for old, new in KIND_RENAME.items() if old in df.columns}
        if not rename:
            continue
        print(f"layers.feather columns: {f.relative_to(repo)}: {rename}")
        if apply:
            tmp = f.with_suffix(".feather.tmp")
            df.rename(rename).write_ipc(tmp, compat_level=pl.CompatLevel.oldest())
            tmp.replace(f)


def migrate_frontend_manifest(repo: pathlib.Path, apply: bool) -> None:
    """Rewrite ``frontend/src/lib/manifest.json`` if it points at an old kind prefix."""
    p = repo / "frontend" / "src" / "lib" / "manifest.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    name = data.get("name", "")
    new_name = name
    for old, new in sorted(KIND_RENAME.items(), key=lambda kv: -len(kv[0])):
        prefix = f"{old}-"
        for stem in (prefix, f"production/{prefix}"):
            if stem in new_name:
                new_name = new_name.replace(stem, stem.replace(prefix, f"{new}-"))
                break
    if new_name != name:
        print(f"\nfrontend manifest: {name!r} -> {new_name!r}")
        if apply:
            data["name"] = new_name
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            tmp.replace(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true", help="actually mutate (default: dry-run)")
    args = ap.parse_args()

    repo = pathlib.Path(__file__).resolve().parents[1]
    walk(repo / "_weights", args.apply)
    walk(repo / "artifacts" / "manifolds", args.apply)
    print("\noffset injection (atomic/topk):")
    walk_offsets(repo / "_weights", args.apply)
    migrate_figure_caches(repo, args.apply)
    migrate_frontend_manifest(repo, args.apply)

    if not args.apply:
        print("\n[dry-run] no changes written. Pass --apply to execute.")


if __name__ == "__main__":
    main()
