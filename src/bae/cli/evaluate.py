"""Evaluate trained autoencoders and maintain a comparison database.

Examples:

    uv run python -m bae.cli.evaluate artifacts/weights/qwen3.5-0.8b-l18-mlp/composite-...
    uv run python -m bae.cli.evaluate artifacts/weights/qwen3.5-0.8b-l18-mlp --include '*aurora*'
    uv run python -m bae.cli.evaluate artifacts/weights/.../ae1 artifacts/weights/.../ae2 --pairwise
    uv run python -m bae.cli.evaluate artifacts/weights/.../ae --scope activation
    uv run python -m bae.cli.evaluate artifacts/weights/.../ae --expensive-weight-metrics

Every eval upserts one row into ``artifacts/evals/comparison.parquet``. That parquet
IS the cache — re-running on an already-evaluated checkpoint with the same key
(checkpoint fingerprint + metric-schema version + activation source/sample size +
expensive-weight-metrics flag) returns the cached row instead of recomputing.
Checkpoints stay immutable: nothing is written into ``<weights>/`` by evaluate.
"""

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import pathlib
from collections.abc import Iterable
from itertools import combinations
from typing import Any

import polars as pl
import torch
from loguru import logger

from bae import ACTIVATIONS, ARTIFACTS, ROOT, Activations, Autoencoder, Composite, Primitive
from bae.analysis import metrics

EVAL_CACHE_VERSION = 4
DEFAULT_DB = ARTIFACTS / "evals" / "comparison.parquet"

N_BATCHES = 4                                                               # 4 x 32 x 256 ~= 32K tokens
SEQ_LEN = 256
BATCH = 32

HEADLINE_COLUMNS = (
    "checkpoint/name",
    "config/kind",
    "config/alpha",
    "config/tags",
    "acts/nmse/mean",
    "acts/nmse/p90",
    "acts/density/mean",
    "acts/dead_latents/quantitative_fraction",
    "weight/pair_cos_max/mean",
    "weight/component_usage/max_over_mean",
)


def _json_default(x: Any) -> Any:
    if isinstance(x, pathlib.Path):
        return str(x)
    if isinstance(x, dt.datetime):
        return x.isoformat()
    raise TypeError(f"{type(x).__name__} is not JSON serialisable")


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _read_json_optional(path: pathlib.Path) -> dict[str, Any]:
    return _read_json(path) if path.exists() else {}


def _rel(path: pathlib.Path) -> str:
    path = path.resolve()
    try:
        return str(path.relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _scalar(value: Any) -> Any:
    """Flatten metadata values so parquet/csv schemas stay stable over time."""
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return json.dumps(value, sort_keys=True)


def _hash_payload(payload: dict[str, Any], *, size: int = 16) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default).encode()
    return hashlib.blake2b(raw, digest_size=size).hexdigest()


def _file_hash(path: pathlib.Path, *, size: int = 16, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.blake2b(digest_size=size)
    with path.open("rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def _is_checkpoint(path: pathlib.Path) -> bool:
    return (path / "config.json").exists() and (path / "model.safetensors").exists()


def _matches(path: pathlib.Path, patterns: Iterable[str]) -> bool:
    text = _rel(path)
    return any(fnmatch.fnmatch(path.name, pat) or fnmatch.fnmatch(text, pat) for pat in patterns)


def _expand_weight_paths(paths: Iterable[pathlib.Path], *,
                         include: list[str], exclude: list[str], limit: int | None) -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for raw in paths:
        path = raw.expanduser().resolve()
        if _is_checkpoint(path):
            candidates = [path]
        elif path.is_dir():
            candidates = sorted({p.parent for p in path.rglob("model.safetensors") if _is_checkpoint(p.parent)})
        else:
            raise FileNotFoundError(f"{raw} is neither a checkpoint folder nor a directory containing checkpoints")

        if not candidates:
            raise FileNotFoundError(f"found no checkpoints under {raw}")

        for candidate in candidates:
            if include and not _matches(candidate, include):
                continue
            if exclude and _matches(candidate, exclude):
                continue
            if candidate not in seen:
                seen.add(candidate)
                out.append(candidate)
            if limit is not None and len(out) >= limit:
                return out
    return out


def _checkpoint_metadata(folder: pathlib.Path, *, hash_weights: bool) -> dict[str, Any]:
    config = _read_json(folder / "config.json")
    source = _read_json_optional(folder / "source.json")
    model_path = folder / "model.safetensors"
    stat = model_path.stat()

    fingerprint_payload: dict[str, Any] = {
        "path": _rel(folder),
        "model_size_bytes": stat.st_size,
        "model_mtime_ns": stat.st_mtime_ns,
        "config": config,
        "source": source,
    }
    if hash_weights:
        fingerprint_payload["model_hash"] = _file_hash(model_path)

    checkpoint_id = _hash_payload(fingerprint_payload)
    row: dict[str, Any] = {
        "checkpoint/id": checkpoint_id,
        "checkpoint/path": _rel(folder),
        "checkpoint/name": folder.name,
        "checkpoint/model_size_bytes": stat.st_size,
        "checkpoint/model_mtime_ns": stat.st_mtime_ns,
        "checkpoint/model_hash": fingerprint_payload.get("model_hash"),
    }
    row |= {f"config/{k}": _scalar(v) for k, v in config.items()}
    row |= {f"source/{k}": _scalar(v) for k, v in source.items()}
    return row


def _checkpoint_id(meta: dict[str, Any]) -> str:
    return str(meta["checkpoint/id"])


def _base_cache(meta: dict[str, Any]) -> dict[str, Any]:
    now = dt.datetime.now(dt.UTC).isoformat()
    return {
        "version": EVAL_CACHE_VERSION,
        "checkpoint_key": _checkpoint_id(meta),
        "checkpoint": meta,
        "created_at": now,
        "updated_at": now,
    }


def _load_db_caches(db_path: pathlib.Path, weights: list[pathlib.Path],
                    metadata: dict[pathlib.Path, dict[str, Any]]) -> dict[pathlib.Path, dict[str, Any]]:
    """Reconstitute the per-checkpoint nested cache structure from comparison-parquet rows
    (the inverse of :func:`_record_from_cache`). The parquet IS the cache — no per-checkpoint
    JSON. Returns ``{folder: cache_dict}`` with empty dicts for never-evaluated checkpoints."""
    if not db_path.exists():
        return {w: {} for w in weights}
    db = pl.read_parquet(db_path)
    if "checkpoint/id" not in db.columns:
        return {w: {} for w in weights}
    by_id: dict[str, dict[str, Any]] = {}
    for row in db.iter_rows(named=True):
        cid = str(row.get("checkpoint/id"))
        if not cid or row.get("eval/version") != EVAL_CACHE_VERSION:
            continue
        cache = {
            "version": EVAL_CACHE_VERSION,
            "checkpoint_key": cid,
            "checkpoint": {k: v for k, v in row.items()
                           if k.startswith(("checkpoint/", "config/", "source/", "data/"))},
            "updated_at": row.get("eval/updated_at"),
        }
        weight_key = {k.removeprefix("eval/weight/"): v for k, v in row.items()
                      if k.startswith("eval/weight/") and v is not None}
        if weight_key:
            cache["weight_key"] = weight_key
            cache["weight"] = {k: v for k, v in row.items() if k.startswith("weight/") and v is not None}
        activation_key = {k.removeprefix("eval/activation/"): v for k, v in row.items()
                          if k.startswith("eval/activation/") and v is not None}
        if activation_key:
            cache["activation_key"] = activation_key
            cache["activation"] = {k: v for k, v in row.items() if k.startswith("acts/") and v is not None}
        by_id[cid] = cache
    return {w: by_id.get(_checkpoint_id(metadata[w]), {}) for w in weights}


def _normalise_cache(cache: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    if cache.get("version") != EVAL_CACHE_VERSION or cache.get("checkpoint_key") != _checkpoint_id(meta):
        return _base_cache(meta)
    cache["checkpoint"] = meta
    return cache


def _activation_path(source: dict[str, Any], override: pathlib.Path | None) -> pathlib.Path:
    if override is not None:
        return override.expanduser().resolve()
    short = str(source["model_name"]).lower().split("/")[-1]
    return ACTIVATIONS / f"{short}-l{int(source['layer']):02d}-{source['hook']}"


def _activation_key(source: dict[str, Any], path: pathlib.Path, *,
                    n_batches: int, batch_size: int, seq_len: int) -> dict[str, Any]:
    manifest = _read_json_optional(path / "manifest.json")
    return {
        "metric_version": EVAL_CACHE_VERSION,
        "activation_path": _rel(path),
        "n_batches": n_batches,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "n_tokens": n_batches * batch_size * seq_len,
        "normalised_tokens": True,
        "model_name": source.get("model_name"),
        "layer": source.get("layer"),
        "hook": source.get("hook"),
        "dataset_name": manifest.get("dataset_name"),
        "dataset_subset": manifest.get("dataset_subset"),
        "cache_seed": manifest.get("seed"),
        "cache_total_tokens": manifest.get("total_tokens"),
    }


def _weight_key(meta: dict[str, Any], *, expensive: bool) -> dict[str, Any]:
    return {
        "metric_version": EVAL_CACHE_VERSION,
        "checkpoint_id": _checkpoint_id(meta),
        "expensive": expensive,
    }


def _same_key(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    return a == b


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _load_acts(source: dict[str, Any], path: pathlib.Path, *,
               n_batches: int, batch_size: int, seq_len: int, device: torch.device) -> torch.Tensor:
    stream = Activations(
        path=path,
        model_name=source["model_name"],
        layer=int(source["layer"]),
        hook=source["hook"],
        seq_len=seq_len,
        batch_size=batch_size,
    )
    acts = torch.cat([a for i, (a, *_) in enumerate(stream) if i < n_batches], dim=0)
    expected = n_batches * batch_size * seq_len
    if acts.size(0) != expected:
        raise RuntimeError(f"{path} yielded {acts.size(0):,} tokens, expected {expected:,}")
    logger.info(f"loaded {acts.size(0):,} eval tokens from {path}")
    return acts.to(device).float()


@torch.inference_mode()
def _evaluate_one(folder: pathlib.Path, cache: dict[str, Any], *,
                  meta: dict[str, Any],
                  want_weight: bool,
                  want_acts: bool,
                  acts: torch.Tensor | None,
                  activation_key: dict[str, Any] | None,
                  expensive_weight_metrics: bool,
                  device: torch.device,
                  fresh: bool) -> dict[str, Any]:
    cache = _normalise_cache(cache, meta)
    weight_key = _weight_key(meta, expensive=expensive_weight_metrics)
    need_w = want_weight and (fresh or "weight" not in cache or not _same_key(cache.get("weight_key"), weight_key))
    need_a = want_acts and (
        fresh
        or "activation" not in cache
        or not _same_key(cache.get("activation_key"), activation_key)
    )

    if not (need_w or need_a):
        logger.info(f"cache hit for {folder.name}")
        return cache
    if need_a and acts is None:
        raise RuntimeError(f"activation metrics requested for {folder}, but no activation batch was loaded")

    logger.info(f"evaluating {folder.name} (weight={need_w}, activation={need_a})")
    ae = Autoencoder.from_path(folder).to(device).float().eval()
    if need_w:
        cache["weight"] = metrics.weight_summary(ae, expensive=expensive_weight_metrics)
        cache["weight_key"] = weight_key
    if need_a:
        cache["activation"] = metrics.activation_summary(ae, acts)
        cache["activation_key"] = activation_key
    cache["updated_at"] = dt.datetime.now(dt.UTC).isoformat()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache


def _record_from_cache(cache: dict[str, Any], *, scope: str) -> dict[str, Any]:
    row = dict(cache["checkpoint"])
    row |= {
        "eval/version": EVAL_CACHE_VERSION,
        "eval/scope": scope,
        "eval/updated_at": cache.get("updated_at"),
    }
    if scope in ("all", "weight") and "weight_key" in cache:
        row |= {f"eval/weight/{k}": _scalar(v) for k, v in cache["weight_key"].items()}
    if scope in ("all", "activation") and "activation_key" in cache:
        row |= {f"eval/activation/{k}": _scalar(v) for k, v in cache["activation_key"].items()}
    if "weight" in cache and scope in ("all", "weight"):
        row |= cache["weight"]
    if "activation" in cache and scope in ("all", "activation"):
        row |= cache["activation"]

    identity_payload = {
        "checkpoint": row["checkpoint/id"],
        "scope": scope,
        "weight_key": cache.get("weight_key") if scope in ("all", "weight") else None,
        "activation_key": cache.get("activation_key") if scope in ("all", "activation") else None,
    }
    row["eval/id"] = _hash_payload(identity_payload)
    return {k: _scalar(v) for k, v in row.items()}


def _upsert_db(records: list[dict[str, Any]], db_path: pathlib.Path) -> pl.DataFrame:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    new = pl.DataFrame(records, infer_schema_length=None)
    if db_path.exists():
        old = pl.read_parquet(db_path)
        if "eval/id" in old.columns:
            old = old.join(new.select("eval/id"), on="eval/id", how="anti")
        full = pl.concat([old, new], how="diagonal_relaxed")
    else:
        full = new

    sort_cols = [c for c in ("source/model_name", "source/layer", "source/hook",
                            "config/kind", "checkpoint/name") if c in full.columns]
    if sort_cols:
        full = full.sort(sort_cols)
    full.write_parquet(db_path)
    logger.info(f"comparison DB now has {full.height:,} rows: {db_path}")
    return full


def _print_headline(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    table = pl.DataFrame(records, infer_schema_length=None)
    cols = [c for c in HEADLINE_COLUMNS if c in table.columns]
    if cols:
        table = table.select(cols)
        if "acts/nmse/mean" in table.columns:
            table = table.sort("acts/nmse/mean")
    pl.Config.set_tbl_rows(table.height)
    pl.Config.set_tbl_cols(min(table.width, 16))
    pl.Config.set_fmt_str_lengths(72)
    print(table)


@torch.inference_mode()
def _print_pairwise(weights: list[pathlib.Path], *, device: torch.device) -> None:
    loaded = {w: Autoencoder.from_path(w).to(device).float().eval() for w in weights}
    candidates = {w: ae for w, ae in loaded.items() if isinstance(ae, (Primitive, Composite))}
    skipped = [w.name for w in loaded if w not in candidates]
    if skipped:
        logger.warning(f"skipping pairwise similarity for non-bilinear checkpoints: {', '.join(skipped)}")
    if len(candidates) < 2:
        return
    print("\nPairwise cross-AE similarity:")
    for a, b in combinations(candidates, 2):
        cross = metrics.cross_ae_similarity(candidates[a], candidates[b])
        print(f"  {a.name} <-> {b.name}: "
              f"frobenius={cross['frobenius']:.4f}  hungarian={cross['hungarian']:.4f}")


def _group_by_activation(weights: list[pathlib.Path], *,
                         activations_override: pathlib.Path | None,
                         n_batches: int, batch_size: int, seq_len: int) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for folder in weights:
        source = _read_json_optional(folder / "source.json")
        if not source:
            raise FileNotFoundError(
                f"{folder} has no source.json, so activation eval cannot find the matching cache. "
                "Use --scope weight for checkpoint-only metrics."
            )
        path = _activation_path(source, activations_override)
        key = _activation_key(source, path, n_batches=n_batches, batch_size=batch_size, seq_len=seq_len)
        group_id = _hash_payload(key)
        group = groups.setdefault(group_id, {"source": source, "path": path, "key": key, "weights": []})
        group["weights"].append(folder)
    return groups


def main() -> None:
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("weights", nargs="+", type=pathlib.Path,
                    help="checkpoint folders or roots to scan for checkpoints")
    ap.add_argument("--scope", choices=("all", "weight", "activation"), default="weight",
                    help="metric family to compute")
    ap.add_argument("--n-batches", type=int, default=N_BATCHES,
                    help=f"activation metric batches to load (default {N_BATCHES} ~= 32K tokens)")
    ap.add_argument("--batch-size", type=int, default=BATCH,
                    help=f"activation reader batch size (default {BATCH})")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN,
                    help=f"activation sequence length (default {SEQ_LEN})")
    ap.add_argument("--activations", type=pathlib.Path,
                    help="override activation cache path; otherwise inferred from source.json")
    ap.add_argument("--include", action="append", default=[],
                    help="fnmatch pattern on checkpoint name or repo-relative path; repeatable")
    ap.add_argument("--exclude", action="append", default=[],
                    help="fnmatch pattern to skip; repeatable")
    ap.add_argument("--limit", type=int,
                    help="cap the number of discovered checkpoints")
    ap.add_argument("--device", default="auto",
                    help="auto, cuda, cuda:0, or cpu (default auto)")
    ap.add_argument("--fresh", action="store_true",
                    help="recompute requested metrics even when the comparison DB has a matching cache key")
    ap.add_argument("--hash-weights", action="store_true",
                    help="hash model.safetensors for checkpoint identity instead of size+mtime only")
    ap.add_argument("--expensive-weight-metrics", action="store_true",
                    help="include SVD/operator-norm and Khatri-Rao eigenspectrum diagnostics")
    ap.add_argument("--db", type=pathlib.Path, default=DEFAULT_DB,
                    help=f"comparison parquet (default {DEFAULT_DB}); point at a scratch path to skip canonical DB")
    ap.add_argument("--pairwise", action="store_true",
                    help="also print pairwise bilinear-form similarity for the selected checkpoints")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    device = _device(args.device)
    weights = _expand_weight_paths(args.weights, include=args.include, exclude=args.exclude, limit=args.limit)
    if not weights:
        raise SystemExit("no checkpoints selected")
    logger.info(f"selected {len(weights):,} checkpoint(s) on device={device}")

    want_weight = args.scope in ("all", "weight")
    want_acts = args.scope in ("all", "activation")
    metadata = {w: _checkpoint_metadata(w, hash_weights=args.hash_weights) for w in weights}
    caches = _load_db_caches(args.db, weights, metadata)
    records: list[dict[str, Any]] = []

    if want_acts:
        groups = _group_by_activation(
            weights,
            activations_override=args.activations,
            n_batches=args.n_batches,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
        )
    else:
        groups = {"weight-only": {"source": {}, "path": None, "key": None, "weights": weights}}

    for group in groups.values():
        acts = None
        if want_acts:
            group_weights = group["weights"]
            group_key = group["key"]
            needs_acts = any(
                args.fresh
                or "activation" not in _normalise_cache(caches[w], metadata[w])
                or not _same_key(_normalise_cache(caches[w], metadata[w]).get("activation_key"), group_key)
                for w in group_weights
            )
            if needs_acts:
                acts = _load_acts(
                    group["source"],
                    group["path"],
                    n_batches=args.n_batches,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    device=device,
                )

        for folder in group["weights"]:
            cache = _evaluate_one(
                folder,
                caches[folder],
                meta=metadata[folder],
                want_weight=want_weight,
                want_acts=want_acts,
                acts=acts,
                activation_key=group["key"],
                expensive_weight_metrics=args.expensive_weight_metrics,
                device=device,
                fresh=args.fresh,
            )
            caches[folder] = cache
            records.append(_record_from_cache(cache, scope=args.scope))

        del acts
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _print_headline(records)
    _upsert_db(records, args.db)
    if args.pairwise:
        _print_pairwise(weights, device=device)


if __name__ == "__main__":
    main()
