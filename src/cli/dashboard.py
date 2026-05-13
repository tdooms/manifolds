"""Bake the dashboard atlas for one autoencoder. One command, one path.

    uv run dashboard _weights/qwen3.5-0.8b/production/composite-l18-x16-b8-h3e-1
    uv run dashboard <weights> sample                     # atlas only, no Claude
    uv run dashboard <weights> describe                   # full Claude labels (existing atlas)
    uv run dashboard <weights> sample describe repoint    # everything, explicit

Default (no positional) = ``sample describe`` (the canonical full pipeline).
``repoint`` is opt-in because it touches the frontend manifest.

Streams the activation cache, builds the per-latent manifolds, lays out the atlas
under ``artifacts/manifolds/<base>/<name>/``. The frontend owns the schemas
(``frontend/src/lib/schemas/atlas.ts``); this CLI is a dumb producer.
"""
import argparse
import json
import pathlib
import time

import torch
from loguru import logger
from torch import Tensor
from transformers import AutoConfig, AutoTokenizer

from analysis import atlas, manifold
from analysis.curation import curate_describe
from analysis.similarity import self_similarity, umap_layout
from analysis.spectrum import encoder_support
from autoencoders import ACTIVATIONS, MANIFOLDS, WEIGHTS, Autoencoder
from autoencoders.utils import Activations

BATCH_SEQS = 32
SEQ_LEN = 256
STEPS = 1024                                                                # ~8M tokens streamed
SAMPLES_PER_LATENT = 1 << 13                                                # 8K tokens kept per latent

# HF model id → human-readable label. Add models here as needed.
MODELS = {"Qwen/Qwen3.5-0.8B": "Qwen 3.5 0.8B"}

PHASES = ("sample", "describe", "repoint")
DEFAULT_PHASES = ("sample", "describe")                                     # repoint is opt-in (touches frontend manifest)


def compute_atlas(ae: Autoencoder, cache: Activations, latent_ids: Tensor,
                  *, model_name: str, name: str) -> dict:
    """Pure compute: stream the cache, run every analysis step, return a plain
    dict. No filesystem writes — that's :func:`atlas.write`'s job. The dict's
    shape is documented by what ``atlas.write`` reads (and ultimately by the
    on-disk Frictionless manifest)."""
    samples, latents = manifold.sample(ae, cache, latent_ids.cuda(),
                                       steps=STEPS, n_samples=SAMPLES_PER_LATENT)
    similarity = self_similarity(ae)
    latents = manifold.describe(samples, latents, similarity)
    packed = manifold.pack(samples, cache.sequences)

    # Active token ids = anything referenced by a context window. Decoded once.
    active_ids = sorted(packed["context"].explode().unique().to_list())
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    vocab = {str(t): tokenizer.decode([int(t)]).replace("\n", " ⏎ ").replace("\t", " ⇥ ")
             for t in active_ids}

    return {
        "latents": latents,
        "packed":  packed,
        "support": encoder_support(ae, latent_ids).cpu(),
        "umap2":   umap_layout(similarity),
        "vocab":   vocab,
        "meta":    {"model_name": model_name, "autoencoder": name, "n_latents": len(latent_ids)},
    }


def sample(weights: pathlib.Path, model_name: str, layer: int, hook: str,
           cache_base: str, name: str, out: pathlib.Path, limit: int | None) -> None:
    """Render the manifold atlas: per-latent feathers + index + vocab + manifest."""
    ae = Autoencoder.from_path(weights).cuda().float()
    ae.canonicalize()
    cache = Activations(path=ACTIVATIONS / cache_base,
                        batch_size=BATCH_SEQS, seq_len=SEQ_LEN,
                        model_name=model_name, layer=layer, hook=hook)

    # Render every latent, including dead ones (support=0). The reservoir copes:
    # weight = ‖proj3‖² is zero for tokens that never fire, so they fall out naturally.
    n_latents = ae.down.weight.shape[0]
    latent_ids = (
        torch.randperm(n_latents, generator=torch.Generator().manual_seed(0))[:limit]
        if limit is not None else torch.arange(n_latents)
    )
    logger.info(f"rendering {len(latent_ids)} of {n_latents}")

    payload = compute_atlas(ae, cache, latent_ids, model_name=model_name, name=name)
    atlas.write(out, payload)
    logger.info(f"sample done — m={len(latent_ids)}, |vocab|={len(payload['vocab'])}")


def describe(out: pathlib.Path) -> None:
    """Full Claude pass labelling every latent. Incremental: existing labels are
    kept; only missing IDs go to Claude. Re-running after threshold/schema
    changes only pays for newcomers."""
    import polars as pl
    ids = pl.read_ipc(out / "index.feather")["latent_id"].to_list()
    vocab_dict = json.loads((out / "vocab.json").read_text())
    cached: dict[int, str] = {
        int(k): v for k, v in json.loads((out / "curated.json").read_text())["labels"].items()
    }
    todo = [cid for cid in ids if cid not in cached]
    fresh = curate_describe(out, todo, vocab_dict) if todo else {"labels": {}}
    merged = {**cached, **fresh["labels"]}
    (out / "curated.json").write_text(json.dumps({"labels": merged}, indent=2))
    logger.info(f"describe done — {len(merged)} labels, {len(todo)} freshly Claude-labeled")


def _model_facts(model_name: str) -> dict:
    """Small, navbar-renderable subset of the model's HF config. Multimodal Qwen3.5 nests
    text knobs under ``text_config``; flat models expose them at the top level."""
    cfg = AutoConfig.from_pretrained(model_name).to_dict()
    text = cfg.get("text_config", cfg)
    return {"d_model": text["hidden_size"], "layers": text["num_hidden_layers"],
            "vocab": text["vocab_size"], "ctx": text["max_position_embeddings"]}


def repoint(weights: pathlib.Path, model_name: str, layer: int, hook: str,
            cache_base: str, name: str) -> None:
    """Write ``frontend/src/lib/manifest.json`` — single source of truth for which AE the
    frontend is pointed at. ``model`` is the HF model's own facts; ``config`` is a declared
    subset of the AE Config so a rename doesn't silently leak into the frontend."""
    cfg = json.loads((weights / "config.json").read_text())
    manifest = {
        "base": cache_base,
        "base_display": MODELS.get(model_name, model_name),
        "name": name,
        "name_display": f"layer {layer}",
        "model": _model_facts(model_name),
        "config": {k: cfg[k] for k in ("kind", "d_model", "d_latent", "hoyer")} |
                  {"layer": layer, "hook": hook},
    }
    pathlib.Path("frontend/src/lib/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"repointed → {cache_base}/{name} (layer {layer}, {cfg['kind']})")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("weights", type=pathlib.Path, help="path to the AE weights folder")
    ap.add_argument("phases", nargs="*", choices=PHASES, default=list(DEFAULT_PHASES),
                    help=f"phases to run; default = {' '.join(DEFAULT_PHASES)}")
    ap.add_argument("--limit", type=int, default=None, help="subsample N alive latents")
    args = ap.parse_args()

    phases: tuple[str, ...] = tuple(args.phases)
    weights = args.weights.resolve()
    src_path = weights / "source.json"
    if not src_path.exists():
        raise SystemExit(f"{src_path} missing — dashboard renders LM-specific data; "
                         f"only AEs trained on transformer activations are supported here.")
    src = json.loads(src_path.read_text())
    model_name, layer, hook = src["model_name"], src["layer"], src["hook"]
    cache_base, *rest = weights.relative_to(WEIGHTS.resolve()).parts
    name = "/".join(rest)
    out = MANIFOLDS / cache_base / name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if "sample" in phases:
        sample(weights, model_name, layer, hook, cache_base, name, out, args.limit)
    if "describe" in phases:
        describe(out)
    if "repoint" in phases:
        repoint(weights, model_name, layer, hook, cache_base, name)
    logger.info(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
