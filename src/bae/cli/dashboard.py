"""Bake the dashboard atlas for one autoencoder. One command, one path.

    uv run dashboard artifacts/weights/qwen3.5-0.8b-l18-mlp/production/composite-x16-b8-h3e-1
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

import polars as pl
import torch
from loguru import logger
from torch import Tensor
from transformers import AutoConfig, AutoTokenizer

from bae import ACTIVATIONS, MANIFOLDS, WEIGHTS, Autoencoder
from bae.analysis import EPSILON, atlas, manifold
from bae.analysis.curation import curate_describe
from bae.analysis.forms import canonicalize
from bae.analysis.similarity import cross_gram
from bae.analysis.spectrum import encoder_support
from bae.utils import Activations

BATCH_SEQS = 32
SEQ_LEN = 256
STEPS = 1024                                                                # ~8M tokens streamed
SAMPLES_PER_LATENT = 1 << 13                                                # 8K tokens kept per latent

# HF model id → human-readable label. Add models here as needed.
MODELS = {"Qwen/Qwen3.5-0.8B": "Qwen 3.5 0.8B"}

PHASES = ("sample", "describe", "repoint")
DEFAULT_PHASES = ("sample", "describe")                                     # repoint opt-in: touches frontend


def compute_atlas(ae: Autoencoder, cache: Activations, latent_ids: Tensor,
                  *, model_name: str, name: str) -> dict:
    """Pure compute: stream the cache, run every analysis step, return a plain
    dict. No filesystem writes — that's :func:`atlas.write`'s job. The dict's
    shape is documented by what ``atlas.write`` reads (and ultimately by the
    on-disk Frictionless manifest)."""
    # umap emits an ImportWarning at module load (tensorflow optional dep);
    # deferring past pytest's strict warning filter avoids a test-time hard fail.
    from umap import UMAP  # noqa: PLC0415
    samples, latents = manifold.sample(ae, cache, latent_ids.cuda(),
                                       steps=STEPS, n_samples=SAMPLES_PER_LATENT)
    F = cross_gram(ae, ae).abs()
    norms = F.diag().sqrt().clamp_min(EPSILON)
    similarity = (F / (norms[:, None] * norms[None, :])).sqrt()             # √|cos(B_k, B_{k'})|
    latents = manifold.describe(samples, latents, similarity)
    packed = manifold.pack(samples, cache.sequences)

    # Active token ids = anything referenced by a context window. Decoded once.
    active_ids = sorted(packed["context"].explode().unique().to_list())
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    vocab = {str(t): tokenizer.decode([int(t)]).replace("\n", " ⏎ ").replace("\t", " ⇥ ")
             for t in active_ids}

    d = (1 - similarity).cpu().numpy()
    umap2 = torch.from_numpy(UMAP(n_components=2, metric="precomputed", random_state=0,
                                  n_neighbors=min(15, d.shape[0] - 1)).fit_transform(d))
    return {
        "latents": latents,
        "packed":  packed,
        "support": encoder_support(ae, latent_ids).cpu(),
        "umap2":   umap2,
        "vocab":   vocab,
        "meta":    {"model_name": model_name, "autoencoder": name, "n_latents": len(latent_ids)},
    }


def sample(weights: pathlib.Path, src: dict, cache_base: str, name: str,
           out: pathlib.Path, limit: int | None) -> None:
    """Render the manifold atlas: per-latent feathers + index + vocab + manifest."""
    ae = Autoencoder.from_path(weights).cuda().float()
    canonicalize(ae)
    cache = Activations(path=ACTIVATIONS / cache_base, batch_size=BATCH_SEQS, seq_len=SEQ_LEN,
                        model_name=src["model_name"], layer=src["layer"], hook=src["hook"])

    # Render every latent, including dead ones (support=0). The reservoir copes:
    # weight = ‖proj3‖² is zero for tokens that never fire, so they fall out naturally.
    n_latents = ae.composition.weight.shape[0]
    # Always randomise order so subsampling is unbiased; ``limit=None`` means "all of them"
    # but the shuffle still applies (deterministic across re-runs via the fixed seed).
    latent_ids = torch.randperm(n_latents, generator=torch.Generator().manual_seed(0))
    if limit is not None:
        latent_ids = latent_ids[:limit]
    logger.info(f"rendering {len(latent_ids)} of {n_latents}")

    payload = compute_atlas(ae, cache, latent_ids, model_name=src["model_name"], name=name)
    atlas.write(out, payload)
    logger.info(f"sample done — m={len(latent_ids)}, |vocab|={len(payload['vocab'])}")


def describe(out: pathlib.Path) -> None:
    """Full Claude pass labelling every latent. Incremental: existing labels are
    kept; only missing IDs go to Claude. Re-running after threshold/schema
    changes only pays for newcomers."""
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


def repoint(weights: pathlib.Path, src: dict, cache_base: str, name: str) -> None:
    """Write ``frontend/src/lib/manifest.json`` — single source of truth for which AE the
    frontend is pointed at. ``model`` is the HF model's own facts; ``config`` is a declared
    subset of the AE Config so a rename doesn't silently leak into the frontend."""
    cfg = json.loads((weights / "config.json").read_text())
    # Multimodal Qwen3.5 nests text knobs under ``text_config``; flat models expose them at the top.
    hf = AutoConfig.from_pretrained(src["model_name"]).to_dict()
    text = hf.get("text_config", hf)
    manifest = {
        "base": cache_base,
        "base_display": MODELS.get(src["model_name"], src["model_name"]),
        "name": name,
        "name_display": f"layer {src['layer']}",
        "model": {"d_model": text["hidden_size"], "layers": text["num_hidden_layers"],
                  "vocab": text["vocab_size"], "ctx": text["max_position_embeddings"]},
        "config": {k: cfg[k] for k in ("kind", "d_model", "d_latent", "alpha")} |
                  {"layer": src["layer"], "hook": src["hook"]},
    }
    pathlib.Path("frontend/src/lib/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"repointed → {cache_base}/{name} (layer {src['layer']}, {cfg['kind']})")


def main() -> None:
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("weights", type=pathlib.Path, help="path to the AE weights folder")
    ap.add_argument("phases", nargs="*", choices=PHASES, default=list(DEFAULT_PHASES),
                    help=f"phases to run; default = {' '.join(DEFAULT_PHASES)}")
    ap.add_argument("--limit", type=int, default=None, help="subsample N alive latents")
    args = ap.parse_args()

    phases: tuple[str, ...] = tuple(args.phases)
    weights = args.weights.resolve()
    src = json.loads((weights / "source.json").read_text())
    cache_base, *rest = weights.relative_to(WEIGHTS.resolve()).parts
    name = "/".join(rest)
    out = MANIFOLDS / cache_base / name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if "sample" in phases:
        sample(weights, src, cache_base, name, out, args.limit)
    if "describe" in phases:
        describe(out)
    if "repoint" in phases:
        repoint(weights, src, cache_base, name)
    logger.info(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
