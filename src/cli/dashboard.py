"""Bake the dashboard data for one autoencoder. One command, one path.

    uv run dashboard _weights/qwen3.5-0.8b/production/composite-l18-x16-b8-h3e-1
    uv run dashboard <weights> --sample                # dump only, no Claude
    uv run dashboard <weights> --describe              # full Claude labels (existing dump)
    uv run dashboard <weights> --repoint               # bump frontend manifest

Streams the activation cache, builds the manifold, writes per-latent feathers + JSONs +
``index.feather`` + ``vocab.json`` under ``artifacts/manifolds/<base>/<name>/``.
"""
import argparse
import json
import pathlib
import time

import polars as pl
import torch
from loguru import logger
from transformers import AutoConfig, AutoTokenizer

from analysis import manifold
from analysis.curation import curate_describe
from analysis.similarity import self_similarity, umap_layout
from analysis.spectrum import encoder_support
from autoencoders import ACTIVATIONS, MANIFOLDS, WEIGHTS, Autoencoder
from autoencoders.utils import Activations

BATCH_SEQS = 32
SEQ_LEN = 256
STEPS = 1024                                                                # ~8M tokens streamed
SAMPLES_PER_LATENT = 1 << 13                                                # 8K tokens kept per latent

# base dir → (HF model id, human-readable label). Add models here as needed.
MODELS = {"qwen3.5-0.8b": ("Qwen/Qwen3.5-0.8B", "Qwen 3.5 0.8B")}


def sample(weights: pathlib.Path, base: str, name: str, out: pathlib.Path,
           limit: int | None) -> None:
    """Render the manifold dump: per-latent feathers + index + vocab."""
    model_name, _ = MODELS[base]
    ae = Autoencoder.from_path(weights).cuda().float()
    ae.canonicalize()
    cache = Activations(path=ACTIVATIONS / f"{base}-l{ae.config.layer:02d}-{ae.config.hook}",
                        batch_size=BATCH_SEQS, seq_len=SEQ_LEN,
                        model_name=model_name, layer=ae.config.layer, hook=ae.config.hook)

    # Render every latent, including dead ones (support=0). The reservoir copes:
    # weight = ‖proj3‖² is zero for tokens that never fire, so they fall out naturally.
    n_latents = ae.down.weight.shape[0]
    latent_ids = (torch.randperm(n_latents, generator=torch.Generator().manual_seed(0))[:limit]
                  if limit and limit < n_latents else torch.arange(n_latents))
    logger.info(f"rendering {len(latent_ids)} of {n_latents}")

    samples, latents = manifold.sample(ae, cache, latent_ids.cuda(),
                                       steps=STEPS, n_samples=SAMPLES_PER_LATENT)
    similarity = self_similarity(ae)
    latents = manifold.describe(samples, latents, similarity)
    packed = manifold.pack(samples, cache.sequences)
    active_ids = manifold.write_dump(out, latents, packed)

    # Index assembly: per-latent scalars + support (AE) + 2D UMAP layout (same similarity
    # matrix as neighbours, so layout and picks agree).
    umap2 = umap_layout(similarity)
    support = encoder_support(ae, latent_ids).cpu()
    latents.select("latent_id", "density", "eff_rank", "importance").with_columns(
        pl.Series("support", support, dtype=pl.UInt16),
        pl.Series("umap_x", umap2[:, 0], dtype=pl.Float32),
        pl.Series("umap_y", umap2[:, 1], dtype=pl.Float32),
    ).write_ipc(out / "index.feather", compat_level=pl.CompatLevel.oldest())
    (out / "index.json").write_text(json.dumps(
        {"model_name": model_name, "autoencoder": name, "n_latents": len(latent_ids)}, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    vocab = {str(t): tokenizer.decode([int(t)]).replace("\n", " ⏎ ").replace("\t", " ⇥ ")
             for t in sorted(active_ids)}
    (out / "vocab.json").write_text(json.dumps(vocab))
    logger.info(f"sample done — m={len(latent_ids)}, |vocab|={len(vocab)}")


def describe(out: pathlib.Path) -> None:
    """Full Claude pass labelling every latent. Incremental: existing ``curated.json``
    labels are kept; only missing IDs go to Claude. Re-running after threshold/schema
    changes only pays for newcomers."""
    ids = pl.read_ipc(out / "index.feather")["latent_id"].to_list()
    vocab = json.loads((out / "vocab.json").read_text())
    existing = json.loads((out / "curated.json").read_text()) if (out / "curated.json").exists() else {}
    cached = {int(k): v for k, v in existing.get("labels", {}).items()}
    todo = [cid for cid in ids if cid not in cached]
    fresh = curate_describe(out, todo, vocab) if todo else {"labels": {}}
    labels = {**cached, **fresh["labels"]}
    (out / "curated.json").write_text(json.dumps({"labels": labels}, indent=2))
    logger.info(f"describe done — {len(labels)} labels, {len(todo)} freshly Claude-labeled")


def _model_facts(model_name: str) -> dict:
    """Small, navbar-renderable subset of the model's HF config. Multimodal Qwen3.5 nests
    text knobs under ``text_config``; flat models expose them at the top level."""
    cfg = AutoConfig.from_pretrained(model_name).to_dict()
    text = cfg.get("text_config", cfg)
    return {"d_model": text["hidden_size"], "layers": text["num_hidden_layers"],
            "vocab": text["vocab_size"], "ctx": text["max_position_embeddings"]}


def repoint(weights: pathlib.Path, base: str, name: str) -> None:
    """Write ``frontend/src/lib/manifest.json`` — single source of truth for which AE the
    frontend is pointed at. ``model`` is the HF model's own facts; ``config`` is a declared
    subset of the AE Config so a Config rename doesn't silently leak into the frontend."""
    cfg = json.loads((weights / "config.json").read_text())
    model_name, display = MODELS[base]
    manifest = {
        "base": base,
        "base_display": display,
        "name": name,
        "name_display": f"layer {cfg['layer']}",
        "model": _model_facts(model_name),
        "config": {k: cfg[k] for k in ("kind", "layer", "hook", "d_model", "d_latent", "hoyer")},
    }
    pathlib.Path("frontend/src/lib/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    logger.info(f"repointed → {base}/{name} (layer {cfg['layer']}, {cfg['kind']})")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("weights", type=pathlib.Path, help="path to the AE weights folder")
    ap.add_argument("--limit", type=int, default=None, help="subsample alive latents")
    ap.add_argument("--sample", action="store_true", help="render the manifold dump")
    ap.add_argument("--describe", action="store_true",
                    help="full Claude labels (~10 min, ~$5 at 8K latents)")
    ap.add_argument("--repoint", action="store_true", help="point frontend manifest at this AE")
    args = ap.parse_args()

    # Default (no phase flag) = sample + describe. ``--repoint`` is opt-in because it
    # touches the frontend manifest, which a reviewer may not want bumped.
    everything = not (args.sample or args.describe or args.repoint)
    weights = args.weights.resolve()
    base, *rest = weights.relative_to(WEIGHTS.resolve()).parts
    name = "/".join(rest)
    if base not in MODELS:
        raise SystemExit(f"unknown base {base!r} — add to MODELS")
    out = MANIFOLDS / base / name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if everything or args.sample:
        sample(weights, base, name, out, args.limit)
    if everything or args.describe:
        describe(out)
    if args.repoint:
        repoint(weights, base, name)
    logger.info(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
