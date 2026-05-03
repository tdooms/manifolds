"""Bake the dashboard data for one autoencoder. One command, one path.

    uv run dashboard _weights/qwen3.5-0.8b/production/sparse-l18-x16-b8-h3e-1
    uv run dashboard <weights> --sample                # dump only, no Claude
    uv run dashboard <weights> --describe              # full Claude labels (existing dump)
    uv run dashboard <weights> --curate                # quick Claude picks (existing dump)
    uv run dashboard <weights> --repoint               # bump frontend NAME

Reads ``<weights>/config.json``, streams the activation cache, writes
``artifacts/manifolds/<base>/<name>/`` (see ``autoencoders/paths.py`` for the schema).
"""
import argparse
import json
import pathlib
import re
import time

import polars as pl
import torch
from einops import einsum
from loguru import logger
from transformers import AutoTokenizer
from umap import UMAP

from analysis.curation import curate_describe, curate_picks
from analysis.manifold import Manifold, topk_eigh_chunked
from autoencoders import MANIFOLDS, WEIGHTS, Autoencoder, cache_path
from autoencoders.utils import Cache

BATCH_SEQS = 32
SEQ_LEN = 256
STEPS = 1024                                                                # ~8M tokens streamed
TOPK = 64                                                                   # exact at our sparsity (rank ≤ 2·support)
N_PICKS = 20                                                                # sidebar picks for --curate / --describe
MANIFOLD_K = 1 << 13                                                        # token-rows kept per composite

# Map base dir → HF model id. Add models here as needed.
MODEL_NAMES = {"qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B"}


def sample(weights: pathlib.Path, base: str, name: str, out: pathlib.Path,
           limit: int | None) -> None:
    """Render the manifold dump: per-composite feathers + index + vocab."""
    model_name = MODEL_NAMES[base]
    ae = Autoencoder.from_path(weights).cuda().float()
    ae.canonicalize()
    down, left, right = ae.down.weight, ae.left.weight, ae.right.weight
    cache = Cache(cache_path(base, ae.config.layer, ae.config.hook),
                  batch_size=BATCH_SEQS * SEQ_LEN,
                  model_name=model_name, layer=ae.config.layer, hook=ae.config.hook)

    # Render every composite, including dead ones (support=0, never fires). Downstream:
    # `chunked_forms` returns a zero matrix for support=0 (einsum over empty 'n');
    # `density` / `eff_rank` are clamp_min'd; per-composite feathers may be empty.
    support = (down.abs() > 1e-10).sum(-1)
    n_composites = down.shape[0]
    alive = (torch.randperm(n_composites, generator=torch.Generator().manual_seed(0))[:limit]
             if limit and limit < n_composites else torch.arange(n_composites))
    composite_ids = alive.tolist()
    m = len(composite_ids)
    logger.info(f"rendering {m} of {n_composites}")

    def chunked_forms(s, e):
        forms = torch.empty(e - s, left.shape[1], left.shape[1], device=down.device)
        for j, k in enumerate(composite_ids[s:e]):
            inds = down[k].abs().argsort(descending=True)[:support[k].item()]
            sym = einsum(down[k, inds], left[inds], right[inds], "n, n a, n b -> a b")
            forms[j] = 0.5 * (sym + sym.T)
        return forms

    eigvals, u_top, l_top = topk_eigh_chunked(chunked_forms, m, TOPK, chunk=128, device=down.device)
    m_obj = Manifold(ae, cache, u_top, l_top, eigvals, steps=STEPS, k=MANIFOLD_K)
    active_ids = m_obj.dump(out, cache.sequences, composite_ids)

    # Per-composite scalars: density (Hoyer of streamed h-moments, 0 = sparse, 1 = dense),
    # eff_rank ((Σ|λ|)²/Σλ²), Wick-corrected importance (E[(xᵀBx)²] for x~N(0,I)),
    # 2D UMAP of the top-20 |λ| fingerprint.
    n = m_obj.n_tokens
    abs_eig = m_obj.eigvals.abs()
    sq_eig = abs_eig.square().sum(-1)
    density = ((m_obj.h_abs_sum / m_obj.h_sq_sum.sqrt().clamp_min(1e-10) - 1)
               / (n**0.5 - 1)).clamp(0, 1)
    eff_rank = abs_eig.sum(-1).square() / sq_eig.clamp_min(1e-12)
    wick = m_obj.eigvals.sum(-1).square() + 2 * sq_eig
    umap2 = UMAP(n_components=2, random_state=0, spread=10.0,
                 n_neighbors=min(15, m - 1)).fit_transform(abs_eig.topk(20, -1).values.tolist())

    # Explicit dtypes — Arrow JS surfaces Polars Int64 as BigInt and breaks frontend Math.min().
    pl.DataFrame({
        "id":         composite_ids,
        "density":    density.float().tolist(),
        "eff_rank":   eff_rank.float().tolist(),
        "importance": (wick / wick.sum()).float().tolist(),
        "support":    support[alive.to(support.device)].cpu().tolist(),
        "umap_x":     umap2[:, 0].tolist(),
        "umap_y":     umap2[:, 1].tolist(),
    }, schema={"id": pl.UInt32, "density": pl.Float32, "eff_rank": pl.Float32,
               "importance": pl.Float32, "support": pl.UInt16,
               "umap_x": pl.Float32, "umap_y": pl.Float32},
    ).write_ipc(out / "index.feather", compat_level=pl.CompatLevel.oldest())
    (out / "index.json").write_text(json.dumps(
        {"model_name": model_name, "autoencoder": name, "n_composites": m}, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    vocab = {str(t): tokenizer.decode([int(t)]).replace("\n", " ⏎ ").replace("\t", " ⇥ ")
             for t in sorted(active_ids)}
    (out / "vocab.json").write_text(json.dumps(vocab))
    logger.info(f"sample done — m={m}, |vocab|={len(vocab)}")


def _curation_inputs(out: pathlib.Path) -> tuple[list, dict, dict]:
    """``(composite_ids, vocab, importance)`` recovered from an existing dump."""
    idx = pl.read_ipc(out / "index.feather")
    composite_ids = idx["id"].to_list()
    vocab = json.loads((out / "vocab.json").read_text())
    importance = dict(zip(composite_ids, idx["importance"].to_list(), strict=True))
    return composite_ids, vocab, importance


def curate(out: pathlib.Path) -> None:
    """Cheap Claude pass for the top-N sidebar picks."""
    _, vocab, importance = _curation_inputs(out)
    curated = curate_picks(out, importance, vocab, n_picks=N_PICKS)
    curated.setdefault("labels", {})
    (out / "curated.json").write_text(json.dumps(curated, indent=2))
    logger.info(f"curate done — {len(curated['picks'])} picks")


def describe(out: pathlib.Path) -> None:
    """Full Claude pass labelling every alive composite."""
    composite_ids, vocab, importance = _curation_inputs(out)
    curated = curate_describe(out, composite_ids, vocab, importance, n_picks=N_PICKS)
    curated.setdefault("labels", {})
    (out / "curated.json").write_text(json.dumps(curated, indent=2))
    logger.info(f"describe done — {len(curated['labels'])} labels, {len(curated['picks'])} picks")


def repoint(name: str) -> None:
    """Bump frontend/src/lib/data.js NAME to the AE just baked. Surgical; no parsing."""
    p = pathlib.Path("frontend/src/lib/data.js")
    p.write_text(re.sub(r'^export const NAME = ".*";', f'export const NAME = "{name}";',
                        p.read_text(), count=1, flags=re.MULTILINE))
    logger.info(f"repointed → {name}")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("weights", type=pathlib.Path, help="path to the AE weights folder")
    ap.add_argument("--limit", type=int, default=None, help="subsample alive composites")
    ap.add_argument("--all", action="store_true", help="run every phase (default if no phase flag)")
    ap.add_argument("--sample", action="store_true", help="render the manifold dump")
    ap.add_argument("--curate", action="store_true", help="cheap Claude picks (~5 min, $0.05)")
    ap.add_argument("--describe", action="store_true",
                    help="full Claude labels (~10 min, ~$5 at 8K composites)")
    ap.add_argument("--repoint", action="store_true", help="bump frontend/src/lib/data.js NAME")
    args = ap.parse_args()

    # No flag at all → flip --all so the dispatch below stays uniform.
    if not (args.sample or args.curate or args.describe or args.repoint):
        args.all = True
    weights = args.weights.resolve()
    rel = weights.relative_to(WEIGHTS.resolve())
    base, name = rel.parts[0], "/".join(rel.parts[1:])
    if base not in MODEL_NAMES:
        raise SystemExit(f"unknown base {base!r} — add to MODEL_NAMES")
    out = MANIFOLDS / base / name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if args.all or args.sample:
        sample(weights, base, name, out, args.limit)
    if args.all or args.curate:
        curate(out)
    if args.all or args.describe:
        describe(out)
    if args.repoint:
        repoint(name)
    logger.info(f"done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
