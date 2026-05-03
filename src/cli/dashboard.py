"""Bake the dashboard data for one autoencoder. One command, one path.

    uv run dashboard _weights/qwen3.5-0.8b/production/mixed-l18-x16-b8-h3e-1
    uv run dashboard <weights> --limit 2048           # smoke run
    uv run dashboard <weights> --picks-only           # also curate top-20
    uv run dashboard <weights> --describe             # also label every alive composite (parallel)
    uv run dashboard <weights> --repoint              # also bump frontend/src/lib/data.js NAME

Reads `<weights>/config.json`, streams the activation cache, writes:

    artifacts/manifolds/<base>/<name>/   (see autoencoders/paths.py for the full schema)

`<base>` = first segment under `_weights/` (e.g. `qwen3.5-0.8b`).
`<name>` = remainder (e.g. `production/mixed-l18-x16-b8-h3e-1`).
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
from safetensors.torch import load_file
from transformers import AutoTokenizer
from umap import UMAP

from analysis.curation import curate_describe, curate_picks
from analysis.manifold import Manifold, topk_eigh_chunked
from autoencoders import (
    MANIFOLDS,
    WEIGHTS,
    Autoencoder,
    Config,
    cache_path,
)
from autoencoders.utils import Cache

# Hardcoded so this CLI works without Hydra. Match cli/conf/train.yaml defaults.
BATCH_SIZE_SEQS = 32
SEQUENCE_LENGTH = 256
STEPS = 1024                      # cache batches streamed (~8M tokens at our defaults)
TOPK = 64                         # rank ≤ 2·support ≪ TOPK at our sparsity → exact
N_PICKS = 20                      # sidebar picks in --picks-only / --describe

# Map base dir → HF model id. Add models here as needed.
MODEL_NAMES = {
    "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B",
}


def load_ae_from_path(path: pathlib.Path) -> Autoencoder:
    """Build the right `Autoencoder` subclass from a weights folder. Bypasses
    the base/name path convention so nested folders (e.g. `production/...`)
    work."""
    config = Config(**json.loads((path / "config.json").read_text()))
    ae = Autoencoder._subclasses[config.kind](config)
    ae.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    return ae


def split_weights_path(weights: pathlib.Path) -> tuple[str, str]:
    """`_weights/qwen3.5-0.8b/production/mixed-l18-x16-b8-h3e-1` → (`qwen3.5-0.8b`, `production/mixed-l18-x16-b8-h3e-1`).

    First segment under WEIGHTS is the base; everything after is the AE name.
    """
    rel = weights.resolve().relative_to(WEIGHTS.resolve())
    return rel.parts[0], "/".join(rel.parts[1:])


def _run_curation(out: pathlib.Path, composite_ids, vocab, importance_dict, *,
                  do_curate: bool, do_describe: bool) -> None:
    """Run the requested curation phases against an existing dump. ``--describe``
    supersedes ``--curate`` (full labels also produce picks); both no-ops skip
    writing curated.json so the frontend's ``?? []`` fallback applies."""
    if do_describe:
        curated = curate_describe(out, composite_ids, vocab, importance_dict, n_picks=N_PICKS)
    elif do_curate:
        curated = curate_picks(out, importance_dict, vocab, n_picks=N_PICKS)
    else:
        return
    curated.setdefault("labels", {})
    (out / "curated.json").write_text(json.dumps(curated, indent=2))
    logger.info(f"curated → {len(curated['labels'])} labels, {len(curated['picks'])} picks")


def repoint_data_js(name: str) -> None:
    """Set frontend/src/lib/data.js NAME to the AE just baked. Surgical, no parsing."""
    p = pathlib.Path("frontend/src/lib/data.js")
    new = re.sub(r'^export const NAME = ".*";', f'export const NAME = "{name}";',
                 p.read_text(), count=1, flags=re.MULTILINE)
    p.write_text(new)
    logger.info(f"repointed → {name}")


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("weights", type=pathlib.Path, help="path to the AE weights folder")
    ap.add_argument("--limit", type=int, default=None,
                    help="subsample alive composites (default: all)")
    ap.add_argument("--all", action="store_true",
                    help="run every phase: sample + curate + describe (default if no phase flag)")
    ap.add_argument("--sample", action="store_true",
                    help="render the manifold dump (composite feathers, index, vocab)")
    ap.add_argument("--curate", action="store_true",
                    help="cheap Claude pass for top-20 sidebar picks (~5 min, $0.05)")
    ap.add_argument("--describe", action="store_true",
                    help="full Claude pass labelling every alive composite (~10 min, ~$5 at 8K)")
    ap.add_argument("--repoint", action="store_true",
                    help="bump frontend/src/lib/data.js NAME to this AE")
    args = ap.parse_args()

    # No phase flag → run every phase. Otherwise honour the positive selection.
    do_all = args.all or not (args.sample or args.curate or args.describe)
    do_sample = do_all or args.sample
    do_curate = do_all or args.curate
    do_describe = do_all or args.describe

    t0 = time.time()
    weights = args.weights.resolve()
    base, name = split_weights_path(weights)
    if base not in MODEL_NAMES:
        raise SystemExit(f"unknown base {base!r} — add it to MODEL_NAMES")
    model_name = MODEL_NAMES[base]
    out = MANIFOLDS / base / name

    if not do_sample:
        # Curate / describe only: recover inputs from the existing dump.
        idx = pl.read_ipc(out / "index.feather")
        composite_ids = idx["id"].to_list()
        vocab = json.loads((out / "vocab.json").read_text())
        importance_dict = dict(zip(composite_ids, idx["importance"].to_list(), strict=True))
        _run_curation(out, composite_ids, vocab, importance_dict,
                      do_curate=do_curate, do_describe=do_describe)
        if args.repoint:
            repoint_data_js(name)
        logger.info(f"done   total {time.time()-t0:.1f}s")
        return

    ae = load_ae_from_path(weights).cuda().float()
    ae.canonicalize()
    down, left, right = ae.down.weight, ae.left.weight, ae.right.weight
    device = down.device

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    cache = Cache(
        cache_path(base, ae.config.layer, ae.config.hook),
        batch_size=BATCH_SIZE_SEQS * SEQUENCE_LENGTH,
        model_name=model_name, layer=ae.config.layer, hook=ae.config.hook,
    )

    support = (down.abs() > 1e-10).sum(-1)
    assert support.max() < 2**16, f"support overflows UInt16 schema: max={support.max().item()}"
    alive = ((down.norm(dim=-1) > 1e-8) & (support >= 3)).cpu().nonzero().flatten()
    n_alive = len(alive)
    if args.limit and args.limit < n_alive:
        rng = torch.Generator().manual_seed(0)
        alive = alive[torch.randperm(n_alive, generator=rng)[:args.limit]]
    composite_ids = alive.tolist()
    m = len(composite_ids)
    logger.info(f"alive {n_alive} (rendering {m})   cum {time.time()-t0:.1f}s")

    # Build forms in chunks; never all on GPU at once. Top-K reduction is
    # exact since rank(B) ≤ 2·support ≤ TOPK at our sparsity.
    d_model = left.shape[1]

    def chunked_forms(s, e):
        forms = torch.empty(e - s, d_model, d_model, device=device)
        for j, k in enumerate(composite_ids[s:e]):
            inds = down[k].abs().argsort(descending=True)[:support[k].item()]
            sym = einsum(down[k, inds], left[inds], right[inds], "n, n a, n b -> a b")
            forms[j] = 0.5 * (sym + sym.T)
        return forms

    eigvals, u_top, l_top = topk_eigh_chunked(chunked_forms, m, TOPK, chunk=128, device=device)
    logger.info(f"eigh + top-{TOPK} done   cum {time.time()-t0:.1f}s")

    m_obj = Manifold(ae, cache, u_top, l_top, eigvals, steps=STEPS, k=2**13)
    logger.info(f"streamed cache, k={m_obj.feats.shape[1]} × {m}   cum {time.time()-t0:.1f}s")

    active_ids = m_obj.dump(out, cache.sequences, composite_ids)
    logger.info(f"dump done   cum {time.time()-t0:.1f}s")

    n = m_obj.n_tokens
    # Per-composite Hoyer density of the firing values h: 0 = sparse (one-hot),
    # 1 = dense (uniform). Same formula as autoencoders.utils.density(), applied to
    # the streamed h moments (h_abs_sum / h_sq_sum) so we don't store every token.
    density = ((m_obj.h_abs_sum / m_obj.h_sq_sum.sqrt().clamp_min(1e-10) - 1.0)
             / (n**0.5 - 1.0)).clamp(min=0, max=1)
    abs_eig = m_obj.eigvals.abs()
    sq_eig_sum = abs_eig.square().sum(dim=-1)                                   # ‖B_k‖²_F
    eff_rank = abs_eig.sum(dim=-1).square() / sq_eig_sum.clamp_min(1e-12)
    # Wick-corrected self-Gram for x ~ N(0, I): E[(xᵀBx)²] = tr(B)² + 2‖B‖²_F.
    wick = m_obj.eigvals.sum(-1).square() + 2 * sq_eig_sum
    importance = wick / wick.sum()

    fp = abs_eig.topk(20, dim=-1).values.tolist()
    umap2 = UMAP(n_components=2, random_state=0, spread=10.0,
                 n_neighbors=min(15, m - 1)).fit_transform(fp)
    logger.info(f"UMAP done   cum {time.time()-t0:.1f}s")

    # Columnar index.feather: 75% smaller on the wire than the old dict-of-dicts.
    # Explicit dtypes — polars defaults `int` to Int64, which Arrow JS surfaces
    # as BigInt and crashes the frontend's `Math.min(...)` on number columns.
    # `index.feather` schema — one row per composite, in dump order. Field names match the
    # frontend reader and the figure modules; rename here = update three places. Explicit
    # dtypes because Arrow JS surfaces Polars' Int64 default as BigInt and crashes
    # `Math.min(...)` on number columns.
    pl.DataFrame(
        {
            "id":         composite_ids,
            "density":    density.float().tolist(),
            "eff_rank":   eff_rank.float().tolist(),
            "importance": importance.float().tolist(),
            "support":    support[alive.to(support.device)].cpu().tolist(),
            "umap_x":     umap2[:, 0].tolist(),
            "umap_y":     umap2[:, 1].tolist(),
        },
        schema={"id": pl.UInt32, "density": pl.Float32, "eff_rank": pl.Float32,
                "importance": pl.Float32, "support": pl.UInt16,
                "umap_x": pl.Float32, "umap_y": pl.Float32},
    ).write_ipc(out / "index.feather", compat_level=pl.CompatLevel.oldest())
    (out / "index.json").write_text(json.dumps(
        {"model_name": model_name, "autoencoder": name, "n_composites": m}, indent=2))

    # JSON keys are strings; tokenizer ids are ints. Use str keys throughout downstream.
    vocab = {str(t): tokenizer.decode([int(t)]).replace("\n", " ⏎ ").replace("\t", " ⇥ ")
             for t in sorted(active_ids)}
    (out / "vocab.json").write_text(json.dumps(vocab))
    logger.info(f"render done   m={m}, |vocab|={len(vocab)}   cum {time.time()-t0:.1f}s")

    importance_dict = {cid: float(importance[i]) for i, cid in enumerate(composite_ids)}
    _run_curation(out, composite_ids, vocab, importance_dict,
                  do_curate=do_curate, do_describe=do_describe)

    if args.repoint:
        repoint_data_js(name)
    else:
        logger.info(f"to activate: edit frontend/src/lib/data.js → NAME = \"{name}\"")
    logger.info(f"done   total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
