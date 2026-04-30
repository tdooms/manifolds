"""Bake the dashboard data for one autoencoder. One command, one path.

    uv run dashboard _weights/qwen3.5-0.8b/production/mixed-v2-l18-x16-b8-h3e-1
    uv run dashboard <weights> --limit 2048           # smoke run
    uv run dashboard <weights> --picks-only           # also curate top-20
    uv run dashboard <weights> --describe             # also label every alive composite (parallel)
    uv run dashboard <weights> --repoint              # also bump frontend/src/lib/data.js NAME

Reads `<weights>/config.json`, streams the activation cache, writes:

    artifacts/manifolds/<base>/<name>/
        index.feather               columnar (id, density, eff_rank, importance, nnz, umap_x/y)
        index.json                  tiny meta (model_name, autoencoder, n_composites)
        vocab.json                  token strings indexed by id
        composite_NNNNN.feather     point cloud
        composite_NNNNN.json        eigvals, histogram, neighbours, origin, intensity range
        curated.json (--picks-only or --describe)   {labels?: {id: label}, picks: [{id, label}]}

`<base>` = first segment under `_weights/` (e.g. `qwen3.5-0.8b`).
`<name>` = remainder (e.g. `production/mixed-v2-l18-x16-b8-h3e-1`).
"""
import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import re
import subprocess
import time

import polars as pl
import torch
from einops import einsum
from loguru import logger
from safetensors.torch import load_model
from tqdm import tqdm
from transformers import AutoTokenizer
from umap import UMAP

from analysis.manifold import Manifold, topk_eigh
from autoencoders import ACTIVATIONS, MANIFOLDS, WEIGHTS, Autoencoder
from autoencoders.base import Config
from autoencoders.utils import Cache

# Hardcoded so this CLI works without Hydra. Match cli/conf/train.yaml defaults.
BATCH_SIZE_SEQS = 32
SEQUENCE_LENGTH = 256
STEPS = 256                       # cache batches streamed (~2M tokens at our defaults)
TOPK = 64                         # rank ≤ 2·nnz_per ≪ TOPK at our sparsity → exact
TOP_PER_COMPOSITE = 5             # contexts shown to Claude per composite
N_PICKS = 20                      # sidebar picks in --picks-only
BATCH_OF_COMPOSITES = 80          # composites per Claude call in --describe
DESCRIBE_PARALLEL = 8             # concurrent Claude calls

# Map base dir → HF model id. Add models here as needed.
MODEL_NAMES = {
    "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B",
}


def load_ae_from_path(path: pathlib.Path) -> Autoencoder:
    """Build the right `Autoencoder` subclass from a weights folder. Bypasses
    the base/name path convention so nested folders (e.g. `production/...`)
    work."""
    config = Config(**json.loads((path / "config.json").read_text()))
    ae = Autoencoder._subclasses[(config.kind, config.version)](config)
    missing, unexpected = load_model(ae, str(path / "model.safetensors"), strict=False)
    if missing or unexpected:
        logger.warning(f"load: missing={missing} unexpected={unexpected}")
    return ae


def split_weights_path(weights: pathlib.Path) -> tuple[str, str]:
    """`_weights/qwen3.5-0.8b/production/mixed-v2-...` → (`qwen3.5-0.8b`, `production/mixed-v2-...`).

    First segment under WEIGHTS is the base; everything after is the AE name.
    """
    rel = weights.resolve().relative_to(WEIGHTS.resolve())
    return rel.parts[0], "/".join(rel.parts[1:])


SIGN_BLURB = """\
Each line is prefixed `+` or `−` indicating the sign of the firing. For
composites whose positive and negative tails describe distinct categories,
the label may capture the contrast (e.g. `code vs prose`, `past vs present`).
For one-sided composites all rows carry the same sign — equally informative;
ignore the prefix in that case."""


PROMPT_PICKS = """\
You are looking at top-activating token contexts from {n} candidate composites
of a sparse bilinear autoencoder trained on a language model. Each composite
fires when its bilinear form is large on the residual stream; the lines below
are the 5 highest-intensity sampled contexts (±4 tokens around the firing site).

{sign_blurb}

Pick the **{picked}** composites with the clearest, most nameable pattern.

Be **literal and conservative**. The label must reflect what is *actually
visible* in the contexts, not what they could plausibly relate to:

  - If the contexts share only a single literal token, the label IS that
    token — don't promote a recurring word to a broader topic.
  - If 4/5 share a feature but the 5th is unrelated, that's acceptable —
    note the dominant pattern.
  - If you can't summarise the shared feature without inventing a category,
    skip the composite. Don't pad to {picked}; return fewer.

**Labels must be 2–4 words.** Trim filler.

Output STRICT JSON, no fences, no commentary:
{{"picks": [{{"id": <int>, "label": "<2-4 word description>"}}, ...]}}

Composites:
{rows}
"""

PROMPT_LABEL = """\
You are looking at top-activating token contexts from {n} composites of a
sparse bilinear autoencoder. Each composite fires when its bilinear form is
large on the residual stream; the 5 lines per composite are the highest-
magnitude sampled contexts (±4 tokens around the firing site).

{sign_blurb}

Label every composite below with a short 2–4 word description of its pattern.

Be **literal and conservative**. The label must reflect what is actually
visible across the contexts, not what it could plausibly relate to. If the
contexts share only a single literal token, the label IS that token. If you
genuinely can't summarise (contexts look noisy / unrelated), use null.

Output STRICT JSON, no fences, no commentary:
{{"labels": {{"<id>": "<2-4 word description or null>", ...}}}}

Composites:
{rows}
"""


def context_rows(out: pathlib.Path, vocab: dict, composite_ids: list[int],
                 top: int = TOP_PER_COMPOSITE) -> dict[int, str]:
    """For each composite, top-N contexts by |h|, each prefixed with the sign
    of h (+ / −). Mixed-sign composites surface both directions naturally; for
    one-sided composites all rows carry the same sign — equally informative."""
    rows = {}
    for cid in tqdm(composite_ids, desc="contexts"):
        df = pl.read_ipc(out / f"composite_{cid:05d}.feather")
        order = (df["h"].abs() * -1).arg_sort()[:top].to_list()
        h = df["h"].to_list()
        context = df["context"].to_list()
        lines = [
            f"{'+' if h[i] >= 0 else '−'} {json.dumps(''.join(vocab[str(c)] for c in context[i]))}"
            for i in order
        ]
        rows[cid] = f"[id {cid}]\n  " + "\n  ".join(lines)
    return rows


def claude_call(prompt: str, timeout: int = 1800) -> str:
    """Block on a single `claude -p` call. Returns the raw text payload."""
    claude_bin = os.environ.get("CLAUDE_CODE_EXECPATH") or "claude"
    res = subprocess.run(
        [claude_bin, "-p", prompt, "--model", "sonnet", "--output-format", "json"],
        capture_output=True, text=True, check=True, timeout=timeout,
    )
    return json.loads(res.stdout)["result"]


def parse_json_blob(text: str) -> dict:
    return json.loads(re.search(r"\{[\s\S]*\}", text).group(0))


def curate_picks(out: pathlib.Path, importance: dict[int, float], vocab: dict) -> dict:
    """Top-300 by importance → 20 picks via one Claude call. Cheap path."""
    candidates = sorted(importance, key=importance.get, reverse=True)[:300]
    rows = context_rows(out, vocab, candidates)
    prompt = PROMPT_PICKS.format(n=len(candidates), picked=N_PICKS, sign_blurb=SIGN_BLURB,
                                 rows="\n\n".join(rows[c] for c in candidates))
    logger.info(f"prompt {len(prompt)//1024} KB · {len(candidates)} candidates → claude sonnet")
    text = claude_call(prompt)
    return parse_json_blob(text)


def curate_describe(out: pathlib.Path, alive: list[int], vocab: dict, importance: dict[int, float]) -> dict:
    """Label every alive composite. Batched + parallel via threads.

    Each batch is one Claude call. Threads are I/O-bound on the API; max 8
    in flight. Wall time at 8K composites ≈ 10 minutes, ~$5.
    """
    rows = context_rows(out, vocab, alive)
    batches = [alive[i:i + BATCH_OF_COMPOSITES] for i in range(0, len(alive), BATCH_OF_COMPOSITES)]
    logger.info(f"describing {len(alive)} composites in {len(batches)} batches × {DESCRIBE_PARALLEL} parallel")

    def label_batch(batch: list[int]) -> dict[int, str]:
        prompt = PROMPT_LABEL.format(n=len(batch), sign_blurb=SIGN_BLURB,
                                     rows="\n\n".join(rows[c] for c in batch))
        text = claude_call(prompt)
        labels = parse_json_blob(text)["labels"]
        return {int(k): v for k, v in labels.items() if v}

    with cf.ThreadPoolExecutor(max_workers=DESCRIBE_PARALLEL) as ex:
        all_labels: dict[int, str] = {}
        for d in tqdm(ex.map(label_batch, batches), total=len(batches), desc="describe"):
            all_labels.update(d)
    picks = sorted(all_labels.items(), key=lambda kv: -importance[kv[0]])[:N_PICKS]
    return {"labels": all_labels, "picks": [{"id": cid, "label": lbl} for cid, lbl in picks]}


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
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--describe", action="store_true",
                     help="label every alive composite (~10 min, ~$5 at 8K)")
    grp.add_argument("--picks-only", action="store_true",
                     help="just the top-20 sidebar picks (~5 min, $0.05)")
    ap.add_argument("--repoint", action="store_true",
                    help="bump frontend/src/lib/data.js NAME to this AE")
    args = ap.parse_args()

    t0 = time.time()
    weights = args.weights.resolve()
    base, name = split_weights_path(weights)
    model_name = MODEL_NAMES.get(base) or sys_exit(f"unknown base {base!r} — add it to MODEL_NAMES")

    ae = load_ae_from_path(weights).cuda().float()
    ae.canonicalize()
    down, left, right = ae.down.weight, ae.left.weight, ae.right.weight
    device = down.device

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    cache = Cache(
        ACTIVATIONS / f"{base}-l{ae.config.layer:02d}-{ae.config.hook}",
        batch_size=BATCH_SIZE_SEQS * SEQUENCE_LENGTH,
        model_name=model_name, layer=ae.config.layer, hook=ae.config.hook,
    )

    nnz_per = (down.abs() > 1e-10).sum(-1)
    alive = ((down.norm(dim=-1) > 1e-8) & (nnz_per >= 3)).cpu().nonzero().flatten()
    n_alive = len(alive)
    if args.limit and args.limit < n_alive:
        rng = torch.Generator().manual_seed(0)
        alive = alive[torch.randperm(n_alive, generator=rng)[:args.limit]]
    composite_ids = alive.tolist()
    m = len(composite_ids)
    logger.info(f"alive {n_alive} (rendering {m})   cum {time.time()-t0:.1f}s")

    # Build forms in chunks; never all on GPU at once. Top-K reduction is
    # exact since rank(B) ≤ 2·nnz_per ≤ TOPK at our sparsity.
    d_model = left.shape[1]
    class ChunkedForms:
        def __init__(self): self.m = m
        def __call__(self, s, e):
            forms = torch.empty(e - s, d_model, d_model, device=device)
            for j, k in enumerate(composite_ids[s:e]):
                inds = down[k].abs().argsort(descending=True)[:nnz_per[k].item()]
                sym = einsum(down[k, inds], left[inds], right[inds], "n, n a, n b -> a b")
                forms[j] = 0.5 * (sym + sym.T)
            return forms

    eigvals, u_top, l_top = topk_eigh(ChunkedForms(), TOPK, chunk=128)
    logger.info(f"eigh + top-{TOPK} done   cum {time.time()-t0:.1f}s")

    m_obj = Manifold(ae, cache, u_top, l_top, eigvals, steps=STEPS, k=2**13)
    logger.info(f"streamed cache, k={m_obj.feats.shape[1]} × {m}   cum {time.time()-t0:.1f}s")

    out = MANIFOLDS / base / name
    active_ids = m_obj.dump(out, cache.sequences, composite_ids)
    logger.info(f"dump done   cum {time.time()-t0:.1f}s")

    n = m_obj.n_tokens
    density = ((m_obj.h_abs_sum / m_obj.h_sq_sum.sqrt().clamp_min(1e-10) - 1.0)
               / (n**0.5 - 1.0)).clamp(min=0, max=1)
    abs_eig = m_obj.eigvals.abs()
    sq_eig_sum = abs_eig.square().sum(dim=-1)                                   # ‖B_k‖²_F
    eff_ranks = (abs_eig.sum(dim=-1).square() / sq_eig_sum.clamp_min(1e-12))
    # Wick-corrected self-Gram for x ~ N(0, I): E[(xᵀBx)²] = tr(B)² + 2‖B‖²_F.
    wick = m_obj.eigvals.sum(-1).square() + 2 * sq_eig_sum
    importance = (wick / wick.sum())

    fp = abs_eig.topk(20, dim=-1).values.tolist()
    umap2 = UMAP(n_components=2, random_state=0, spread=10.0,
                 n_neighbors=min(15, m - 1)).fit_transform(fp)
    logger.info(f"UMAP done   cum {time.time()-t0:.1f}s")

    # Columnar index.feather: 75% smaller on the wire than the old dict-of-dicts.
    # Explicit dtypes — polars defaults `int` to Int64, which Arrow JS surfaces
    # as BigInt and crashes the frontend's `Math.min(...)` on number columns.
    pl.DataFrame(
        {
            "id": composite_ids,
            "density": density.float().tolist(),
            "eff_rank": eff_ranks.float().tolist(),
            "importance": importance.float().tolist(),
            "nnz": [int(nnz_per[c].item()) for c in composite_ids],
            "umap_x": umap2[:, 0].tolist(),
            "umap_y": umap2[:, 1].tolist(),
        },
        schema={"id": pl.UInt32, "density": pl.Float32, "eff_rank": pl.Float32,
                "importance": pl.Float32, "nnz": pl.UInt16,
                "umap_x": pl.Float32, "umap_y": pl.Float32},
    ).write_ipc(out / "index.feather", compat_level=pl.CompatLevel.oldest())
    (out / "index.json").write_text(json.dumps(
        {"model_name": model_name, "autoencoder": name, "n_composites": m}, indent=2))

    vocab = {int(t): tokenizer.decode([int(t)]).replace("\n", " ⏎ ").replace("\t", " ⇥ ")
             for t in sorted(active_ids)}
    (out / "vocab.json").write_text(json.dumps(vocab))
    logger.info(f"render done   m={m}, |vocab|={len(vocab)}   cum {time.time()-t0:.1f}s")

    importance_dict = {cid: float(importance[i]) for i, cid in enumerate(composite_ids)}
    vocab_str = {str(k): v for k, v in vocab.items()}
    if args.describe:
        curated = curate_describe(out, composite_ids, vocab_str, importance_dict)
    elif args.picks_only:
        curated = curate_picks(out, importance_dict, vocab_str)
    else:
        # No-Claude default: random picks from the top-100 by importance, so the
        # frontend always has a populated `curated.json` and never branches on
        # absence. Labels are null → frontend renders [placeholder].
        import random
        rng = random.Random(0)
        top = sorted(importance_dict, key=importance_dict.get, reverse=True)[:100]
        rng.shuffle(top)
        curated = {"picks": [{"id": cid, "label": None} for cid in top[:N_PICKS]]}
    (out / "curated.json").write_text(json.dumps(curated, indent=2))
    n_labels = len(curated.get("labels", {})) or sum(1 for p in curated["picks"] if p.get("label"))
    logger.info(f"curated → {n_labels} labels, {len(curated['picks'])} picks   cum {time.time()-t0:.1f}s")

    if args.repoint:
        repoint_data_js(name)
    else:
        logger.info(f"to activate: edit frontend/src/lib/data.js → NAME = \"{name}\"")
    logger.info(f"done   total {time.time()-t0:.1f}s")


def sys_exit(msg: str):
    import sys
    sys.exit(msg)


if __name__ == "__main__":
    main()
