"""Latent labelling via Claude. One batched Claude call per ``BATCH_SIZE`` latents in
parallel, labelling every alive latent.

Inputs are the dashboard-dump artifacts (``latent_NNNNN.feather``, ``vocab.json``).
Output is a ``curated.json``-shaped dict: ``{labels: {id: label}}``.
"""
import concurrent.futures as cf
import json
import os
import pathlib
import re
import subprocess
from typing import TypedDict, TypeVar

import polars as pl
from loguru import logger
from tqdm import tqdm

T = TypeVar("T")


class LabelsResponse(TypedDict):
    """Shape of the JSON Claude returns from PROMPT_LABEL — keyed by str id."""
    labels: dict[str, str]


class ClustersResponse(TypedDict):
    """Shape of the JSON Claude returns from cluster.py's PROMPT — list of `{id, label}`."""
    clusters: list[dict[str, str | int]]

CONTEXTS_PER_LATENT = 5                     # top-|h| context windows shown per latent
DESCRIBE_BATCH_SIZE = 80                    # latents per Claude call in describe-mode
DESCRIBE_PARALLEL = 8                       # concurrent Claude calls
CLAUDE_TIMEOUT_S = 1800

SIGN_BLURB = """\
Each line is prefixed `+` or `−` indicating the sign of the firing. For latents whose
positive and negative tails describe distinct categories, the label may capture the
contrast (e.g. `code vs prose`, `past vs present`). For one-sided latents all rows carry
the same sign — equally informative; ignore the prefix in that case."""

PROMPT_LABEL = """\
You are looking at top-activating token contexts from {n} latents of a sparse bilinear
autoencoder. Each latent fires when its bilinear form is large on the residual stream;
the 5 lines per latent are the highest-magnitude sampled contexts (±4 tokens around the
firing site).

{sign_blurb}

Label **every** latent below with a short 2–4 word description of its pattern. You must
return a label for all {n} ids — no nulls, no skips.

Be **literal and conservative**. The label must reflect what is actually visible across
the contexts, not what it could plausibly relate to. If the contexts share only a single
literal token, the label IS that token. If the contexts look genuinely noisy, describe the
most frequent surface feature (e.g. `mostly numbers`, `mixed punctuation`) — never bail.

Output STRICT JSON, no fences, no commentary:
{{"labels": {{"<id>": "<2-4 word description>", ...}}}}

Latents:
{rows}
"""


def claude_json(prompt: str, _schema: type, *, timeout: int = CLAUDE_TIMEOUT_S):
    """Block on one ``claude -p`` call and return its JSON payload, asserted to match
    the ``TypedDict`` passed positionally. The second argument is documentation +
    a type-checker hint — at runtime we just parse and trust the LLM held its end up.
    A malformed response raises loudly: ``ValueError`` for no-JSON-found, ``KeyError`` /
    ``TypeError`` for shape mismatch when the caller indexes the result."""
    claude_bin = os.environ.get("CLAUDE_CODE_EXECPATH") or "claude"
    res = subprocess.run(
        [claude_bin, "-p", prompt, "--model", "sonnet", "--output-format", "json"],
        capture_output=True, text=True, check=True, timeout=timeout,
    )
    text = json.loads(res.stdout)["result"]
    return json.loads(re.search(r"\{[\s\S]*\}", text).group(0))             # type: ignore[union-attr]


def _context_rows(out: pathlib.Path, vocab: dict, latent_ids: list[int],
                  top: int = CONTEXTS_PER_LATENT) -> dict[int, str]:
    """Top-N rows by |h| per latent, prefixed with the sign of h. One lazy scan over
    all feathers; vocab decode via join + concat — no per-row Python."""
    paths = [out / f"latent_{cid:05d}.feather" for cid in latent_ids]
    df = (pl.scan_ipc(paths, include_file_paths="path")
          .with_columns(latent_id=pl.col.path.str.extract(r"latent_(\d+)\.feather", 1).cast(pl.Int32),
                        abs_h=pl.col.h.abs())
          .group_by("latent_id", maintain_order=True)
          .agg(pl.col("h", "context").top_k_by("abs_h", top))
          .explode("h", "context")
          .with_row_index("row")
          .collect())

    vocab_df = pl.DataFrame({"tok_id": [int(k) for k in vocab],
                             "tok":    list(vocab.values())})
    text = (df.lazy().explode("context")
            .join(vocab_df.lazy(), left_on="context", right_on="tok_id")
            .group_by("row", maintain_order=True)
            .agg(text=pl.col.tok.str.join(""),
                 latent_id=pl.col.latent_id.first(),
                 h=pl.col.h.first())
            .collect())

    rows: dict[int, list[str]] = {cid: [] for cid in latent_ids}
    for r in text.iter_rows(named=True):
        rows[r["latent_id"]].append(
            f"{'+' if r['h'] >= 0 else '−'} {json.dumps(r['text'])}")
    return {cid: f"[id {cid}]\n  " + "\n  ".join(rows[cid]) for cid in latent_ids}


def curate_describe(out: pathlib.Path, alive: list[int], vocab: dict) -> dict:
    """Label every alive latent. Batched + parallel via threads.

    Each batch is one Claude call. Threads are I/O-bound on the API; max
    :data:`DESCRIBE_PARALLEL` in flight. Wall time at 8K latents ≈ 10 minutes, ~$5."""
    rows = _context_rows(out, vocab, alive)
    batches = [alive[i:i + DESCRIBE_BATCH_SIZE] for i in range(0, len(alive), DESCRIBE_BATCH_SIZE)]
    logger.info(f"describing {len(alive)} latents in {len(batches)} batches × {DESCRIBE_PARALLEL} parallel")

    def label_batch(batch: list[int]) -> dict[int, str]:
        prompt = PROMPT_LABEL.format(n=len(batch), sign_blurb=SIGN_BLURB,
                                     rows="\n\n".join(rows[c] for c in batch))
        labels = claude_json(prompt, LabelsResponse)["labels"]
        # Keep every id; coerce missing/null to "(unlabeled)" — the frontend renders this
        # as a literal label rather than displaying a fallback. Honest absence at the API
        # boundary; not a silent .get() swallow at the call site.
        return {int(k): (labels.get(str(k)) or "(unlabeled)") for k in batch}

    with cf.ThreadPoolExecutor(max_workers=DESCRIBE_PARALLEL) as ex:
        all_labels: dict[int, str] = {}
        for d in tqdm(ex.map(label_batch, batches), total=len(batches), desc="describe"):
            all_labels.update(d)
    return {"labels": all_labels}
