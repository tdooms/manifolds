"""Composite labelling via Claude. Two passes:

* :func:`curate_picks` — one cheap Claude call over the top-300-by-importance candidates,
  asking for a fixed-size pick of the most-nameable composites.
* :func:`curate_describe` — one batched Claude call per ``BATCH_SIZE`` composites in
  parallel, labelling every alive composite. ``picks`` is then the top-N labelled by
  importance.

Inputs are the dashboard-dump artifacts (``composite_NNNNN.feather``, ``vocab.json``).
Output is a ``curated.json``-shaped dict: ``{labels: {id: label}, picks: [{id, label}]}``.
"""
import concurrent.futures as cf
import json
import os
import pathlib
import re
import subprocess

import polars as pl
from loguru import logger
from tqdm import tqdm

from autoencoders.paths import composite_feather

CONTEXTS_PER_COMPOSITE = 5                                                  # top-|h| context windows shown per composite
DESCRIBE_BATCH_SIZE = 80                                                    # composites per Claude call in describe-mode
DESCRIBE_PARALLEL = 8                                                       # concurrent Claude calls
PICKS_CANDIDATE_POOL = 300                                                  # top-importance pool fed to picks-mode
CLAUDE_TIMEOUT_S = 1800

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


def _claude(prompt: str, timeout: int = CLAUDE_TIMEOUT_S) -> str:
    """Block on a single ``claude -p`` call. Returns the raw text payload."""
    claude_bin = os.environ.get("CLAUDE_CODE_EXECPATH") or "claude"
    res = subprocess.run(
        [claude_bin, "-p", prompt, "--model", "sonnet", "--output-format", "json"],
        capture_output=True, text=True, check=True, timeout=timeout,
    )
    return json.loads(res.stdout)["result"]


def _parse_json_blob(text: str) -> dict:
    return json.loads(re.search(r"\{[\s\S]*\}", text).group(0))


def _context_rows(out: pathlib.Path, vocab: dict, composite_ids: list[int],
                  top: int = CONTEXTS_PER_COMPOSITE) -> dict[int, str]:
    """For each composite, top-N contexts by |h|, each prefixed with the sign of h
    (+ / −). Mixed-sign composites surface both directions naturally; for one-sided
    composites all rows carry the same sign — equally informative."""
    rows = {}
    for cid in tqdm(composite_ids, desc="contexts"):
        df = pl.read_ipc(composite_feather(out, cid))
        order = (df["h"].abs() * -1).arg_sort()[:top].to_list()
        h = df["h"].to_list()
        context = df["context"].to_list()
        lines = [
            f"{'+' if h[i] >= 0 else '−'} {json.dumps(''.join(vocab[str(c)] for c in context[i]))}"
            for i in order
        ]
        rows[cid] = f"[id {cid}]\n  " + "\n  ".join(lines)
    return rows


def curate_picks(out: pathlib.Path, importance: dict[int, float], vocab: dict,
                 *, n_picks: int) -> dict:
    """Top-300 by importance → ``n_picks`` picks via one Claude call. Cheap path."""
    candidates = sorted(importance, key=importance.get, reverse=True)[:PICKS_CANDIDATE_POOL]
    rows = _context_rows(out, vocab, candidates)
    prompt = PROMPT_PICKS.format(n=len(candidates), picked=n_picks, sign_blurb=SIGN_BLURB,
                                 rows="\n\n".join(rows[c] for c in candidates))
    logger.info(f"prompt {len(prompt)//1024} KB · {len(candidates)} candidates → claude sonnet")
    return _parse_json_blob(_claude(prompt))


def curate_describe(out: pathlib.Path, alive: list[int], vocab: dict,
                    importance: dict[int, float], *, n_picks: int) -> dict:
    """Label every alive composite. Batched + parallel via threads.

    Each batch is one Claude call. Threads are I/O-bound on the API; max
    :data:`DESCRIBE_PARALLEL` in flight. Wall time at 8K composites ≈ 10 minutes, ~$5.
    """
    rows = _context_rows(out, vocab, alive)
    batches = [alive[i:i + DESCRIBE_BATCH_SIZE] for i in range(0, len(alive), DESCRIBE_BATCH_SIZE)]
    logger.info(f"describing {len(alive)} composites in {len(batches)} batches × {DESCRIBE_PARALLEL} parallel")

    def label_batch(batch: list[int]) -> dict[int, str]:
        prompt = PROMPT_LABEL.format(n=len(batch), sign_blurb=SIGN_BLURB,
                                     rows="\n\n".join(rows[c] for c in batch))
        labels = _parse_json_blob(_claude(prompt))["labels"]
        return {int(k): v for k, v in labels.items() if v}

    with cf.ThreadPoolExecutor(max_workers=DESCRIBE_PARALLEL) as ex:
        all_labels: dict[int, str] = {}
        for d in tqdm(ex.map(label_batch, batches), total=len(batches), desc="describe"):
            all_labels.update(d)
    picks = sorted(all_labels.items(), key=lambda kv: -importance[kv[0]])[:n_picks]
    return {"labels": all_labels, "picks": [{"id": cid, "label": lbl} for cid, lbl in picks]}
