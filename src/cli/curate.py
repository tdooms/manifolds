"""Pick ~20 composites worth featuring on the dashboard via a single Claude call.

Reads a manifold dir produced by ``cli.render``. Pre-filters to the top
candidates by Wick importance, sends each one's 5 highest-intensity sampled
context windows to Claude (via ``claude -p``), and asks it to pick the most
semantically coherent / nameable patterns. Writes ``curated.json`` to the
same dir.

Usage:
    uv run curate <manifold-dir>
    uv run curate artifacts/manifolds/qwen3.5-0.8b/mixed-v2-l18-x16-b8-h3e-1
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import polars as pl
from loguru import logger
from tqdm import tqdm

CLAUDE = os.environ["CLAUDE_CODE_EXECPATH"]
MODEL = "sonnet"
N_CANDIDATES = 300                                                              # pre-filter by importance
TOP_PER_COMPOSITE = 5
N_PICKED = 20

PROMPT = """\
You are looking at top-activating token contexts from {n} candidate composites
of a sparse bilinear autoencoder trained on a language model. Each composite
fires when its bilinear form is large on the residual stream; the lines
below are the 5 highest-intensity sampled contexts (±4 tokens, central
token is the firing site).

Pick the **{picked}** composites with the clearest, most nameable pattern —
a specific syntax, domain, semantic class, language feature, etc. Skip
composites whose contexts look noisy or arbitrary.

Output STRICT JSON, no code fences, no commentary:
{{"picks": [{{"id": <int>, "label": "<2-5 word description>"}}, ...]}}

Composites:
{rows}
"""


def top_contexts(feather_path: Path, vocab: dict, top: int) -> list[str]:
    df = pl.read_ipc(feather_path)
    intensity = df["intensity"].to_numpy()
    context = df["context"].to_list()
    order = intensity.argsort()[::-1][:top].tolist()
    return ["".join(vocab[str(c)] for c in context[i]) for i in order]


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: curate <manifold-dir>")
    out = Path(sys.argv[1]).resolve()
    index = json.loads((out / "index.json").read_text())
    vocab = json.loads((out / "vocab.json").read_text())

    candidates = [int(cid) for cid, _ in
                  sorted(index["importance"].items(), key=lambda kv: -kv[1])[:N_CANDIDATES]]

    rows = []
    for cid in tqdm(candidates, desc="contexts"):
        ctx = top_contexts(out / f"composite_{cid:05d}.feather", vocab, TOP_PER_COMPOSITE)
        rows.append(f"[id {cid}]\n  " + "\n  ".join(json.dumps(c) for c in ctx))
    prompt = PROMPT.format(n=len(candidates), picked=N_PICKED, rows="\n\n".join(rows))
    logger.info(f"prompt {len(prompt)//1024} KB over {len(candidates)} candidates → claude {MODEL}")

    res = subprocess.run(
        [CLAUDE, "-p", prompt, "--model", MODEL, "--output-format", "json"],
        capture_output=True, text=True, check=True, timeout=900,
    )
    text = json.loads(res.stdout)["result"]
    picks = json.loads(re.search(r"\{[\s\S]*\}", text).group(0))
    (out / "curated.json").write_text(json.dumps(picks, indent=2))
    logger.info(f"wrote {out/'curated.json'}: {len(picks['picks'])} composites")


if __name__ == "__main__":
    main()
