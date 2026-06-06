"""Cluster a latent's 3D points + Claude-label each cluster.

    uv run cluster artifacts/weights/qwen3.5-0.8b-l18-mlp/production/<name> 711 [--k 6] [--samples 15]

Reads the latent's feather from the atlas under ``artifacts/manifolds/<base>/<name>/``
(produced by ``uv run atlas <weights>``), runs KMeans on the (x, y, z) columns,
sends one Claude call asking for a 2-4 word label per cluster, writes
``latent_NNNNN.cluster.json`` next to the per-latent feather and refreshes
``clusters.json`` (the index of clustered latent ids).

Re-run on demand for whichever latent you're exploring.
"""
import argparse
import collections
import json
import pathlib
import re

import polars as pl
from loguru import logger

from bae import MANIFOLDS, WEIGHTS
from bae.analysis.clusters import cluster_points, cluster_stats
from bae.analysis.curation import ClustersResponse, claude_json

PROMPT = """\
You are looking at {k} geometrically distinct clusters within a single
bilinear-AE latent ("{label}"). For each cluster you get:

  (a) **Frequency stats** — the most common firing tokens and their
      immediate left/right neighbours, across **all** members. These
      describe what the cluster actually fires on at scale.
  (b) **Sample contexts** — the {samples} highest-|h| examples (±4 tokens,
      the firing token wrapped in ‹ ›, prefixed by signed h).

**Trust the frequencies more than the samples.** Top-|h| samples are
extreme, often unrepresentative. If 56% of members are followed by " not"
the pattern is a negation even when only 2 of 15 samples surface it.

Produce a **2-4 word** label per cluster describing the literal pattern at
the firing site. **Wrap literal tokens in double quotes** so the structure
of the label reads cleanly: token first, then qualifier.

- If a single token dominates the firing-site frequencies (>10%), the
  label IS that token in quotes (e.g. `"U.S." abbreviation`,
  `"do" infinitive`).
- If a negator (` not`, `'t`, ` never`) dominates the right-neighbour
  stats, name the construction as a negation: e.g. `"do not" negation`,
  `"isn't" contraction`.
- For multi-token motifs, quote the whole motif: `"to do" infinitive`,
  `"can be used" passive`.
- **If no single token dominates but the top firing tokens share a
  grammatical category** — modals (`would` / `can` / `might`),
  auxiliaries (`is` / `are` / `was`), contraction prefixes (` D`,
  ` don`, ` didn`), pronouns, conjunctions — label by category, e.g.
  `modal verbs`, `conditionals`, `contraction prefixes`, `pronouns`.
  Sample contexts often confirm the category even when no literal
  string repeats.

**`mixed` is the right answer ONLY when the top tokens are heterogeneous
AND the right/left-neighbour stats also lack structure** (true
function-word noise, low-|h| filler). Don't invent structure where there
is none — but don't bail to `mixed` just because no single token reaches
dominance: a flat distribution over a coherent grammatical category is
still real structure.

Output STRICT JSON only, no fences, no commentary:
{{"clusters": [{{"id": <int>, "label": "<2-4 words>"}}, ...]}}

Clusters:

{rows}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("weights", type=pathlib.Path, help="AE weights folder under artifacts/weights/")
    ap.add_argument("latent_id", type=int)
    ap.add_argument("-k", "--k", type=int, default=6)
    ap.add_argument("-n", "--samples", type=int, default=15)
    args = ap.parse_args()

    cache_base, *rest = args.weights.resolve().relative_to(WEIGHTS.resolve()).parts
    out = MANIFOLDS / cache_base / "/".join(rest)
    feather = out / f"latent_{args.latent_id:05d}.feather"
    df = pl.read_ipc(feather)
    logger.info(f"loaded {len(df)} rows from {feather.name}")

    cluster_id = cluster_points(df.select("x", "y", "z").to_torch(), args.k)
    stats = cluster_stats(df, cluster_id, top_n=args.samples)

    vocab: dict[str, str] = json.loads((out / "vocab.json").read_text())
    curated_labels: dict[str, str] = json.loads((out / "curated.json").read_text())["labels"]
    latent_label = curated_labels.get(str(args.latent_id), "(unlabeled)")          # honest placeholder

    contexts = df["context"].to_list()
    h = df["h"].to_list()
    stride = len(contexts[0])
    centre = stride // 2
    def fmt(counter):
        return ", ".join(f"{tok!r}:{cnt}" for tok, cnt in counter.most_common(6))

    rows_text, cluster_data = [], []
    for row in stats.iter_rows(named=True):
        members = row["members"]
        firing = collections.Counter(vocab[str(contexts[i][centre])]     for i in members)
        before = collections.Counter(vocab[str(contexts[i][centre - 1])] for i in members)
        after  = collections.Counter(vocab[str(contexts[i][centre + 1])] for i in members)

        block = [
            f"## Cluster {row['cluster']} ({row['size']} members)",
            f"  firing tokens: {fmt(firing)}",
            f"  preceded by:   {fmt(before)}",
            f"  followed by:   {fmt(after)}",
            "  samples:",
        ]
        for mi in row["sample_idx"]:
            tokens = [vocab[str(c)] for c in contexts[mi]]
            tokens[centre] = f"‹{tokens[centre]}›"
            block.append(f"    {h[mi]:+5.1f}  {json.dumps(''.join(tokens))}")
        rows_text.append("\n".join(block))
        cluster_data.append({
            "id": int(row["cluster"]),
            "centroid": list(row["centroid"]),
            "size": int(row["size"]),
            "sample_indices": list(row["sample_idx"]),
        })

    prompt = PROMPT.format(k=args.k, samples=args.samples,
                           label=latent_label, rows="\n\n".join(rows_text))
    logger.info(f"prompt {len(prompt)//1024} KB → claude sonnet")
    label_by_id = {c["id"]: c["label"] for c in claude_json(prompt, ClustersResponse)["clusters"]}
    for c in cluster_data:
        c["label"] = label_by_id[c["id"]]                                          # KeyError = wrong shape

    payload = {
        "latent_id": args.latent_id,
        "latent_label": latent_label,
        "k": args.k,
        "cluster_per_point": cluster_id.tolist(),
        "clusters": cluster_data,
    }
    target = out / f"latent_{args.latent_id:05d}.cluster.json"
    target.write_text(json.dumps(payload))
    logger.info(f"wrote {target.name}: {[c['label'] for c in cluster_data]}")

    # Index of clustered latents — drives the landing-page sidebar. Rebuilt
    # from the directory each run, so removing a stale ``cluster.json`` keeps
    # the index honest.
    ids = sorted(
        int(m.group(1))
        for p in out.glob("latent_*.cluster.json")
        if (m := re.search(r"latent_(\d+)\.cluster\.json", p.name))
    )
    (out / "clusters.json").write_text(json.dumps(ids))


if __name__ == "__main__":
    main()
