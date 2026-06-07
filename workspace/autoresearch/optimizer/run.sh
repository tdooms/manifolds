#!/usr/bin/env bash
# Single-round autoresearch harness for the BAE optimizer track.
#
# Usage:
#   run.sh <round_id> <proposal_tag> [<hydra-overrides>...]
#
# Example:
#   run.sh r001 muon-spectral 'optimizer=aurora'
#   run.sh r002 cpaurora-default 'optimizer=cpaurora'
#
# Contract: read-only on context.md and ledger/. Prints a single JSON line to
# stdout: {"mse": float|null, "density": float|null,
# "status": "success"|"killed:wallclock"|"killed:nan"|"error", "weights": "<path>"}.
#
# Hard kills:
#   - Wall-clock: SIGKILL on `uv run train` at T+5min via `timeout`.
#   - NaN/Inf: post-hoc, if the comparison-DB row has NaN, status = "killed:nan".
#   - No-progress: not implemented (see context.md "Hard kills, current state").
#
# The 5-min budget intentionally trims steps from the canonical 1024 → 512 so
# rounds iterate fast. Promoted proposals re-run at the full 1024 / 15-min budget
# for the paper number.

set -euo pipefail

if [ $# -lt 2 ]; then
    echo "usage: $0 <round_id> <proposal_tag> [<hydra-overrides>...]" >&2
    exit 64
fi

ROUND_ID="$1"
PROPOSAL_TAG="$2"
shift 2

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$REPO_ROOT"

ACTIVATIONS="data/activations/qwen3.5-0.8b-l18-mlp"
SAVE_BASE="qwen3.5-0.8b-l18-mlp"
TAG="autoresearch-${ROUND_ID}-${PROPOSAL_TAG}"
WALLCLOCK_SECONDS=300
STEPS=512

if [ ! -d "$ACTIVATIONS" ]; then
    echo "{\"mse\": null, \"density\": null, \"status\": \"error\", \"weights\": null, \"reason\": \"activations cache missing: $ACTIVATIONS\"}"
    exit 1
fi

set +e
timeout --signal=SIGKILL "$WALLCLOCK_SECONDS" uv run train \
    activations="$ACTIVATIONS" \
    autoencoder.kind=composite \
    autoencoder.alpha=0.3 \
    steps="$STEPS" \
    "autoencoder.tags=[${TAG}]" \
    project=auto-bae \
    "$@" \
    > "/tmp/autoresearch-${ROUND_ID}-${PROPOSAL_TAG}.log" 2>&1
TRAIN_EXIT=$?
set -e

if [ "$TRAIN_EXIT" -eq 137 ] || [ "$TRAIN_EXIT" -eq 124 ]; then
    echo "{\"mse\": null, \"density\": null, \"status\": \"killed:wallclock\", \"weights\": null, \"log\": \"/tmp/autoresearch-${ROUND_ID}-${PROPOSAL_TAG}.log\"}"
    exit 0
elif [ "$TRAIN_EXIT" -ne 0 ]; then
    echo "{\"mse\": null, \"density\": null, \"status\": \"error\", \"weights\": null, \"exit\": $TRAIN_EXIT, \"log\": \"/tmp/autoresearch-${ROUND_ID}-${PROPOSAL_TAG}.log\"}"
    exit 0
fi

# Resolve the actual save_dir (the name encodes hyperparameters, so it may differ from EXPECTED_DIR).
SAVE_DIR=$(ls -dt artifacts/weights/${SAVE_BASE}/composite-*-${TAG} 2>/dev/null | head -1 || true)
if [ -z "$SAVE_DIR" ]; then
    echo "{\"mse\": null, \"density\": null, \"status\": \"error\", \"weights\": null, \"reason\": \"no save_dir matching ${TAG}\"}"
    exit 0
fi

# Compute metrics. `evaluate` upserts a row into artifacts/evals/comparison.parquet.
uv run python -m bae.cli.evaluate "$SAVE_DIR" --scope activation >/dev/null 2>&1 || true

uv run python -c "
import json, math, pathlib, sys
import polars as pl
folder = pathlib.Path('$SAVE_DIR')
db = pathlib.Path('artifacts/evals/comparison.parquet')
if not db.exists():
    print(json.dumps({'mse': None, 'density': None, 'status': 'error', 'weights': str(folder), 'reason': 'no comparison.parquet'}))
    sys.exit(0)
row = pl.read_parquet(db).filter(pl.col('checkpoint/name') == folder.name).sort('eval/updated_at').tail(1)
if row.is_empty():
    print(json.dumps({'mse': None, 'density': None, 'status': 'error', 'weights': str(folder), 'reason': 'no row for checkpoint'}))
    sys.exit(0)
r = row.row(0, named=True)
mse = r.get('acts/nmse/mean')
density = r.get('acts/density/mean')
status = 'success'
if mse is None or (isinstance(mse, float) and (math.isnan(mse) or math.isinf(mse))):
    status = 'killed:nan'
elif density is None or (isinstance(density, float) and (math.isnan(density) or math.isinf(density))):
    status = 'killed:nan'
print(json.dumps({'mse': mse, 'density': density, 'status': status, 'weights': str(folder)}))
"
