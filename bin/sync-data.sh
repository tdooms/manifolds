#!/usr/bin/env bash
# Snapshot the active manifold artifacts into the committed frontend data dir.
#
# Local dev reads from `frontend/public/data/` (symlink → artifacts/manifolds);
# CI / GH Pages need a committed copy. Run this after each `uv run render`.
#
#     bin/sync-data.sh              # default config (matches frontend/src/lib/data.js)
#     bin/sync-data.sh BASE NAME    # arbitrary
set -euo pipefail

BASE="${1:-qwen3.5-0.8b}"
NAME="${2:-mixed-v2-l18-x16-b8-h0p3-nocenter-sharp}"

ROOT="$(git rev-parse --show-toplevel)"
SRC="$ROOT/artifacts/manifolds/$BASE/$NAME"
DST="$ROOT/frontend/site-data/$BASE/$NAME"

[[ -d "$SRC" ]] || { echo "no artifacts at $SRC — run 'uv run render' first"; exit 1; }

mkdir -p "$DST"
rsync -a --delete \
  --include="index.json" \
  --include="similarity.json" \
  --include="composite_*.feather" \
  --include="composite_*.json" \
  --include="composite_*_ctx.bin" \
  --exclude="*" \
  "$SRC/" "$DST/"

echo "synced → $DST"
du -sh "$DST"
