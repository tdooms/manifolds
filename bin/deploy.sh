#!/usr/bin/env bash
# Push the active AE (per `frontend/src/lib/data.js`) to R2 and publish the
# frontend to Cloudflare Pages.
#
#     bin/deploy.sh
#
# One-time setup:
#   - rclone configured with an `r2` remote (S3-compatible).
#   - wrangler authenticated (`wrangler login` or CLOUDFLARE_API_TOKEN).
#   - R2 bucket public-dev URL enabled and saved to R2_PUBLIC_URL below.
set -euo pipefail

# R2 + Pages identifiers — change here if the bucket / project name change.
R2_BUCKET="bae"
R2_PUBLIC_HASH="pub-d5f674c4bd644b7d93b17b2b68f31a22"
PAGES_PROJECT="bae"
PAGES_URL="https://bae-9xf.pages.dev/"

# Tool paths — system PATH is unreliable on this machine (WSL/Windows interop).
NPM="$HOME/.local/node/bin/npm"
WRANGLER="$HOME/.local/bin/wrangler"
RCLONE="$(command -v rclone || echo "$HOME/.local/bin/rclone")"

ROOT="$(git rev-parse --show-toplevel)"
DATA_JS="$ROOT/frontend/src/lib/data.js"
BASE=$(sed -n 's/^export const BASE = "\(.*\)";.*/\1/p' "$DATA_JS")
NAME=$(sed -n 's/^export const NAME = "\(.*\)";.*/\1/p' "$DATA_JS")
SRC="$ROOT/artifacts/manifolds/$BASE/$NAME"
[[ -d "$SRC" ]] || { echo "no data at $SRC — run 'uv run dashboard <weights> --repoint' first"; exit 1; }

echo "→ syncing $BASE/$NAME → r2:$R2_BUCKET"
"$RCLONE" copy "$SRC" "r2:$R2_BUCKET/$BASE/$NAME" --progress --transfers 16 --checkers 16 \
    || { echo "rclone upload failed"; exit 1; }

echo "→ building frontend (VITE_DATA_URL=https://$R2_PUBLIC_HASH.r2.dev)"
( cd "$ROOT/frontend" && VITE_DATA_URL="https://$R2_PUBLIC_HASH.r2.dev" "$NPM" run build )

# `static/data` is a dev symlink to `artifacts/manifolds`; in prod we serve
# data from R2, so strip it out of the dist before publishing — otherwise
# Pages bloats by ~3 GB / ~16 K files. ${ROOT:?} guards against an empty $ROOT.
rm -rf "${ROOT:?}/frontend/dist/data"

# `--commit-dirty=true` skips wrangler's clean-tree check; deploys often run with
# unstaged dashboard artifacts that don't belong in git.
echo "→ publishing to Cloudflare Pages ($PAGES_PROJECT)"
( cd "$ROOT/frontend" && "$WRANGLER" pages deploy dist --project-name "$PAGES_PROJECT" --branch main --commit-dirty=true )

echo "✓ deployed · $PAGES_URL"
