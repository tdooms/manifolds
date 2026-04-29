#!/usr/bin/env bash
# Push the AE pinned in `frontend/src/lib/data.js` to R2, build the frontend
# with the bucket URL pinned, publish to Cloudflare Pages.
#
#     bin/deploy.sh
#
# Required (one-time setup):
#   1. R2 bucket created with public access; CORS GET `*` on origin.
#   2. `rclone config` adds `r2` remote (provider: S3-compatible,
#      endpoint: https://<account>.r2.cloudflarestorage.com).
#   3. `wrangler login` once; `wrangler pages project create bae` if first run.
#   4. export R2_BUCKET=bae-data-...   (the public bucket id, e.g. r2.dev hostname).
set -euo pipefail

: "${R2_BUCKET:?need R2_BUCKET (e.g. bae-data-pub-xxxx, the bucket's r2.dev subdomain)}"

ROOT="$(git rev-parse --show-toplevel)"
DATA_JS="$ROOT/frontend/src/lib/data.js"
BASE=$(sed -n 's/^export const BASE = "\(.*\)";.*/\1/p' "$DATA_JS")
NAME=$(sed -n 's/^export const NAME = "\(.*\)";.*/\1/p' "$DATA_JS")
SRC="$ROOT/artifacts/manifolds/$BASE/$NAME"
[[ -d "$SRC" ]] || { echo "no data at $SRC — run 'uv run dashboard <weights>' first"; exit 1; }

echo "→ syncing $BASE/$NAME → r2:$R2_BUCKET"
rclone copy "$SRC" "r2:$R2_BUCKET/$BASE/$NAME" --progress

echo "→ building frontend (VITE_DATA_URL=https://$R2_BUCKET.r2.dev)"
( cd "$ROOT/frontend" && VITE_DATA_URL="https://$R2_BUCKET.r2.dev" npm ci && npm run build )

echo "→ publishing to Cloudflare Pages"
( cd "$ROOT/frontend" && wrangler pages deploy dist --project-name bae )

echo "✓ deployed · https://bae.pages.dev/"
