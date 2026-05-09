#!/usr/bin/env bash
# Push the active AE (per `frontend/src/lib/manifest.json`) to R2 and publish the
# frontend to Cloudflare Pages.
#
#     bin/deploy.sh
#
# One-time setup:
#   - rclone configured with an `r2` remote (S3-compatible).
#   - wrangler authenticated (`wrangler login` or CLOUDFLARE_API_TOKEN).
#   - R2 bucket public-dev URL enabled and saved to R2_PUBLIC_HASH below.
set -euo pipefail

# R2 + Pages identifiers — change here if the bucket / project name change.
R2_BUCKET="bae"
R2_PUBLIC_HASH="pub-d5f674c4bd644b7d93b17b2b68f31a22"
PAGES_PROJECT="bae"
PAGES_URL="https://bae-9xf.pages.dev"

# Tool paths — system PATH is unreliable on this machine (WSL/Windows interop).
NPM="$HOME/.local/node/bin/npm"
WRANGLER="$HOME/.local/bin/wrangler"
RCLONE="$(command -v rclone || echo "$HOME/.local/bin/rclone")"

ROOT="$(git rev-parse --show-toplevel)"
MANIFEST="$ROOT/frontend/src/lib/manifest.json"
# Read manifest fields via Python — the script only needs two strings, no point
# adding a ``jq`` dependency for that. Python 3 is universally available here.
BASE=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['base'])" "$MANIFEST")
NAME=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['name'])" "$MANIFEST")
SRC="$ROOT/artifacts/manifolds/$BASE/$NAME"

# Pre-flight: the files the frontend fetches at boot must all exist non-empty.
# ``clusters.json`` is written by ``uv run cluster <id>`` and drives the
# landing-page sidebar — without it the sidebar silently empties on prod.
for f in index.json index.feather vocab.json curated.json clusters.json; do
    [[ -s "$SRC/$f" ]] || { echo "missing or empty: $SRC/$f — re-run 'uv run dashboard <weights>' (and 'uv run cluster <id>' for clusters.json)"; exit 1; }
done

echo "→ syncing $BASE/$NAME → r2:$R2_BUCKET"
"$RCLONE" copy "$SRC" "r2:$R2_BUCKET/$BASE/$NAME" --progress --transfers 16 --checkers 16

echo "→ building frontend (VITE_DATA_URL=https://$R2_PUBLIC_HASH.r2.dev)"
( cd "$ROOT/frontend" && VITE_DATA_URL="https://$R2_PUBLIC_HASH.r2.dev" "$NPM" run build )

# `static/data` is a dev symlink to `artifacts/manifolds`; in prod we serve
# data from R2, so strip it out of the dist before publishing — otherwise
# Pages bloats by ~3 GB / ~16 K files. ${ROOT:?} guards against an empty $ROOT.
rm -rf "${ROOT:?}/frontend/dist/data"

echo "→ publishing to Cloudflare Pages ($PAGES_PROJECT)"
( cd "$ROOT/frontend" && "$WRANGLER" pages deploy dist --project-name "$PAGES_PROJECT" --branch main --commit-dirty=true )

# Post-flight: verify the deployed site can actually fetch the data files. Catches
# wrong R2_PUBLIC_HASH, wrong manifest contents, or stale Pages cache before the
# user opens the browser to a 404 cascade.
echo "→ smoke-testing $PAGES_URL"
# Poll Pages until it serves 200 (replaces a magic ``sleep 5`` with a real readiness
# check). 30 attempts × 1 s = 30 s ceiling; a healthy deploy goes through in 1-3 s.
for _ in $(seq 1 30); do
    curl -fsS "$PAGES_URL/" -o /dev/null && break
    sleep 1
done
for f in index.json index.feather vocab.json curated.json clusters.json; do
    url="https://$R2_PUBLIC_HASH.r2.dev/$BASE/$NAME/$f"
    curl -fsS "$url" -o /dev/null || { echo "post-deploy 404 at $url"; exit 1; }
done
curl -fsS "$PAGES_URL/" -o /dev/null || { echo "post-deploy 404 at $PAGES_URL"; exit 1; }

echo "✓ deployed · $PAGES_URL"
