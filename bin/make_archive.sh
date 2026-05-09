#!/usr/bin/env bash
# Build the NeurIPS submission archive (zip — Windows-friendly). Drives the file
# list from `git ls-files` so anything gitignored (.venv, .pytest_cache,
# _weights/, _activations/, _logs/, artifacts/{logs,manifolds,figures/cache,
# review,reports}, frontend/{node_modules,dist,.svelte-kit,…}) is excluded by
# construction. Plus a small explicit blacklist for tracked-but-not-shipping
# files: deploy.sh, this script, retired workspace code, .github CI, .wrangler,
# frontend/.astro cache.
#
#     bin/make_archive.sh   →   bae-neurips.zip at repo root.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
NAME="$(basename "$ROOT")"
OUT="${ROOT}/bae-neurips.zip"

rm -f "$OUT"
cd "$(dirname "$ROOT")"
git -C "$NAME" ls-files --cached --others --exclude-standard \
    | grep -vE '^(CLAUDE\.md|bin/deploy\.sh|bin/make_archive\.sh|workspace/|\.github/|\.wrangler/|frontend/\.astro/|bae-neurips\.zip$)' \
    | sed "s,^,${NAME}/," \
    | python3 -c '
import sys, zipfile
out = sys.argv[1]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for path in sys.stdin.read().splitlines():
        if path:
            z.write(path)
' "$OUT"

echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
