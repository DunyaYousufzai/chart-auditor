#!/usr/bin/env bash
# Make the folder of the Hugging Face Space: the app, the shared code, the API and the built page.
#   bash space/build.sh [out_folder]        (default build/space; run from the repository root, needs npm)
# Then copy the folder into the Space's git repository (see deploy/README.md).
set -euo pipefail
OUT=${1:-build/space}
rm -rf "$OUT" && mkdir -p "$OUT/src/readers"
cp space/space_app.py space/requirements.txt space/packages.txt space/README.md "$OUT/"
cp src/*.py "$OUT/src/"
cp src/readers/*.py "$OUT/src/readers/"
cp -r backend/app "$OUT/app"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
(cd frontend && npm ci --no-audit --no-fund && VITE_API_URL= npm run build)
cp -r frontend/dist "$OUT/web"
echo "Space folder ready: $OUT"
