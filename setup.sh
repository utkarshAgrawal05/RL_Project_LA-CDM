#!/bin/bash
# Build the working tree: upstream LA-CDM (pinned commit) + our patches + our files.
#   bash setup.sh            -> ./LA-CDM/ (all commands in this README run from there via env.sh)
set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
UPSTREAM=https://github.com/dharouni/LA-CDM.git
COMMIT=3f435a10f569c3255172c1ef8fe7880c6edb7fee
if [ ! -d "$REPO/LA-CDM/.git" ]; then
  git clone "$UPSTREAM" "$REPO/LA-CDM"
fi
cd "$REPO/LA-CDM"
git checkout -q "$COMMIT"
git checkout -q -- .                       # idempotent: start from the pristine upstream files
for p in "$REPO"/patches/*.patch; do
  git apply --whitespace=nowarn "$p"
  echo "applied $(basename "$p")"
done
cp "$REPO"/overlay/src/*.py src/
cp "$REPO"/overlay/scripts/*.py scripts/
mkdir -p "$REPO/data" "$REPO/runs" "$REPO/results" "$REPO/logs"
echo "Working tree ready: $REPO/LA-CDM"
