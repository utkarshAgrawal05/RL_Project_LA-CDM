#!/bin/bash
# LA-CDM + VinePPO for the decision agent (K = 8 Monte-Carlo continuations per intermediate state); 2000 steps.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
$PY src/train_b200.py --run vineppo --vine --vine-k 8 --max-steps 2000 "$@"
