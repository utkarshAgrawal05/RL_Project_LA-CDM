#!/bin/bash
# Test evaluation of a trained run (official protocol: 1 rollout per patient, T 1.0, 5 seeds), scored twice:
#   results/test/<run>      -> final diagnosis = the decision agent's answer (LA-CDM's protocol)
#   results/test/<run>_ha   -> final diagnosis = the hypothesis agent's last hypothesis, on the SAME rollouts
#                             (same tests, same stopping points, same cost; replayed from the saved trajectories)
#   bash eval_common.sh <run>
set -euo pipefail
RUN="${1:?usage: eval_common.sh <run name>}"
source "$(dirname "$0")/env.sh"
BEST=$($PY -c "import json; print(json.load(open('$REPO/runs/$RUN/best.json'))['adapter'])")
echo "best validation checkpoint: $BEST"
$PY src/evaluate_b200.py --name "$RUN" --adapter "$BEST" --seeds 0 1 2 3 4 --save-text
$PY src/evaluate_b200.py --name "${RUN}_ha" --replay-from "$REPO/results/test/$RUN" --final-diagnosis ha --seeds 0 1 2 3 4
