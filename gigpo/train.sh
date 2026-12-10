#!/bin/bash
# LA-CDM + GiGPO for the decision agent (anchor = set of tests obtained so far, gamma 0.95, omega 1); 2000 steps.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
$PY src/train_b200.py --run gigpo --gigpo --gigpo-omega 1.0 --gigpo-gamma 0.95 --max-steps 2000 "$@"
