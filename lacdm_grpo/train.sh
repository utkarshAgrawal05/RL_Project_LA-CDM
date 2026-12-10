#!/bin/bash
# LA-CDM reproduction (GRPO): official schedule and hyper-parameters, 2 epochs = 3840 steps, validation every 100 steps
# (240 patients x 8 rollouts, T 0.9); the checkpoint with the best validation mean class accuracy -> runs/lacdm_grpo/best.json
set -euo pipefail
source "$(dirname "$0")/../env.sh"
$PY src/train_b200.py --run lacdm_grpo "$@"
