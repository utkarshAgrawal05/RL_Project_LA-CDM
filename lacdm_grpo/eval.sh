#!/bin/bash
# Test evaluation (DA answer and HA-readout scores), see ../eval_common.sh
set -euo pipefail
bash "$(dirname "$0")/../eval_common.sh" lacdm_grpo
