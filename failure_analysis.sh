#!/bin/bash
# Failure analysis of the three test evaluations (after all eval.sh runs) -> results/analysis/lacdm_failures/report.txt
set -euo pipefail
source "$(dirname "$0")/env.sh"
$PY src/analyze_failures.py
