#!/usr/bin/env bash
set -euo pipefail
SCORE_SWEEP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$SCORE_SWEEP_ROOT/../.TPCA/bin/python}" "$SCORE_SWEEP_ROOT/scripts/run_15x15_score_sweep.py" "$@"
