#!/usr/bin/env bash
set -euo pipefail
LBF_LEVEL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$LBF_LEVEL_ROOT/../.TPCA/bin/python}" \
  "$LBF_LEVEL_ROOT/scripts/run_lbf_level_experiments.py" "$@"
