#!/usr/bin/env bash
set -euo pipefail
LBF_SWEEP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$LBF_SWEEP_ROOT/../.TPCA/bin/python}" "$LBF_SWEEP_ROOT/scripts/run_large_lbf_sweep.py" "$@"
