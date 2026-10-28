#!/usr/bin/env bash
set -euo pipefail
LBF_CF_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$LBF_CF_ROOT/../.TPCA/bin/python}" \
  "$LBF_CF_ROOT/scripts/run_lbf_cf_experiments.py" "$@"
