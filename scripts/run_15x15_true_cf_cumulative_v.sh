#!/usr/bin/env bash
set -euo pipefail
TRUE_CF_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$TRUE_CF_ROOT/../.TPCA/bin/python}" "$TRUE_CF_ROOT/scripts/run_15x15_true_cf_cumulative_v.py" "$@"
