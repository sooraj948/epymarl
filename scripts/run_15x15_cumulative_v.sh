#!/usr/bin/env bash
set -euo pipefail
CUMULATIVE_V_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$CUMULATIVE_V_ROOT/../.TPCA/bin/python}" "$CUMULATIVE_V_ROOT/scripts/run_15x15_cumulative_v.py" "$@"
