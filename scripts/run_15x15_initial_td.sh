#!/usr/bin/env bash
set -euo pipefail
INITIAL_TD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$INITIAL_TD_ROOT/../.TPCA/bin/python}" "$INITIAL_TD_ROOT/scripts/run_15x15_initial_td.py" "$@"
