#!/usr/bin/env bash
set -euo pipefail
PARTIAL_SWEEP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$PARTIAL_SWEEP_ROOT/../.TPCA/bin/python}" "$PARTIAL_SWEEP_ROOT/scripts/run_partial_and_baselines.py" "$@"
