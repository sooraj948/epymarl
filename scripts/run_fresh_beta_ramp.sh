#!/usr/bin/env bash
set -euo pipefail
SWEEP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$SWEEP_ROOT/../.TPCA/bin/python}" "$SWEEP_ROOT/scripts/run_fresh_beta_ramp.py" "$@"
