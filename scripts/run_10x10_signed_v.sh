#!/usr/bin/env bash
set -euo pipefail
SIGNED_V_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$SIGNED_V_ROOT/../.TPCA/bin/python}" "$SIGNED_V_ROOT/scripts/run_10x10_signed_v.py" "$@"
