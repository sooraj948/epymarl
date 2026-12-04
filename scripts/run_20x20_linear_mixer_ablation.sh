#!/usr/bin/env bash
set -euo pipefail
LINEAR_MIXER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${MACA_PYTHON:-$LINEAR_MIXER_ROOT/../.TPCA/bin/python}" "$LINEAR_MIXER_ROOT/scripts/run_20x20_linear_mixer_ablation.py" "$@"

