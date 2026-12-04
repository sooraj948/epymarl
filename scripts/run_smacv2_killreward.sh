#!/usr/bin/env bash
# MAPPO -> QMIX -> MACA -> COMA on SMACv2 protoss_5_vs_5, terran_5_vs_5, zerg_5_vs_5 with the kill-only reward (5M steps, 4 seeds, 6 parallel).
# Examples:
#   ./scripts/run_smacv2_killreward.sh --tmux                      # start now in tmux
#   ./scripts/run_smacv2_killreward.sh --tmux --start-at 22:00     # scheduled
#   ./scripts/run_smacv2_killreward.sh --smoke --algorithms mappo qmix maca coma --maps protoss_5_vs_5 --seeds 1587
#   ./scripts/run_smacv2_killreward.sh --plot-only --output results/smacv2_killreward/<suite>
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_DIR/.cache/matplotlib}"
exec "$REPO_DIR/.venv-smac/bin/python" "$SCRIPT_DIR/run_smacv2_killreward.py" "$@"

