#!/usr/bin/env bash
# MAPPO -> QMIX -> MACA -> COMA on SMAC 3m/2s3z with the kill-only reward (5M steps, 4 seeds, 6 parallel).
# Examples:
#   ./scripts/run_smac_killreward.sh --tmux                      # start now in tmux
#   ./scripts/run_smac_killreward.sh --tmux --start-at 22:00     # scheduled
#   ./scripts/run_smac_killreward.sh --smoke --algorithms mappo qmix maca coma --maps 3m --seeds 1587
#   ./scripts/run_smac_killreward.sh --plot-only --output results/smac_killreward/<suite>
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_DIR/.cache/matplotlib}"
exec "$REPO_DIR/.venv-smac/bin/python" "$SCRIPT_DIR/run_smac_killreward.py" "$@"

