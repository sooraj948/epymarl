#!/usr/bin/env bash
# MAPPO -> QMIX -> MACA on SMAClite 2s3z/3s5z with the kill-only reward and C++ RVO2 (5M steps, 4 seeds, 6 parallel).
# Examples:
#   ./scripts/run_smaclite_killreward.sh --tmux                      # start now in tmux
#   ./scripts/run_smaclite_killreward.sh --tmux --start-at 22:00     # scheduled
#   ./scripts/run_smaclite_killreward.sh --smoke --algorithms mappo qmix maca --maps 2s3z 3s5z --seeds 1587
#   ./scripts/run_smaclite_killreward.sh --plot-only --output results/smaclite_killreward/<suite>
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_DIR/.cache/matplotlib}"
exec "$REPO_DIR/.venv-smac/bin/python" "$SCRIPT_DIR/run_smaclite_killreward.py" "$@"

