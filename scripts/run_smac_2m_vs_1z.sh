#!/usr/bin/env bash
# SMAC 2m_vs_1z kill-reward benchmark (5M steps, 4 seeds, 4 in parallel):
#   Algorithms: qmix, maca (MACA-MAPPO, beta = 0.1, ramp = 0.35), mappo
#   Seeds:      1587, 2398, 2875, 3370
#
# Usage:
#   ./scripts/run_smac_2m_vs_1z.sh             # run in current terminal
#   ./scripts/run_smac_2m_vs_1z.sh --tmux      # launch in tmux session epymarl-maca
#   ./scripts/run_smac_2m_vs_1z.sh --dry-run   # preview all 12 commands
#   ./scripts/run_smac_2m_vs_1z.sh --smoke     # 240-step smoke test
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
PYTHON="$REPO_DIR/.venv-smac/bin/python"
RUNNER="$SCRIPT_DIR/run_smac_killreward.py"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_DIR/.cache/matplotlib}"

if [[ "${1:-}" == "--tmux" ]]; then
    shift
    SESSION="epymarl-maca"
    WINDOW="smac-2m-vs-1z"
    LOG_DIR="$REPO_DIR/results/smac_killreward"
    mkdir -p "$LOG_DIR"
    STAMP="$(date +%Y%m%dT%H%M%S)"
    LOG_FILE="$LOG_DIR/launch_smac_2m_vs_1z_${STAMP}.log"
    if ! tmux has-session -t "=$SESSION" 2>/dev/null; then
        tmux new-session -d -s "$SESSION" -c "$REPO_DIR"
    fi
    CMD="$(printf '%q ' "$0" "$@")"
    WIN_INFO="$(tmux new-window -d -P -F '#{window_index}:#{window_name}' -t "${SESSION}:" -n "$WINDOW" -c "$REPO_DIR" "exec $CMD >> $(printf '%q' "$LOG_FILE") 2>&1")"
    TARGET="${SESSION}:${WIN_INFO%%:*}"
    tmux set-option -w -t "$TARGET" remain-on-exit on >/dev/null 2>&1 || true
    echo "Started tmux window ${SESSION}:${WIN_INFO}"
    echo "Campaign log: ${LOG_FILE}"
    echo "Attach with: tmux attach -t ${SESSION} \\; select-window -t ${TARGET}"
    exit 0
fi

echo "================================================================================"
echo "SMAC 2m_vs_1z Kill-Only: QMIX, MACA-MAPPO (beta = 0.1), MAPPO (5M steps, 4 seeds)"
echo "================================================================================"
exec "$PYTHON" -u "$RUNNER" \
    --algorithms qmix maca mappo \
    --maps 2m_vs_1z \
    --beta 0.1 \
    --beta-threshold -0.01 \
    --beta-ramp 0.35 \
    --score-kind cumulative_value_mean \
    --max-parallel 4 \
    "$@"

