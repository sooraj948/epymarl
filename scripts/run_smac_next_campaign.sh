#!/usr/bin/env bash
# Sequential 3-stage SMAC kill-reward campaign (5M steps, 4 seeds, up to 4 in parallel):
#   Stage 1: 2s3z MACA-MAPPO beta sweep (beta = 0.05, 0.2, 0.01; ramp = 0.35)
#   Stage 2: 3s_vs_3z and 5m_vs_6m benchmark (maca, qmix, mappo; std beta = 0.1, ramp = 0.35)
#   Stage 3: 2s3z MACA-MAPPO true counterfactual rollout credit assignment (K = 2, beta = 0.1, ramp = 0.35)
#
# Usage:
#   ./scripts/run_smac_next_campaign.sh             # run sequentially in current terminal
#   ./scripts/run_smac_next_campaign.sh --tmux      # launch entire 3-stage pipeline in tmux
#   ./scripts/run_smac_next_campaign.sh --dry-run   # preview all commands
#   ./scripts/run_smac_next_campaign.sh --smoke     # 240-step smoke test of all 3 stages
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
PYTHON="$REPO_DIR/.venv-smac/bin/python"
RUNNER="$SCRIPT_DIR/run_smac_killreward.py"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_DIR/.cache/matplotlib}"

if [[ "${1:-}" == "--tmux" ]]; then
    shift
    SESSION="epymarl-maca"
    WINDOW="smac-next-campaign"
    LOG_DIR="$REPO_DIR/results/smac_killreward"
    mkdir -p "$LOG_DIR"
    STAMP="$(date +%Y%m%dT%H%M%S)"
    LOG_FILE="$LOG_DIR/launch_smac_next_campaign_${STAMP}.log"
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

EXTRA_ARGS=("$@")

echo "================================================================================"
echo "[Stage 1/3] SMAC 2s3z Kill-Only: MACA-MAPPO Beta Sweep (beta = 0.05, 0.2, 0.01)"
echo "================================================================================"
"$PYTHON" -u "$RUNNER" \
    --algorithms maca \
    --maps 2s3z \
    --betas 0.05 0.2 0.01 \
    --beta-threshold -0.01 \
    --beta-ramp 0.35 \
    --score-kind cumulative_value_mean \
    --max-parallel 4 \
    "${EXTRA_ARGS[@]}"

echo "================================================================================"
echo "[Stage 2/3] SMAC 3s_vs_3z & 5m_vs_6m Kill-Only: MACA-MAPPO, QMIX, MAPPO (beta = 0.1)"
echo "================================================================================"
"$PYTHON" -u "$RUNNER" \
    --algorithms maca qmix mappo \
    --maps 3s_vs_3z 5m_vs_6m \
    --beta 0.1 \
    --beta-threshold -0.01 \
    --beta-ramp 0.35 \
    --score-kind cumulative_value_mean \
    --max-parallel 4 \
    "${EXTRA_ARGS[@]}"

echo "================================================================================"
echo "[Stage 3/3] SMAC 2s3z Kill-Only: MACA-MAPPO True CF Rollout Credit (K = 2, beta = 0.1)"
echo "================================================================================"
"$PYTHON" -u "$RUNNER" \
    --algorithms maca \
    --maps 2s3z \
    --beta 0.1 \
    --beta-threshold -0.01 \
    --beta-ramp 0.35 \
    --score-kind cumulative_value_mean \
    --counterfactual-mode true \
    --true-cf-samples 2 \
    --max-parallel 4 \
    "${EXTRA_ARGS[@]}"

