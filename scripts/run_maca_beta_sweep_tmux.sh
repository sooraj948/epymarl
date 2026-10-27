#!/usr/bin/env bash
# Run the 10x10 beta sweep, then 15x15 MAPPO/MACA, in a detached tmux window.
set -euo pipefail

SWEEP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SWEEP_PYTHON="${MACA_PYTHON:-$SWEEP_ROOT/../.TPCA/bin/python}"
SWEEP_SESSION="${MACA_TMUX_SESSION:-epymarl-maca}"
SWEEP_PARALLEL="${MAX_PARALLEL:-4}"
SWEEP_SEED_TEXT="${MACA_SEEDS:-1587 2398 2875 3370}"
SWEEP_NORMALIZATION="${MACA_REWARD_STANDARDIZATION:-environment}"
read -r -a SWEEP_SEEDS <<< "$SWEEP_SEED_TEXT"

if [[ $# -gt 1 ]]; then
    printf 'Usage: %s [--dry-run|--help]\n' "$0" >&2
    exit 2
fi
case "${1:-}" in
    --help|-h)
        cat <<'HELP'
Usage: ./scripts/run_maca_beta_sweep_tmux.sh [--dry-run]

Stage 1: LBF 10x10-3p-3f, MACA beta = 0.02, 0.05, 0.12, 0.18.
Stage 2: LBF 15x15-4p-3f, vanilla MAPPO and MACA beta = 0.1.
Both stages use 4,000,000 steps per run and seeds 1587 2398 2875 3370.
Stages run sequentially, with at most 4 trainers at once (24 runs total).
The tmux session is created if needed; an existing session gets a fresh window.

Optional environment variables:
  MAX_PARALLEL=4
  MACA_SEEDS="1587 2398 2875 3370"
  MACA_REWARD_STANDARDIZATION=environment  # or shaped
  MACA_TMUX_SESSION=epymarl-maca
  MACA_PYTHON=/path/to/python

--dry-run prints all training commands without starting tmux or training.
HELP
        exit 0 ;;
    ""|--dry-run|--worker) ;;
    *) printf 'Unknown argument: %s\nUse --help for usage.\n' "$1" >&2; exit 2 ;;
esac

if [[ ! -x "$SWEEP_PYTHON" ]]; then
    printf 'Python executable not found: %s\nSet MACA_PYTHON to Python 3.10 or newer.\n' "$SWEEP_PYTHON" >&2
    exit 2
fi

SWEEP_COMMON=(--max-parallel "$SWEEP_PARALLEL" --seeds "${SWEEP_SEEDS[@]}"
    --maca-reward-standardization "$SWEEP_NORMALIZATION")
SWEEP_10=("$SWEEP_PYTHON" -u "$SWEEP_ROOT/scripts/run_shared_suite.py"
    --tasks 10x10_3p3f --methods maca --betas 0.02 0.05 0.12 0.18 "${SWEEP_COMMON[@]}")
SWEEP_15=("$SWEEP_PYTHON" -u "$SWEEP_ROOT/scripts/run_shared_suite.py"
    --tasks 15x15_4p3f --methods mappo maca --betas 0.1 "${SWEEP_COMMON[@]}")

if [[ "${1:-}" == --dry-run ]]; then
    "${SWEEP_10[@]}" --dry-run
    "${SWEEP_15[@]}" --dry-run
    exit 0
fi

if [[ "${1:-}" == --worker ]]; then
    if [[ -n "${MACA_CONSOLE_LOG:-}" ]]; then
        exec > >(tee -a -- "$MACA_CONSOLE_LOG") 2>&1
    fi
    trap 'SWEEP_STATUS=$?; printf "\nSweep finished with exit code %s\n" "$SWEEP_STATUS"' EXIT
    "${SWEEP_10[@]}"
    "${SWEEP_15[@]}"
    exit 0
fi

command -v tmux >/dev/null || { printf 'tmux is required.\n' >&2; exit 2; }
# Validate both sets of arguments before creating a tmux window.
"${SWEEP_10[@]}" --dry-run >/dev/null
"${SWEEP_15[@]}" --dry-run >/dev/null
mkdir -p -- "$SWEEP_ROOT/results/shared_suite"
SWEEP_LOG="$(mktemp "$SWEEP_ROOT/results/shared_suite/beta_sweep_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")"
printf -v SWEEP_COMMAND '%q ' env "MACA_PYTHON=$SWEEP_PYTHON" "MAX_PARALLEL=$SWEEP_PARALLEL" \
    "MACA_SEEDS=$SWEEP_SEED_TEXT" "MACA_REWARD_STANDARDIZATION=$SWEEP_NORMALIZATION" \
    "MACA_CONSOLE_LOG=$SWEEP_LOG" bash "$SWEEP_ROOT/scripts/run_maca_beta_sweep_tmux.sh" --worker

if tmux has-session -t "=$SWEEP_SESSION" 2>/dev/null; then
    SWEEP_TARGET="$(tmux new-window -d -P -F '#{session_name}:#{window_index}' \
        -t "$SWEEP_SESSION:" -n beta-sweep-lbf -c "$SWEEP_ROOT" "exec $SWEEP_COMMAND")"
else
    SWEEP_TARGET="$(tmux new-session -d -P -F '#{session_name}:#{window_index}' \
        -s "$SWEEP_SESSION" -n beta-sweep-lbf -c "$SWEEP_ROOT" "exec $SWEEP_COMMAND")"
fi
tmux set-option -w -t "$SWEEP_TARGET" remain-on-exit on
printf 'Started: %s\nConsole log: %s\nAttach: tmux attach -t %q\n' \
    "$SWEEP_TARGET" "$SWEEP_LOG" "$SWEEP_TARGET"
