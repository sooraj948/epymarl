#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname -- "$SCRIPT_DIR")"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$REPO_DIR/.cache/matplotlib}"
exec "$REPO_DIR/.venv-smac/bin/python" "$SCRIPT_DIR/run_overcooked_comparison.py" "$@"
