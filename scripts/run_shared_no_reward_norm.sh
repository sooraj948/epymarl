#!/usr/bin/env bash
# Shared recurrent MAPPO and MACA beta=0.1, changing only reward standardization.
set -euo pipefail
ABLATION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ABLATION_ROOT/scripts/run_shared_suite.sh" \
    --tasks 8x8_2p2f_coop --methods mappo maca --betas 0.1 \
    --t-max 1000000 --no-reward-standardization --max-parallel 4 "$@"
