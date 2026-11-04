"""Factual-score and shuffled-CF ablations with the cumulative-value score (mean of cumulative reward + V).

The control is the 15x15 4p3f splice cohort at beta .05, ramp .35 (best of the 7 complete
cumulative-value cohorts; see scripts/manifests/credit_signal_controls_cumulative_v.json).
Vanilla MAPPO and the CF-credit control are reused from their completed runs; only the
shuffled-CF arm (control beta) and the common factual-score arm (RMS-matched beta, computed
offline from the control's ledgers) are trained. Plots and AUC tables are written at the end.

    ../.TPCA/bin/python scripts/run_cumulative_v_signal_ablations.py --tmux
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_credit_signal_ablations import ROOT, main  # noqa: E402

MANIFEST = ROOT / "scripts/manifests/credit_signal_controls_cumulative_v.json"

if __name__ == "__main__":
    main(["--manifest", str(MANIFEST), *sys.argv[1:]])
