"""Plot Overcooked MACA integration runs from their credit ledgers."""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_paths import create_run_directory, open_ledger

fig, axes = plt.subplots(2, 1, sharex=False, figsize=(7, 6))
rows = []
for seed, budget in ((21, 16), (22, 416)):
    paths = list((ROOT / "results/maca").glob(f"maca_mappo_seed{seed}_cramped_room_*/credit_episodes.jsonl*"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one MACA credit ledger for seed {seed}: {paths}")
    with open_ledger(paths[0]) as stream:
        ledger = [json.loads(line) for line in stream]
    x = np.arange(1, len(ledger) + 1)
    returns = np.array([row["env_return"] for row in ledger], dtype=float)
    credit = np.array([np.mean(np.abs(row["applied_credit"])) for row in ledger], dtype=float)
    mean_return = np.cumsum(returns) / x
    axes[0].plot(x, mean_return, label=f"seed {seed}, {budget} steps")
    axes[1].plot(x, credit, label=f"seed {seed}, {budget} steps")
    rows.append((seed, budget, len(ledger), sum(row["scored"] for row in ledger),
                 int(max(row["fit_version"] for row in ledger)),
                 float(np.trapezoid(mean_return, x)), float(np.trapezoid(credit, x)),
                 str(paths[0].relative_to(ROOT))))
axes[0].set(ylabel="Cumulative mean return")
axes[1].set(xlabel="Completed episode", ylabel="Mean absolute applied credit")
for ax in axes:
    ax.legend()
fig.tight_layout()
out = create_run_directory(ROOT / "results/overcooked_maca",
                           "cramped_room__maca-mappo__reward-norm__16-416steps__2seeds")
with (out / "auc_comparison.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(("seed", "budget_steps", "episodes", "scored_episodes", "mixer_fits",
                     "mean_return_auc", "absolute_credit_auc", "ledger_path"))
    writer.writerows(rows)
fig.savefig(out / "training_plot.png", dpi=130)
print(out)
