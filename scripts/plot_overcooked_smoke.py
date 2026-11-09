"""Summarize the two fixed Overcooked integration smoke runs."""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_paths import create_run_directory

rows = []
fig, ax = plt.subplots()
for algorithm in ("qmix", "mappo"):
    path = ROOT / "results" / "sacred" / algorithm / "cramped_room" / "1"
    metrics = json.loads((path / "metrics.json").read_text())
    series = metrics["return_mean"]
    steps, values = series["steps"], series["values"]
    auc = sum((steps[i] - steps[i-1]) * (values[i] + values[i-1]) / 2
              for i in range(1, len(steps)))
    rows.append((algorithm, len(steps), steps[-1], values[-1], auc, str(path.relative_to(ROOT))))
    ax.plot(steps, values, marker="o", label=algorithm)
ax.set(xlabel="Environment steps", ylabel="Mean training return", title="Overcooked cramped_room smoke runs")
ax.legend()
out = create_run_directory(ROOT / "results" / "overcooked_smoke",
                           "cramped_room__qmix+mappo__reward-norm__16steps__2seeds")
with (out / "auc_comparison.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("algorithm", "points", "last_step", "last_return", "trapezoid_auc", "sacred_path"))
    writer.writerows(rows)
fig.savefig(out / "return_plot.png", dpi=130)
print(out)
