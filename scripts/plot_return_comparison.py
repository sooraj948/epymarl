"""Plot a completed single-task suite without changing its recorded labels."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment_paths import ROOT, resolve_result_path, settings_for
from plot_shared_suite import metric_series, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    args = parser.parse_args()
    suite = resolve_result_path(args.suite)
    stages = json.loads((suite / "commands.json").read_text())
    if len(stages) != 1 or "jobs" not in stages[0]:
        raise ValueError("Select a single-task suite")
    stage = stages[0]
    planned = {(settings_for(job)["name"], job["seed"]): job for job in stage["jobs"]}
    labels = {settings_for(job)["label"] for job in stage["jobs"]}
    found = {}
    for path in (ROOT / "results/sacred").glob("*/*/*/config.json"):
        config = json.loads(path.read_text())
        if config.get("label") not in labels:
            continue
        key = config["name"], config["seed"]
        if key not in planned or key in found:
            raise ValueError(f"Unexpected or duplicate run: {path}")
        if json.loads(path.with_name("run.json").read_text())["status"] != "COMPLETED":
            raise ValueError(f"Incomplete run: {path}")
        found[key] = {"method": planned[key]["method"], "seed": config["seed"],
                      "config": config, "folder": str(path.parent),
                      "metrics": json.loads(path.with_name("metrics.json").read_text())}
    if set(found) != set(planned):
        raise ValueError(f"Missing runs: {set(planned) - set(found)}")
    methods = list(dict.fromkeys(job["method"] for job in stage["jobs"]))
    seed_counts = {len({run["seed"] for run in found.values() if run["method"] == method}) for method in methods}
    if len(seed_counts) != 1 or min(seed_counts) < 2:
        raise ValueError("Mean/SD comparisons require at least two seeds and equal seed counts across methods")
    output = suite / "plots"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.3))
    colors = dict(zip(methods, ["#2563eb", "#d97706", "#15803d", "#9333ea"]))
    summaries, aggregated = [], []
    budgets = {job["budget_steps"] for job in stage["jobs"]}
    for ax, metric, title in zip(axes, ["return_mean", "test_return_mean"], ["Training return", "Evaluation return"]):
        series = {key: metric_series(run["metrics"], metric) for key, run in found.items()}
        start = max(steps[0] for steps, _ in series.values())
        stop = min(steps[-1] for steps, _ in series.values())
        if stop <= start:
            raise ValueError(f"No shared observed support for {metric}")
        grid = np.linspace(start, stop, 401)
        for method in methods:
            selected = [key for key, run in found.items() if run["method"] == method]
            values = np.stack([np.interp(grid, *series[key]) for key in selected])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            config = found[selected[0]]["config"]
            label = ("Vanilla MAPPO" if method.startswith("mappo") else
                     f"MACA β={float(config['maca']['beta']):g}" if method.startswith("maca") else method)
            ax.plot(grid / 1e6, mean, label=label, color=colors[method], lw=2)
            ax.fill_between(grid / 1e6, mean-std, mean+std, color=colors[method], alpha=.16, lw=0)
            summaries.append({"method": method, "metric": metric, "last_common_step": stop,
                              "mean": mean[-1], "sample_std": std[-1], "n_seeds": len(selected)})
            aggregated.extend({"method": method, "metric": metric, "step": step,
                               "mean": average, "sample_std": deviation, "n_seeds": len(selected)}
                              for step, average, deviation in zip(grid, mean, std))
        ax.set(title=title, xlabel="Training environment steps (millions)",
               ylabel="Summed environment return", xlim=(0, max(budgets)/1e6), ylim=(-.025, 1.025))
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    no_norm = all(run["config"]["standardise_rewards"] is False for run in found.values())
    mode = "Reward standardization disabled" if no_norm else "Reward standardization enabled"
    fig.suptitle(f"LBF {stage['task'].replace('_', ' · ')} — {mode}", fontsize=15, y=.98)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .92), ncol=len(methods), frameon=False)
    count = next(iter(seed_counts))
    shared_recurrent = all(run["config"].get("use_rnn") and run["config"].get("mac") == "basic_mac" for run in found.values())
    architecture = " · Shared recurrent networks" if shared_recurrent else ""
    fig.text(.5, .025, f"Mean ±1 sample SD across {count} seeds{architecture} · No smoothing\n"
             "Raw environment returns · Time alignment within shared observed support; no extrapolation",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .12, 1, .83))
    stem = "mappo_vs_maca_no_reward_standardization" if no_norm else "mappo_vs_maca"
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)
    write_csv(output / f"{stem}_summary.csv", summaries)
    write_csv(output / f"{stem}_mean_std.csv", aggregated)
    (output / f"{stem}_metadata.json").write_text(json.dumps({
        "suite": str(suite), "run_count": len(found), "methods": methods,
        "sources": [{k: v for k, v in run.items() if k not in {"metrics", "config"}} for run in found.values()],
        "band": "sample standard deviation across training seeds (ddof=1)",
        "alignment": "401 uniform points within common support; no extrapolation", "smoothing": "none",
    }, indent=2) + "\n")
    print(output / f"{stem}.png")
    for row in summaries:
        if row["metric"] == "test_return_mean":
            print(f"{row['method']}: {row['mean']:.4f} ± {row['sample_std']:.4f}")


if __name__ == "__main__":
    main()
