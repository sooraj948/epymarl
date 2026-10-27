"""Plot completed QMIX/MACA cohorts with four-seed means and sample SD bands."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_shared_suite import Run, ROOT, METRICS, TITLES, align_metric, metric_series, write_csv
from experiment_paths import resolve_result_path, suite_labels


METHODS = ("qmix", "individual_aux", "team_sum")
LABELS = {"qmix": "QMIX", "individual_aux": "QMIX + MACA (individual)",
          "team_sum": "QMIX + MACA (summed)"}
COLORS = {"qmix": "#2563eb", "individual_aux": "#d97706", "team_sum": "#0d9488"}
SEEDS = {1587, 2398, 2875, 3370}


def discover_runs(suite, sacred):
    suite = resolve_result_path(suite)
    labels = suite_labels(suite)
    stages = json.loads((suite / "commands.json").read_text())
    expected, lookup, budgets = {}, {}, {}
    for stage in stages:
        task = stage["task"]
        summary = json.loads((suite / task / "summary.json").read_text())
        planned = {(job["method"], int(job["seed"])) for job in stage["jobs"]}
        completed = {(job["method"], int(job["seed"])) for job in summary["completed_jobs"]}
        if (summary["status"] != "completed" or planned != completed
                or any(job["exit_code"] != 0 for job in summary["completed_jobs"])):
            raise ValueError(f"Task is incomplete or contains failed jobs: {task}")
        task_budgets = {job["budget_steps"] for job in stage["jobs"]}
        if len(task_budgets) != 1:
            raise ValueError(f"Different budgets within task: {task}")
        budgets[task] = task_budgets.pop()
        for job in stage["jobs"]:
            key = (task, job["method"], int(job["seed"]))
            settings = dict(arg.split("=", 1) for arg in job["command"] if "=" in arg)
            if key in expected or job["method"] not in METHODS:
                raise ValueError(f"Duplicate or unknown planned run: {key}")
            expected[key] = settings
            lookup[(stage["environment"], settings["name"], int(job["seed"]))] = key
    found = {}
    for path in sacred.glob("*/*/*/config.json"):
        config = json.loads(path.read_text())
        if config.get("label") not in labels:
            continue
        key = lookup.get((config["env_args"]["key"], config["name"], int(config["seed"])))
        if key is None or key in found:
            raise ValueError(f"Unexpected or duplicate cohort run: {path.parent}")
        if json.loads(path.with_name("run.json").read_text())["status"] != "COMPLETED":
            raise ValueError(f"Sacred run is incomplete: {path.parent}")
        task, method, seed = key
        if method != "qmix":
            if (config["maca"]["mode"] != method or config["maca"]["injection"] != "uniform"
                    or float(config["maca"]["beta"]) != .1):
                raise ValueError(f"Expected uniform MACA beta 0.1: {path.parent}")
        found[key] = Run(task, method, seed, path.parent, config,
                         json.loads(path.with_name("metrics.json").read_text()))
    if set(found) != set(expected):
        raise ValueError(f"Missing cohort runs: {sorted(set(expected) - set(found))}")
    for task in budgets:
        for method in METHODS:
            seeds = {run.seed for run in found.values() if run.task == task and run.method == method}
            if seeds != SEEDS:
                raise ValueError(f"Expected four prescribed seeds for {task}/{method}: {seeds}")
    order = list(budgets)
    return sorted(found.values(), key=lambda r: (order.index(r.task), METHODS.index(r.method), r.seed)), budgets


def draw_panel(ax, grid, groups, budget, metric, title):
    for method in METHODS:
        stats = groups[method]
        mean, std = stats["mean"], stats["std"]
        ax.fill_between(grid / 1e6, mean - std, mean + std,
                        color=COLORS[method], alpha=.14, linewidth=0)
        ax.plot(grid / 1e6, mean, color=COLORS[method], linewidth=2.2, label=LABELS[method])
    ax.set(xlim=(0, budget / 1e6), ylim=(-.035, 1.035), title=title,
           xlabel="Training environment steps (millions)", ylabel=METRICS[metric])
    ax.grid(alpha=.2, linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def save_figure(fig, output, stem, title):
    handles = [Line2D([0], [0], color=COLORS[m], lw=2.2, label=LABELS[m]) for m in METHODS]
    fig.suptitle(title, fontsize=16, y=.99)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .95),
               ncol=3, frameon=False, fontsize=10)
    fig.text(.5, .015,
             "Mean ±1 sample SD across 4 seeds · Raw environment returns · No smoothing\n"
             "MACA: uniform injection, β=0.1 · Curves aligned within shared observed time support",
             ha="center", va="bottom", fontsize=8.5, color="#475569")
    fig.tight_layout(rect=(0, .085, 1, .88))
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "results/qmix_suite/20261026T215504Z_hgzxw55j")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    suite = resolve_result_path(args.suite)
    output = args.output.resolve() if args.output else suite / "plots"
    runs, budgets = discover_runs(suite, ROOT / "results/sacred")
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": "#334155", "text.color": "#0f172a", "pdf.fonttype": 42})
    index, raw, aggregated, summaries, sources = [], [], [], [], []
    for run in runs:
        index.append({"task": run.task, "method": run.method, "seed": run.seed,
                      "sacred_folder": str(run.folder), "status": "COMPLETED"})
        sources.append({"folder": str(run.folder), **{
            name + "_sha256": sha256((run.folder / name).read_bytes()).hexdigest()
            for name in ("config.json", "metrics.json", "run.json")}})
        for metric in METRICS:
            steps, values = metric_series(run.metrics, metric)
            raw.extend({"task": run.task, "method": run.method, "seed": run.seed,
                        "metric": metric, "step": int(step), "value": float(value)}
                       for step, value in zip(steps, values))
    aligned = {}
    for task in budgets:
        selected = [run for run in runs if run.task == task]
        for metric in METRICS:
            grid, groups = align_metric(selected, metric, methods=METHODS)
            aligned[task, metric] = grid, groups
            for method, stats in groups.items():
                aggregated.extend({"task": task, "method": method, "metric": metric,
                                   "step": float(step), "mean": float(mean),
                                   "sample_std": float(std), "n_seeds": stats["n"]}
                                  for step, mean, std in zip(grid, stats["mean"], stats["std"]))
                summaries.append({"task": task, "method": method, "metric": metric,
                                  "last_common_step": float(grid[-1]), "mean": float(stats["mean"][-1]),
                                  "sample_std": float(stats["std"][-1]), "n_seeds": stats["n"]})
    fig, axes = plt.subplots(2, len(budgets), figsize=(14, 8.5), squeeze=False)
    for col, task in enumerate(budgets):
        for row, metric in enumerate(METRICS):
            draw_panel(axes[row, col], *aligned[task, metric], budgets[task], metric,
                       TITLES[task].replace("\n", " — ") if row == 0 else "")
    save_figure(fig, output, "qmix_maca_learning_curves", "QMIX and MACA — LBF learning curves")
    for task in budgets:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
        for ax, metric in zip(axes, METRICS):
            draw_panel(ax, *aligned[task, metric], budgets[task], metric, METRICS[metric])
        save_figure(fig, output, task + "_returns", TITLES[task].replace("\n", " — "))
    for filename, rows in (("runs.csv", index), ("returns_raw.csv", raw),
                           ("returns_mean_std.csv", aggregated), ("final_common_returns.csv", summaries)):
        write_csv(output / filename, rows)
    metadata = {
        "suite": str(suite), "run_count": len(runs), "seeds": sorted(SEEDS),
        "methods": LABELS, "budgets": budgets, "maca_beta": .1, "injection": "uniform",
        "band": "mean +/- 1 sample standard deviation across seeds, ddof=1; not a confidence interval",
        "alignment": "401 linearly interpolated points per task/metric on common observed support; no extrapolation",
        "smoothing": "none", "reward_units": "raw summed environment reward, excludes intrinsic credit",
        "evaluation": "greedy epsilon-greedy selector, evaluation_epsilon=0.0",
        "sources": sources,
    }
    (output / "plot_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Plotted {len(runs)} completed runs. Output: {output}")
    for row in summaries:
        if row["metric"] == "test_return_mean":
            print(f"{row['task']} | {LABELS[row['method']]} | {row['mean']:.4f} ± {row['sample_std']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
