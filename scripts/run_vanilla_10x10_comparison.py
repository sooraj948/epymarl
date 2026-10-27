"""Train four 2M-step vanilla 10x10 3p2f seeds, then plot against existing MACA."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path, suite_labels
from run_comparison import Job, ROOT, print_resources, resources, run_pool

ENVIRONMENT = "lbforaging:Foraging-10x10-3p-2f-v3"
SEEDS = (1587, 2398, 2875, 3370)
DEFAULT_MACA_SUITE = ROOT / (
    "results/level_suite/levels__lbf2tasks__maca_levels_beta_0p1_8x8_3p2f+"
    "maca_levels_beta_0p1_10x10_3p2f__reward-norm__20261027T161615Z_3u9jwu1b"
)


def jobs_for(output, smoke=False):
    output = Path(output)
    steps = 6000 if smoke else 2_000_000
    jobs = []
    for seed in SEEDS:
        settings = {
            "seed": seed, "env_args.key": ENVIRONMENT, "env_args.time_limit": 50,
            "common_reward": True, "reward_scalarisation": "sum", "t_max": steps,
            "use_cuda": False, "test_nepisode": 10 if smoke else 100,
            "test_interval": 1000 if smoke else 50000,
            "log_interval": 1000 if smoke else 10000,
            "runner_log_interval": 1000 if smoke else 10000,
            "learner_log_interval": 1000 if smoke else 10000,
            "save_model": not smoke, "save_model_interval": 100000,
            "label": output.name, "name": f"mappo_{output.name}",
            "local_results_path": str(output),
        }
        command = [sys.executable, "-u", str(ROOT / "src/main.py"),
                   "--config=mappo", "--env-config=gymma", "with"]
        command += [f"{key}={value}" for key, value in settings.items()]
        jobs.append(Job("mappo", seed, command, steps))
    return jobs


def load_cohort(algorithm, labels):
    runs = {}
    for path in (ROOT / "results/sacred" / algorithm / ENVIRONMENT).glob("*/config.json"):
        config = json.loads(path.read_text())
        if config.get("label") not in labels:
            continue
        seed = config["seed"]
        if seed not in SEEDS or seed in runs:
            raise ValueError(f"Unexpected or duplicate run: {path}")
        if json.loads(path.with_name("run.json").read_text())["status"] != "COMPLETED":
            raise ValueError(f"Run is not completed: {path}")
        if algorithm == "maca_mappo" and config["maca"]["beta"] != 0.1:
            raise ValueError(f"Expected MACA beta 0.1: {path}")
        runs[seed] = {"folder": path.parent, "config": config,
                      "metrics": json.loads(path.with_name("metrics.json").read_text())}
    if set(runs) != set(SEEDS):
        raise ValueError(f"Missing {algorithm} seeds: {set(SEEDS) - set(runs)}")
    return runs


def aligned_comparison(runs, metric, limit):
    import numpy as np
    from plot_shared_suite import metric_series
    series = {key: metric_series(run["metrics"], metric) for key, run in runs.items()}
    start = max(x[0] for x, _ in series.values())
    stop = min(float(limit), min(x[-1] for x, _ in series.values()))
    if stop <= start:
        raise ValueError(f"No shared observed support for {metric}")
    grid = np.linspace(start, stop, 401)
    # Interpolation stays inside original observed support. No curve/grid is
    # evaluated after the baseline budget, even though MACA has a longer run.
    values = {key: np.interp(grid, *data) for key, data in series.items()}
    return grid, values, series


def plot_comparison(output, maca_suite, limit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from plot_shared_suite import write_csv

    baseline = load_cohort("mappo", suite_labels(output))
    maca = load_cohort("maca_mappo", suite_labels(maca_suite))
    ignored = {"learner", "maca", "name", "label", "local_results_path", "t_max",
               "test_nepisode", "test_interval", "log_interval", "runner_log_interval",
               "learner_log_interval", "save_model"}
    for seed in SEEDS:
        left = {k: v for k, v in baseline[seed]["config"].items() if k not in ignored}
        right = {k: v for k, v in maca[seed]["config"].items() if k not in ignored}
        if left != right:
            raise ValueError(f"Baseline/MACA algorithm or environment settings differ, seed {seed}")
        if baseline[seed]["config"]["t_max"] != limit or maca[seed]["config"]["t_max"] < limit:
            raise ValueError("Unexpected training budgets")
    runs = {("mappo", s): r for s, r in baseline.items()}
    runs.update({("maca", s): r for s, r in maca.items()})
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    summaries, aggregate, raw, support = [], [], [], {}
    for ax, metric, title in zip(axes, ("return_mean", "test_return_mean"),
                                ("Training return", "Evaluation return")):
        grid, values, series = aligned_comparison(runs, metric, limit)
        support[metric] = [float(grid[0]), float(grid[-1])]
        for method, label, color in [("mappo", "Vanilla MAPPO", "#2563eb"),
                                      ("maca", "MACA β=0.1 · Agent + food levels", "#d97706")]:
            for seed in SEEDS:
                steps, scores = series[method, seed]
                keep = steps <= limit
                ax.plot(steps[keep] / 1e6, scores[keep], color=color, alpha=.15, lw=.8)
                raw.extend({"method": method, "seed": seed, "metric": metric, "step": x, "value": y}
                           for x, y in zip(steps[keep], scores[keep]))
            group = np.stack([values[method, seed] for seed in SEEDS])
            mean, std = group.mean(axis=0), group.std(axis=0, ddof=1)
            ax.fill_between(grid / 1e6, mean - std, mean + std, color=color, alpha=.15, lw=0)
            ax.plot(grid / 1e6, mean, color=color, label=label, lw=2.6)
            summaries.append({"method": method, "metric": metric, "last_common_step": grid[-1],
                              "mean": mean[-1], "sample_sd": std[-1], "n_seeds": 4})
            aggregate.extend({"method": method, "metric": metric, "step": x,
                              "mean": y, "sample_sd": s, "n_seeds": 4}
                             for x, y, s in zip(grid, mean, std))
        ax.set(title=title, xlabel="Training environment steps (millions)",
               ylabel="Summed environment return", xlim=(0, limit / 1e6), ylim=(-.025, 1.025))
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("LBF 10×10 · 3 agents · 2 foods — MAPPO vs MACA", fontsize=17, y=.985)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .925), ncol=2, frameon=False)
    fig.text(.5, .02, "Mean ±1 sample SD across 4 matched seeds · Faint lines: individual seeds · No smoothing\n"
             f"Raw environment returns · MACA truncated to {limit / 1e6:g}M steps · Shared observed support; no extrapolation",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .105, 1, .83))
    stem = "10x10_3p2f_vanilla_vs_maca_truncated"
    for suffix in ("png", "pdf"):
        fig.savefig(plots / f"{stem}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)
    for suffix, rows in [("summary", summaries), ("mean_std", aggregate), ("raw", raw)]:
        write_csv(plots / f"{stem}_{suffix}.csv", rows)
    metadata = {"environment": ENVIRONMENT, "seeds": SEEDS, "baseline_suite": str(output),
                "maca_suite": str(maca_suite), "display_limit_steps": limit, "support": support,
                "band": "sample standard deviation across seeds, ddof=1", "smoothing": "none",
                "alignment": "401 points within shared observed support, capped at baseline budget",
                "summary": summaries, "sources": [{"method": method, "seed": seed,
                    "folder": str(run["folder"]), "label": run["config"]["label"],
                    "metrics_sha256": hashlib.sha256((run["folder"] / "metrics.json").read_bytes()).hexdigest()}
                    for (method, seed), run in runs.items()]}
    (plots / f"{stem}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Comparison plot: {plots / (stem + '.png')}", flush=True)
    return plots / (stem + ".png")


def train_and_plot(jobs, output, maca_suite):
    state_path = output / "comparison_status.json"
    def record(status, **extra):
        state_path.write_text(json.dumps({"status": status, **extra}, indent=2) + "\n")
    try:
        record("training")
        run_pool(jobs, output, 4)
        record("plotting")
        plot = plot_comparison(output, maca_suite, jobs[0].budget_steps)
        record("completed", plot=str(plot))
    except BaseException as error:
        record("cancelled" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--maca-suite", type=Path, default=DEFAULT_MACA_SUITE)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--suite", type=Path)
    args = parser.parse_args(argv)
    if args.tmux and (args.dry_run or args.plot_only):
        parser.error("Use --tmux separately from --dry-run/--plot-only")
    if bool(args.suite) != args.plot_only:
        parser.error("Use --suite together with --plot-only")
    maca_suite = resolve_result_path(args.maca_suite)
    load_cohort("maca_mappo", suite_labels(maca_suite))  # Validate existing completed source before training.
    parent = ROOT / "results/vanilla_comparison"
    if args.tmux:
        subprocess.run(["tmux", "has-session", "-t", "=epymarl-maca"], check=True)
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fd, log = tempfile.mkstemp(prefix=f"launch_{stamp}_", suffix=".log", dir=parent)
        os.close(fd)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--maca-suite", str(maca_suite)]
        if args.smoke:
            command.append("--smoke")
        window = subprocess.check_output(["tmux", "new-window", "-d", "-P", "-F", "#{window_id}",
            "-t", "epymarl-maca:", "-n", "vanilla-10x10-2m", "-c", str(ROOT),
            f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1"], text=True).strip()
        print(f"Started epymarl-maca window {window}; console log: {log}", flush=True)
        return 0
    if args.plot_only:
        output = resolve_result_path(args.suite)
        jobs = json.loads((output / "commands.json").read_text())
        plot_comparison(output, maca_suite, jobs[0]["budget_steps"])
        return 0
    preview = jobs_for(parent / "preview", args.smoke)
    output = create_run_directory(parent, describe_jobs(preview, ["10x10_3p2f"]), args.dry_run)
    jobs = jobs_for(output, args.smoke)
    print(f"Suite output: {output}", flush=True)
    print("Four vanilla seeds in parallel; comparison plots generated automatically after all complete.", flush=True)
    if args.dry_run:
        for job in jobs:
            print(shlex.join(job.command), flush=True)
        print(f"Then plot against {maca_suite}, capped at {jobs[0].budget_steps} steps.", flush=True)
        return 0
    (output / "commands.json").write_text(json.dumps([vars(job) for job in jobs], indent=2) + "\n")
    (output / "comparison_inputs.json").write_text(json.dumps({"maca_suite": str(maca_suite),
        "display_limit_steps": jobs[0].budget_steps, "seeds": SEEDS}, indent=2) + "\n")
    print_resources(resources(), 4, 10)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    def cancel(signum, frame):
        raise KeyboardInterrupt
    for sig in previous:
        signal.signal(sig, cancel)
    try:
        train_and_plot(jobs, output, maca_suite)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
