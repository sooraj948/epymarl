"""Export a completed LBF comparison, including one figure for all seed pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment_paths import resolve_result_path
from plot_shared_suite import metric_series, write_csv


def plot_experiment(stage, cohorts, output, limit=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    limit = stage["budget_steps"] if limit is None else limit
    seeds = sorted(int(seed) for seed in next(iter(cohorts.values())))
    if not seeds:
        raise ValueError("A comparison requires at least one matched seed")
    runs, sources = {}, []
    for method, paths in cohorts.items():
        if sorted(int(s) for s in paths) != seeds:
            raise ValueError("Methods must use the same training seeds")
        for seed in seeds:
            folder = resolve_result_path(paths.get(seed, paths.get(str(seed))))
            config = json.loads((folder / "config.json").read_text())
            if json.loads((folder / "run.json").read_text())["status"] != "COMPLETED":
                raise ValueError(f"Incomplete run: {folder}")
            if config["seed"] != seed or config["env_args"]["key"] != stage["environment"]:
                raise ValueError(f"Wrong task or seed: {folder}")
            if config["t_max"] < limit:
                raise ValueError(f"Run budget is shorter than the comparison: {folder}")
            metrics_path = folder / "metrics.json"
            runs[method, seed] = {"config": config, "metrics": json.loads(metrics_path.read_text())}
            sources.append({"method": method, "seed": seed, "folder": str(folder),
                            "label": config["label"], "metrics_sha256": hashlib.sha256(metrics_path.read_bytes()).hexdigest()})
    ignored = {"learner", "maca", "name", "label", "local_results_path", "t_max",
               "test_nepisode", "test_interval", "log_interval", "runner_log_interval",
               "learner_log_interval", "save_model", "save_model_interval", "checkpoint_retention",
               "use_cuda"}  # device and checkpoint bookkeeping do not define the algorithm
    for seed in seeds:
        reference = {k: v for k, v in runs["mappo", seed]["config"].items() if k not in ignored}
        for method in cohorts:
            candidate = {k: v for k, v in runs[method, seed]["config"].items() if k not in ignored}
            if reference != candidate:
                raise ValueError(f"Algorithm/environment mismatch for {method}, seed {seed}")
    labels = {"mappo": "Vanilla MAPPO", "maca": "MACA β=0.1 · Zero-return shaping",
              "maca_zero": "MACA β=0.1 · Zero-return shaping",
              "maca_nonperfect": "MACA β=0.1 · Shape R < 1"}
    colors = {"mappo": "#2563eb", "maca": "#d97706", "maca_zero": "#d97706", "maca_nonperfect": "#15803d"}
    labels.update(stage.get("plot_labels", {}))
    colors.update(stage.get("plot_colors", {}))
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    seed_fig, seed_axes = plt.subplots(2, len(seeds), figsize=(4.5 * len(seeds), 8),
                                      sharex=True, sharey=True, squeeze=False)
    support, summaries, aggregated, raw = {}, [], [], []
    for row, (metric, title) in enumerate((("return_mean", "Training return"), ("test_return_mean", "Evaluation return"))):
        series = {key: metric_series(run["metrics"], metric) for key, run in runs.items()}
        start = max(steps[0] for steps, _ in series.values())
        stop = min(float(limit), min(steps[-1] for steps, _ in series.values()))
        if stop <= start:
            raise ValueError(f"No common observed support for {metric}")
        grid = np.linspace(start, stop, 401)
        support[metric] = [float(start), float(stop)]
        ax = axes[row]
        for method in cohorts:
            values = []
            for col, seed in enumerate(seeds):
                steps, scores = series[method, seed]
                keep = steps <= limit
                values.append(np.interp(grid, steps, scores))
                ax.plot(steps[keep] / 1e6, scores[keep], color=colors[method], alpha=.12, lw=.7)
                seed_axes[row, col].plot(steps[keep] / 1e6, scores[keep], color=colors[method], lw=1.7, label=labels[method])
                raw.extend({"method": method, "seed": seed, "metric": metric, "step": x, "value": y}
                           for x, y in zip(steps[keep], scores[keep]))
            values = np.stack(values)
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
            ax.plot(grid / 1e6, mean, color=colors[method], label=labels[method], lw=2.3)
            ax.fill_between(grid / 1e6, mean - std, mean + std, color=colors[method], alpha=.14, lw=0)
            summaries.append({"method": method, "metric": metric, "last_common_step": stop,
                              "mean": mean[-1], "sample_sd": std[-1], "n_seeds": len(seeds)})
            aggregated.extend({"method": method, "metric": metric, "step": x, "mean": y,
                               "sample_sd": sd, "n_seeds": len(seeds)} for x, y, sd in zip(grid, mean, std))
        ax.set(title=title, xlabel="Environment steps (millions)", ylabel="Summed environment return")
        for col, seed in enumerate(seeds):
            seed_axes[row, col].set_title(f"Seed {seed} · {title}", fontsize=11)
            if row == 1:
                seed_axes[row, col].set_xlabel("Environment steps (millions)")
            if col == 0:
                seed_axes[row, col].set_ylabel("Summed environment return")
    for ax in [*axes, *seed_axes.flat]:
        ax.set_xlim(0, limit / 1e6)
        ax.set_ylim(-.025, 1.025)
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    title = stage.get("plot_title", f"Experiment {stage['number']} · LBF {stage['task'].replace('_', ' · ')}")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    for current, per_seed in ((fig, False), (seed_fig, True)):
        current.suptitle(title + (" — Per-seed comparison" if per_seed else " — MAPPO vs MACA"), fontsize=16, y=.98)
        current.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.5, .93),
                       ncol=min(3, len(cohorts)), frameon=False, fontsize=10)
        detail = ("Each column is one matched seed · Original logged points" if per_seed else
                  f"Mean ±1 sample SD across {len(seeds)} seeds · Faint lines: individual seeds")
        note = stage.get("plot_note", "Level-aware MACA")
        current.text(.5, .025, detail + f" · No smoothing\n{note} · Raw environment returns · Display capped at {limit / 1e6:g}M steps; no extrapolation",
                     ha="center", fontsize=9, color="#475569")
        current.tight_layout(rect=(0, .09, 1, .85 if per_seed else .82))
        stem = "comparison_per_seed" if per_seed else "comparison"
        for suffix in ("png", "pdf"):
            current.savefig(plots / f"{stem}.{suffix}", dpi=180, facecolor="white")
        plt.close(current)
    for suffix, rows in (("raw", raw), ("mean_std", aggregated), ("summary", summaries)):
        write_csv(plots / f"comparison_{suffix}.csv", rows)
    (plots / "comparison_metadata.json").write_text(json.dumps({
        "experiment": stage["number"], "environment": stage["environment"], "seeds": seeds,
        "display_limit_steps": limit, "support": support, "sources": sources,
        "aggregation": ("mean and sample SD across seeds, ddof=1; no per-seed aggregation"
                        if len(seeds) > 1 else "one seed; no uncertainty estimate"),
        "alignment": "401 common-support points; linear interpolation; no extrapolation",
        "smoothing": "none", "summary": summaries}, indent=2) + "\n")
    print(f"Experiment {stage['number']} comparison: {plots / 'comparison.png'}", flush=True)
    return plots / "comparison.png"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="A stage's comparison_sources.json")
    args = parser.parse_args()
    source = resolve_result_path(args.sources)
    plan = json.loads(source.read_text())
    plot_experiment(plan["stage"], plan["cohorts"], source.parent, plan["limit"])


if __name__ == "__main__":
    main()
