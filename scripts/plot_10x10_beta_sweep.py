"""Make one training/evaluation figure for seven MACA betas and vanilla MAPPO."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_shared_suite import metric_series
from experiment_paths import resolve_result_path


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT = "lbforaging:Foraging-10x10-3p-3f-v3"
SEEDS = (1587, 2398, 2875, 3370)
BETAS = (0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18)
SOURCES = {
    "20261025T224414Z_wwvf5p9f": (None,),
    "20261026T142720Z_d79nn6d3": (0.08, 0.10, 0.15),
    "20261027T032119Z_wvu5_ho5": (0.02, 0.05, 0.12, 0.18),
}
ORDER = (None, *BETAS)
LABELS = {None: "Vanilla MAPPO", **{beta: f"MACA β={beta:.2f}" for beta in BETAS}}
COLORS = dict(zip(ORDER, (
    "#172033", "#2563eb", "#d97706", "#16a34a", "#dc2626",
    "#9333ea", "#0891b2", "#be185d",
)))
METRICS = {"return_mean": "Training return", "test_return_mean": "Evaluation return"}


def load_runs():
    runs = {}
    for algorithm in ("mappo", "maca_mappo"):
        parent = ROOT / "results/sacred" / algorithm / ENVIRONMENT
        for config_path in parent.glob("*/config.json"):
            config = json.loads(config_path.read_text())
            source = config.get("label")
            if source not in SOURCES:
                continue
            beta = None if algorithm == "mappo" else float(config["maca"]["beta"])
            if beta not in SOURCES[source]:
                continue
            seed = int(config["seed"])
            key = beta, seed
            if key in runs:
                raise ValueError(f"Duplicate run: {key}")
            folder = config_path.parent
            status = json.loads((folder / "run.json").read_text())["status"]
            if status != "COMPLETED" or config["t_max"] != 4_000_000:
                raise ValueError(f"Expected a completed 4M-step run: {folder}")
            if config.get("maca", {}).get("reward_standardization", "environment") != "environment":
                raise ValueError(f"Unexpected reward standardization: {folder}")
            runs[key] = {
                "folder": folder, "config": config,
                "metrics": json.loads((folder / "metrics.json").read_text()),
            }
    expected = {(beta, seed) for beta in ORDER for seed in SEEDS}
    if set(runs) != expected:
        raise ValueError(f"Run selection mismatch; missing={expected - set(runs)}, extra={set(runs) - expected}")
    # Compare the policy/critic settings across the older and newer suites.
    ignored = {"name", "label", "seed", "local_results_path", "unique_token", "maca", "learner"}
    reference = None
    for run in runs.values():
        config = {key: value for key, value in run["config"].items() if key not in ignored}
        config["env_args"] = {key: value for key, value in config["env_args"].items() if key != "seed"}
        if reference is not None and config != reference:
            raise ValueError(f"Mismatched algorithm/environment settings: {run['folder']}")
        reference = config
    return runs


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=(
        ROOT / "results/shared_suite/20261027T032119Z_wvu5_ho5/plots"
    ))
    args = parser.parse_args()
    runs = load_runs()
    output = resolve_result_path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": "#334155", "text.color": "#0f172a",
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.6))
    aggregated, summaries, support = [], [], {}
    for ax, (metric, title) in zip(axes, METRICS.items()):
        series = {key: metric_series(run["metrics"], metric) for key, run in runs.items()}
        start = max(steps[0] for steps, _ in series.values())
        stop = min(steps[-1] for steps, _ in series.values())
        if stop <= start:
            raise ValueError(f"No shared observed time support for {metric}")
        grid = np.linspace(start, stop, 401)
        support[metric] = [float(start), float(stop)]
        for beta in ORDER:
            values = np.stack([np.interp(grid, *series[beta, seed]) for seed in SEEDS])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            color = COLORS[beta]
            ax.fill_between(grid / 1e6, mean - std, mean + std,
                            color=color, alpha=.075, linewidth=0)
            ax.plot(grid / 1e6, mean, color=color, label=LABELS[beta],
                    lw=2.7 if beta is None else 1.8,
                    ls="--" if beta is None else "-", zorder=10 if beta is None else 3)
            for step, average, deviation in zip(grid, mean, std):
                aggregated.append({"method": LABELS[beta], "metric": metric,
                                   "step": step, "mean": average, "sample_std": deviation,
                                   "n_seeds": len(SEEDS)})
            summaries.append({"method": LABELS[beta], "metric": metric,
                              "last_common_step": stop, "mean": mean[-1],
                              "sample_std": std[-1], "n_seeds": len(SEEDS)})
        ax.set_title(title, fontsize=13, pad=12)
        ax.set_xlabel("Training environment steps (millions)")
        ax.set_ylabel("Summed environment return")
        ax.set_xlim(0, 4)
        ax.set_ylim(-.035, 1.035)
        ax.set_xticks(np.arange(0, 4.01, .5))
        ax.grid(alpha=.18, linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)

    fig.suptitle("LBF 10×10 · 3 agents · 3 foods — MACA beta sweep", fontsize=17, y=.98)
    handles = [Line2D([0], [0], color=COLORS[beta], lw=2.7 if beta is None else 2,
                      ls="--" if beta is None else "-", label=LABELS[beta]) for beta in ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .935),
               ncol=4, frameon=False, fontsize=11, columnspacing=2.5)
    fig.text(.5, .025,
             "Mean ±1 sample SD across 4 seeds · 4M-step budget per run · No smoothing\n"
             "Curves aligned within time support shared by all 32 runs; no extrapolation · Environment-reward normalization",
             ha="center", va="bottom", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, .10, 1, .82))
    stem = "10x10_all_betas_vs_vanilla"
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)

    write_csv(output / f"{stem}_mean_std.csv", aggregated)
    write_csv(output / f"{stem}_final_returns.csv", summaries)
    metadata = {
        "environment": ENVIRONMENT, "seeds": SEEDS, "betas": BETAS,
        "run_count": len(runs), "budget_steps": 4_000_000,
        "band": "sample standard deviation across seeds (ddof=1), not a confidence interval",
        "alignment": "401 shared-support points per metric; linear interpolation; no extrapolation",
        "support": support, "smoothing": "none",
        "reward": "raw summed environment reward, excluding MACA intrinsic bonuses",
        "reward_standardization": "environment",
        "sources": [{"method": LABELS[beta], "seed": seed,
                     "suite": runs[beta, seed]["config"]["label"],
                     "sacred_folder": str(runs[beta, seed]["folder"])}
                    for beta in ORDER for seed in SEEDS],
    }
    (output / f"{stem}_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Plotted {len(runs)} completed runs: {output / (stem + '.png')}")
    for row in summaries:
        if row["metric"] == "test_return_mean":
            print(f"{row['method']}: {row['mean']:.4f} ± {row['sample_std']:.4f}")


if __name__ == "__main__":
    main()
