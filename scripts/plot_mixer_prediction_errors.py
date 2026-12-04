"""Compare pre-refit mixer predictions with factual critic targets over training."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from experiment_paths import ROOT, create_run_directory, describe_jobs, open_ledger, resolve_ledger_path, resolve_result_path


DEFAULT_METADATA = [
    ROOT / "results/scenario_probes/8x8_3p2f__frozen-critic+saved-mixer-probe__reward-norm__1902154__1seeds__20261028T182939Z_097lfw62/metadata.json",
    ROOT / "results/scenario_probes/lbf2tasks__frozen-critic+saved-mixer-probe__reward-norm__1802163-3805140__2seeds__20261028T182852Z_ojg_fd_r/metadata.json",
]
STAGES = ("Early", "Middle", "Late")
GROUPS = ("Zero", "Partial", "Full")
COLORS = ("#D97706", "#2563EB", "#059669")


def return_group(value):
    if not np.isfinite(value) or value < -1e-6 or value > 1 + 1e-6:
        raise ValueError(f"Unexpected native normalized team return: {value}")
    if np.isclose(value, 0, rtol=0, atol=1e-6):
        return "Zero"
    if np.isclose(value, 1, rtol=0, atol=1e-6):
        return "Full"
    return "Partial"


def stage_index(step, budget):
    if step < 0 or budget <= 0:
        raise ValueError("Training step/budget is invalid")
    # Include the final completed collection batch, even if it overruns t_max.
    return min(2, int(3 * step / budget))


def selected_sources(metadata_paths):
    selected = {}
    for metadata_path in metadata_paths:
        metadata = json.loads(resolve_result_path(metadata_path).read_text())
        for row in metadata["selected"]:
            if row["algorithm"] != "maca_mappo":
                continue
            config_path = resolve_result_path(row["config"])
            config = json.loads(config_path.read_text())
            checkpoint = resolve_result_path(row["checkpoint"])
            ledger = resolve_ledger_path(checkpoint.parents[2] / "maca" / checkpoint.parent.name / "credit_episodes.jsonl")
            if not ledger.exists():
                raise FileNotFoundError(ledger)
            key = str(ledger)
            selected[key] = dict(task=row["task"], seed=row["seed"],
                budget=config["t_max"], beta=config["maca"]["beta"],
                checkpoint_step=row["step"], checkpoint=str(checkpoint),
                config=str(config_path), ledger=str(ledger),
                reward_standardization=config["maca"].get("reward_standardization", "environment"))
    if not selected:
        raise ValueError("No MACA run selected by the provided metadata")
    return list(selected.values())


def load_predictions(source):
    rows, missing = [], 0
    digest = hashlib.sha256()
    last_episode, last_step = -1, -1
    with open_ledger(source["ledger"], "rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
        episode, step = int(row["episode"]), int(row["t_env"])
        if episode != last_episode + 1 or step < last_step:
            raise ValueError("Episode ledger is not contiguous and chronological")
        last_episode, last_step = episode, step
        prediction = row.get("prediction_before_fit")
        if prediction is None:
            missing += 1
            continue
        target = float(row["target"])
        if not np.isfinite([prediction, target]).all():
            raise ValueError("Nonfinite prediction/target")
        group = return_group(row["env_return"])
        stage = STAGES[stage_index(step, source["budget"])]
        error = float(prediction) - target
        rows.append(dict(episode=episode, t_env=step, stage=stage, return_group=group,
            env_return=row["env_return"], target=target, prediction=float(prediction),
            error=error, squared_error=error**2))
    source.update(total_episodes=last_episode + 1, usable_predictions=len(rows),
                  missing_predictions=missing, last_logged_step=last_step,
                  ledger_sha256=digest.hexdigest())
    assert len(rows) + missing == source["total_episodes"]
    return rows


def group_statistics(rows, source):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["stage"], row["return_group"]].append(row)
    statistics = []
    for stage in STAGES:
        for group in GROUPS:
            subset = grouped[stage, group]
            if not subset:
                raise ValueError(f"No {stage}/{group} predictions for {source['task']}")
            targets = np.asarray([r["target"] for r in subset])
            predictions = np.asarray([r["prediction"] for r in subset])
            errors = predictions - targets
            variance = float(np.var(targets))
            mse = float(np.mean(errors**2))
            assert np.isclose(mse, np.mean([r["squared_error"] for r in subset]))
            statistics.append(dict(task=source["task"], seed=source["seed"], beta=source["beta"],
                stage=stage, return_group=group, n=len(subset),
                first_step=min(r["t_env"] for r in subset), last_step=max(r["t_env"] for r in subset),
                mse=mse, rmse=float(np.sqrt(mse)), mae=float(np.mean(np.abs(errors))),
                bias=float(np.mean(errors)), target_mean=float(np.mean(targets)),
                prediction_mean=float(np.mean(predictions)), target_variance=variance,
                normalized_mse=mse / variance if variance > 0 else None))
    assert sum(r["n"] for r in statistics) == len(rows)
    return grouped, statistics


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def task_label(source):
    if source.get("display_label"):
        return source["display_label"]
    return source["task"].split("Foraging-")[-1].removesuffix("-v3").replace("-", " ")


def plot_task(source, grouped, statistics, output):
    task = "8x8_3p2f" if "8x8" in source["task"] else "10x10_3p3f"
    fig, axes = plt.subplots(3, 4, figsize=(16, 11),
                             gridspec_kw={"width_ratios": [1, 1, 1, .8]}, layout="constrained")
    lookup = {(r["stage"], r["return_group"]): r for r in statistics}
    density = []
    max_mse = max(r["mse"] for r in statistics)
    for i, stage in enumerate(STAGES):
        lower = i * source["budget"] / 3 / 1e6
        upper = (i + 1) * source["budget"] / 3 / 1e6
        for j, group in enumerate(GROUPS):
            ax = axes[i, j]
            subset = grouped[stage, group]
            targets = np.asarray([r["target"] for r in subset])
            predictions = np.asarray([r["prediction"] for r in subset])
            low, high = min(targets.min(), predictions.min()), max(targets.max(), predictions.max())
            padding = max(.1, .05 * (high - low))
            low, high = low - padding, high + padding
            collection = ax.hexbin(targets, predictions, gridsize=38,
                extent=(low, high, low, high), mincnt=1, cmap="Blues", norm=LogNorm(), rasterized=True)
            density.append(collection)
            ax.plot([low, high], [low, high], color="#DC2626", linestyle="--", linewidth=1.2)
            ax.set(xlim=(low, high), ylim=(low, high), aspect="equal")
            ax.grid(alpha=.15)
            stat = lookup[stage, group]
            ax.text(.04, .96, f"n = {stat['n']:,}\nMSE = {stat['mse']:.3f}",
                    transform=ax.transAxes, va="top", fontsize=10,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.88))
            if i == 0:
                ax.set_title({"Zero": "Zero return (G = 0)", "Partial": "Partial return (0 < G < 1)",
                              "Full": "Full return (G ≈ 1)"}[group], fontsize=12, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{stage}: {lower:.2f}–{upper:.2f}M steps\nMixer prediction", fontsize=10)
            if i == 2:
                ax.set_xlabel("Factual critic target", fontsize=10)
        ax = axes[i, 3]
        values = [lookup[stage, group]["mse"] for group in GROUPS]
        bars = ax.bar(GROUPS, values, color=COLORS, width=.65)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=4, fontsize=10)
        ax.set(title=f"{stage} MSE", ylabel="Mean squared error", ylim=(0, max_mse * 1.22))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    norm = LogNorm(vmin=1, vmax=max(float(c.get_array().max()) for c in density))
    for collection in density:
        collection.set_norm(norm)
    fig.colorbar(density[0], ax=axes[:, :3].ravel().tolist(), location="bottom",
                 shrink=.6, aspect=55, pad=.025, label="Episodes per hexagon (logarithmic color scale)")
    fig.suptitle(f"{task_label(source)} | seed {source['seed']}, MACA β={source['beta']}\n"
        "Prediction before refit vs factual negative-mean-GAE target • dashed line = exact prediction\n" +
        source.get("stage_scope", "Full-run thirds by environment steps") +
        "; every finite prediction retained; panel axes scale independently",
        fontsize=14)
    fig.savefig(output/f"{task}_prediction_errors.png", dpi=170)
    fig.savefig(output/f"{task}_prediction_errors.pdf")
    plt.close(fig)


def plot_mse(sources, statistics, output):
    fig, axes = plt.subplots(1, len(sources), figsize=(7 * len(sources), 4.8), squeeze=False,
                             sharey=True, layout="constrained")
    for ax, source in zip(axes[0], sources):
        lookup = {(r["stage"], r["return_group"]): r for r in statistics if r["task"] == source["task"]}
        x = np.arange(3)
        for j, (group, color) in enumerate(zip(GROUPS, COLORS)):
            values = [lookup[stage, group]["mse"] for stage in STAGES]
            bars = ax.bar(x + (j - 1) * .25, values, width=.23, color=color, label=group + " return")
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=9)
        ax.set(title=f"{task_label(source)} | seed {source['seed']}", xticks=x, xticklabels=STAGES,
               xlabel="Equal thirds of training steps", ylabel="Mean squared prediction error")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_ylim(0, max(r["mse"] for r in statistics) * 1.18)
    fig.suptitle("Mixer error against the factual critic target, measured before refitting", fontsize=14)
    fig.savefig(output/"mse_by_stage_and_return.png", dpi=180)
    fig.savefig(output/"mse_by_stage_and_return.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, nargs="+", default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sources = selected_sources(args.metadata)
    jobs = [dict(method="mixer-prediction-error", seed=s["seed"], budget_steps=s["budget"],
        command=["--config=maca_mappo", "standardise_rewards=True",
                 "maca.reward_standardization=" + s["reward_standardization"]]) for s in sources]
    tasks = [s["task"].split("Foraging-")[-1].removesuffix("-v3") for s in sources]
    output = args.output or create_run_directory(ROOT/"results/mixer_prediction_errors", describe_jobs(jobs, tasks))
    output.mkdir(parents=True, exist_ok=True)
    all_statistics = []
    for source in sources:
        rows = load_predictions(source)
        grouped, statistics = group_statistics(rows, source)
        all_statistics.extend(statistics)
        task = "8x8_3p2f" if "8x8" in source["task"] else "10x10_3p3f"
        write_csv(output/f"{task}_episode_predictions.csv", rows)
        plot_task(source, grouped, statistics, output)
        print(task, "predictions", len(rows), "missing", source["missing_predictions"], flush=True)
    write_csv(output/"metrics.csv", all_statistics)
    plot_mse(sources, all_statistics, output)
    metadata = dict(sources=sources, stage_definition="Equal thirds of each full run's nominal environment-step budget; final batch overrun stays in Late",
        return_definition="Zero: |G|<=1e-6; Full: |G-1|<=1e-6; Partial: remaining values between 0 and 1",
        prediction="prediction_before_fit", target="target: factual negative mean GAE from the then-current online critic",
        mse="Mean (prediction_before_fit - target)^2 over every finite pair in the stage/return group",
        independent_panel_axes=True, points_removed_for_plotting=0,
        scope="Complete training histories of the runs behind the selected MACA checkpoints, including steps after those snapshots",
        training_performed=False)
    (output/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
