"""Compare factual mixer errors with/without capability inputs on common steps."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment_paths import ROOT, create_run_directory, describe_jobs
from plot_mixer_prediction_errors import GROUPS, STAGES, plot_task, return_group, stage_index, write_csv


def read_run(source, budget):
    groups = defaultdict(list)
    stats = defaultdict(lambda: [0, 0., 0., 0., 0., 0., 0., 0., 0.])
    manifest = json.loads(Path(source["manifest"]).read_text())
    config = manifest["config"]
    digest = hashlib.sha256()
    coverage = 0
    for line in Path(source["ledger"]).open("rb"):
        row = json.loads(line)
        coverage = row["t_env"]
        if row["t_env"] > budget:
            break
        digest.update(line)
        prediction = row.get("prediction_before_fit")
        if prediction is None:
            continue
        target = float(row["target"])
        stage = STAGES[stage_index(row["t_env"], budget)]
        group = return_group(row["env_return"])
        error = prediction - target
        scale = row["reward_std"]
        assert np.isfinite([target, prediction, scale]).all() and scale > 0
        values = stats[stage, group]
        values[0] += 1
        values[1] += error**2
        values[2] += abs(error)
        values[3] += error
        values[4] += target
        values[5] += target**2
        values[6] += (scale * error)**2
        values[7] += abs(scale * error)
        values[8] += scale
        groups[stage, group].append(dict(target=target, prediction=prediction))
    if coverage < budget:
        raise ValueError(f"Run has not reached {budget}: {source['ledger']}")
    rows = []
    for stage in STAGES:
        for group in GROUPS:
            n, sq, absolute, signed, target, square_target, scaled_sq, scaled_abs, scale = stats[stage, group]
            if not n:
                raise ValueError(f"Empty cell: {source['seed']} {stage} {group}")
            variance = max(0., square_target/n - (target/n)**2)
            rows.append(dict(task=source["task"], levels=source["levels"], seed=source["seed"],
                beta=source["beta"], common_budget=budget, stage=stage, return_group=group, n=n,
                mse=sq/n, rmse=np.sqrt(sq/n), mae=absolute/n, bias=signed/n,
                target_variance=variance, normalized_mse=(sq/n)/variance if variance else None,
                reward_scale_adjusted_mse=scaled_sq/n, reward_scale_adjusted_mae=scaled_abs/n,
                mean_reward_std=scale/n))
    source.update(common_budget=budget, prefix_sha256=digest.hexdigest(), last_observed_step=coverage,
                  fit_epochs=manifest["maca_config"]["mixer_epochs"],
                  fit_batch_size=manifest["maca_config"]["mixer_batch_size"],
                  fit_freq=manifest["maca_config"]["fit_freq"],
                  buffer_capacity=manifest["maca_config"]["buffer_capacity"])
    # Reuse the original nine-panel score plot for the same representative seed.
    if source["seed"] == 1587 and "10x10" in source["task"]:
        mode = "with_levels" if source["levels"] else "without_levels"
        view = dict(source, budget=budget, display_label="10x10 3p 3f — " + mode.replace("_", " "),
                    stage_scope=f"Common {budget/1e6:g}M-step window divided into thirds")
        return rows, (view, groups, mode)
    return rows, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="Inventory of selected MAPPO manifest/ledger paths")
    parser.add_argument("--common-10x10-steps", type=int, default=2_400_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sources = json.loads(args.sources.read_text())
    sources = [s for s in sources if "10x10" in s["task"]]
    keys = [(s["seed"], s["levels"]) for s in sources]
    assert len(keys) == len(set(keys)) == 8
    assert {s["seed"] for s in sources} == {1587, 2398, 2875, 3370}
    assert all(s["beta"] == .1 and s["normalization"] == "environment" and not s["shape_nonperfect"] for s in sources)
    jobs = [dict(method="mixer-levels" if s["levels"] else "mixer-no-levels", seed=s["seed"],
                 budget_steps=args.common_10x10_steps,
                 command=["--config=maca_mappo", "standardise_rewards=True"]) for s in sources]
    output = args.output or create_run_directory(ROOT/"results/mixer_level_comparison",
                                                  describe_jobs(jobs, ["10x10_3p3f"]))
    output.mkdir(parents=True, exist_ok=True)
    (output/"sources_inventory.json").write_text(json.dumps(sources, indent=2)+"\n")
    metrics = []
    for source in sources:
        rows, view = read_run(source, args.common_10x10_steps)
        metrics.extend(rows)
        if view:
            display, grouped, mode = view
            folder = output/mode
            folder.mkdir()
            plot_task(display, grouped, rows, folder)
        print(source["seed"], source["levels"], sum(r["n"] for r in rows), flush=True)
    write_csv(output/"per_seed_metrics.csv", metrics)
    aggregate = []
    for stage in STAGES:
        for group in GROUPS:
            a = {bool(levels): [r for r in metrics if r["levels"]==levels and r["stage"]==stage
                               and r["return_group"]==group] for levels in [False, True]}
            before, after = np.mean([r["mse"] for r in a[False]]), np.mean([r["mse"] for r in a[True]])
            aggregate.append(dict(stage=stage, return_group=group, seeds=4,
                without_levels_mse=before, with_levels_mse=after, percent_change=100*(after/before-1),
                without_levels_mean_normalized_mse=np.mean([r["normalized_mse"] for r in a[False]]),
                with_levels_mean_normalized_mse=np.mean([r["normalized_mse"] for r in a[True]]),
                without_levels_scale_adjusted_mae=np.mean([r["reward_scale_adjusted_mae"] for r in a[False]]),
                with_levels_scale_adjusted_mae=np.mean([r["reward_scale_adjusted_mae"] for r in a[True]])))
    write_csv(output/"comparison.csv", aggregate)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True, layout="constrained")
    for ax, group in zip(axes, GROUPS):
        for levels, color, label in [(False, "#64748B", "Without levels"), (True, "#2563EB", "Agent + food levels")]:
            values = [[r["mse"] for r in metrics if r["levels"]==levels and r["stage"]==stage
                       and r["return_group"]==group] for stage in STAGES]
            mean = np.mean(values, axis=1)
            se = np.std(values, axis=1, ddof=1)/2
            x = np.arange(3) + (-.17 if not levels else .17)
            bars = ax.bar(x, mean, width=.3, yerr=se, capsize=3, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in mean], padding=6, fontsize=9)
        ax.set(title=group+" return", xticks=np.arange(3), xticklabels=STAGES,
               xlabel="0–0.8M / 0.8–1.6M / 1.6–2.4M steps")
        ax.grid(axis="y", alpha=.2);ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Pre-refit factual prediction MSE")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("10x10 3p3f | β=0.1, same four seeds, common 2.4M-step window\n"
                 "Mean ± SE across seeds; each model evaluated against its own evolving critic", fontsize=13)
    fig.savefig(output/"levels_mse_comparison.png", dpi=180)
    fig.savefig(output/"levels_mse_comparison.pdf")
    plt.close(fig)
    (output/"metadata.json").write_text(json.dumps(dict(sources=sources,
        common_budget=args.common_10x10_steps, seeds=[1587,2398,2875,3370],
        metrics="pre-refit prediction minus then-current factual negative-mean-GAE target",
        averaging="equal seed means, not pooled episode counts", input_change="agent AND initial food levels",
        limitation="Historical runs have different policy/teacher trajectories. This is not fixed-data validation.",
        scale_adjustment="multiply residual by logged reward_std; a scale diagnostic, not re-evaluation with the original raw-reward critic",
        original_reference=dict(prequential_factual_mae=[.0206,.0257],
            source=str(ROOT.parent/"Unsupervised-Multi-agent-Credit-Assignment/docs/walkthrough-60.md"),
            script=str(ROOT.parent/"Unsupervised-Multi-agent-Credit-Assignment/analyze_pipeline55_target_scale_10.py")),
        training_performed=False), indent=2)+"\n")
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
