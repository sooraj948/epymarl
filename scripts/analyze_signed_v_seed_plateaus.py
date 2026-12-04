"""Overlay the previous best signed-V cohort and inspect saved seed histories.

Read-only with respect to training: no rollout, checkpoint or learner changes.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment_paths import ROOT, create_run_directory, describe_jobs, open_ledger, resolve_result_path
from plot_lbf_experiment import plot_experiment
from plot_shared_suite import metric_series, write_csv
from summarize_lbf_cf_auc import normalized_auc


CURRENT = ROOT / "results/score_comparisons/15x15_4p_3f__best-v+initial-td+vanilla__reward-norm__3m__4seeds__20261030T145526Z_lsicqpfc/comparison_sources.json"
PREVIOUS = ROOT / "results/auc_comparisons/lbf5tasks__vanilla+best-maca__reward-norm__2m-3m__4seeds__20261029T135800Z_6074b35q/metadata.json"
BIN = 250_000
METRICS = ("test_return_mean", "return_mean", "pi_max", "agent_grad_norm", "critic_loss",
           "td_error_abs", "maca/effective_beta", "maca/scored_fraction")


def sha(path):
    h = hashlib.sha256()
    with open_ledger(path, "rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def outcome(value):
    return "zero" if value <= 0 else "full" if value >= 1 - 1e-6 else "partial"


def ledger_bins(path, method, seed):
    """Episode-weighted rates in fixed 250k-step bins; keep outcome strata."""
    accum = defaultdict(lambda: defaultdict(float))
    digest = hashlib.sha256()
    previous = -1
    with open_ledger(path, "rb") as stream:
        for line in stream:
            digest.update(line)
            r = json.loads(line)
            assert r["episode"] == previous + 1
            previous = r["episode"]
            b = min(int(r["t_env"] // BIN), 11)
            group = outcome(r["env_return"])
            credit = r["applied_credit"]
            assert all(np.isfinite(credit)) and np.isfinite(r["env_return"])
            for stratum in ("all", group):
                a = accum[b, stratum]
                a["n"] += 1
                a[group] += 1
                a["return"] += r["env_return"]
                a["length"] += r["episode_length"]
                a["scored"] += bool(r["scored"])
                a["beta"] += r["effective_weight"]
                a["credit_abs"] += sum(abs(c) for c in credit) / len(credit)
                a["credit_signed"] += sum(credit) / len(credit)
                a["positive_agent_fraction"] += sum(c > 0 for c in credit) / len(credit)
                prediction = r.get("prediction_before_fit")
                if prediction is not None:
                    error = float(prediction) - r["target"]
                    assert np.isfinite(error)
                    a["pred_n"] += 1
                    a["squared_error"] += error * error
                    a["absolute_error"] += abs(error)
    rows = []
    for (b, stratum), a in sorted(accum.items()):
        n = int(a["n"])
        rows.append(dict(method=method, seed=seed, start=b * BIN, stop=(b + 1) * BIN,
            stratum=stratum, n=n, return_mean=a["return"] / n,
            zero_fraction=a["zero"] / n, partial_fraction=a["partial"] / n,
            full_fraction=a["full"] / n, episode_length_mean=a["length"] / n,
            scored_fraction=a["scored"] / n, beta_mean=a["beta"] / n,
            mean_abs_applied_credit=a["credit_abs"] / n,
            mean_signed_applied_credit=a["credit_signed"] / n,
            positive_agent_credit_fraction=a["positive_agent_fraction"] / n,
            prediction_n=int(a["pred_n"]),
            mixer_mse=a["squared_error"] / a["pred_n"] if a["pred_n"] else None,
            mixer_mae=a["absolute_error"] / a["pred_n"] if a["pred_n"] else None))
    assert sum(r["n"] for r in rows if r["stratum"] == "all") == previous + 1
    for r in rows:
        assert abs(r["zero_fraction"] + r["partial_fraction"] + r["full_fraction"] - 1) < 1e-12
    return rows, dict(ledger=str(path), sha256=digest.hexdigest(), episodes=previous + 1)


def write_phase_summary(episode_rows, metric_rows, output):
    """Describe the visually identified 1–1.5M phase and late 2.5–3M phase."""
    result = []
    seeds = sorted({int(r["seed"]) for r in episode_rows if r["method"] == "best_signed_v"})
    for seed in seeds:
        def episodes(lo, hi):
            return [r for r in episode_rows if r["method"] == "best_signed_v"
                    and int(r["seed"]) == seed and r["stratum"] == "all"
                    and int(r["start"]) >= lo and int(r["stop"]) <= hi]
        def weighted(rows, key):
            return sum(float(r[key]) * int(r["n"]) for r in rows) / sum(int(r["n"]) for r in rows)
        phase = episodes(1_000_000, 1_500_000)
        late = episodes(2_500_000, 3_000_000)
        row = dict(seed=seed, phase_start=1_000_000, phase_stop=1_500_000,
                   episodes=sum(int(r["n"]) for r in phase))
        for key in ("return_mean", "zero_fraction", "partial_fraction", "full_fraction",
                    "scored_fraction", "beta_mean", "mean_abs_applied_credit", "mean_signed_applied_credit"):
            row[key] = weighted(phase, key)
        row.update(late_return_mean=weighted(late, "return_mean"),
                   late_full_fraction=weighted(late, "full_fraction"))
        for metric in ("pi_max", "agent_grad_norm", "critic_loss", "td_error_abs"):
            rows = [r for r in metric_rows if r["method"] == "best_signed_v"
                    and int(r["seed"]) == seed and r["metric"] == metric
                    and int(r["start"]) >= 1_000_000 and int(r["stop"]) <= 1_500_000]
            row[metric] = weighted(rows, "logged_mean")
        result.append(row)
    write_csv(Path(output) / "plateau_summary.csv", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, default=CURRENT)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    current = json.loads(args.current.read_text())
    previous = json.loads(args.previous.read_text())
    selected = next(t for t in previous["tasks"] if t["task"] == "15x15-4p-3f")
    assert selected["selected_maca_config"]["score_kind"] == "mean_value"
    assert selected["selected_maca_config"]["return_sign_switch"]
    assert selected["selected_maca_config"]["beta"] == .08
    cohorts = current["cohorts"]
    cohorts["previous_signed_v"] = {str(r["seed"]): r["folder"] for r in previous["sources"]
        if r["task"] == "15x15-4p-3f" and r["method"] == selected["selected_name"]}
    assert set(cohorts["previous_signed_v"]) == set(cohorts["mappo"])
    stage = current["stage"]
    stage["plot_title"] = "15×15 4p3f · Current and previous best scores"
    stage["plot_labels"]["previous_signed_v"] = "Previous ±V · β=.08 · ramp=.35"
    stage["plot_colors"]["previous_signed_v"] = "#7c3aed"
    stage["plot_note"] = "Current ±V and Initial-TD: β=.05; previous ±V: β=.08; all ramps=.35"
    limit = min(current["limit"], selected["window"][1])
    jobs = [dict(method="best-scores+prev-v", seed=int(seed), budget_steps=3_000_000,
                 command=["standardise_rewards=True"]) for seed in cohorts["mappo"]]
    output = args.output or create_run_directory(ROOT / "results/seed_diagnostics",
        describe_jobs(jobs, ["15x15_4p_3f"]))
    output.mkdir(parents=True, exist_ok=True)
    sources = dict(stage=stage, cohorts=cohorts, limit=limit)
    (output / "comparison_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    plot_experiment(stage, cohorts, output, limit)
    all_bins, metric_bins, crossings, auc_rows, provenance = [], [], [], [], []
    raw_metrics = {}
    for method, paths in cohorts.items():
        for seed_str, folder in sorted(paths.items()):
            seed = int(seed_str)
            folder = resolve_result_path(folder)
            config = json.loads((folder / "config.json").read_text())
            data = (folder / "metrics.json").read_bytes()
            metrics = json.loads(data)
            raw_metrics[method, seed] = metrics
            src = dict(method=method, seed=seed, sacred=str(folder),
                       metrics_sha256=hashlib.sha256(data).hexdigest())
            x, y = metric_series(metrics, "test_return_mean")
            auc_rows.append(dict(method=method, seed=seed, auc=normalized_auc(x, y, 500., limit)))
            for threshold in (.5, .7, .8):
                hits = [float(x[i]) for i in range(len(y) - 2) if np.all(y[i:i + 3] >= threshold)]
                crossings.append(dict(method=method, seed=seed, threshold=threshold,
                                      first_three_evaluations_above=hits[0] if hits else None))
            for metric in METRICS:
                if metric not in metrics:
                    continue
                steps, values = metric_series(metrics, metric)
                for b in range(12):
                    keep = (steps >= b * BIN) & (steps < (b + 1) * BIN)
                    if keep.any():
                        metric_bins.append(dict(method=method, seed=seed, metric=metric,
                            start=b * BIN, stop=(b + 1) * BIN, n=int(keep.sum()),
                            logged_mean=float(values[keep].mean()), minimum=float(values[keep].min()),
                            maximum=float(values[keep].max())))
            if method != "mappo":
                parent = resolve_result_path(config["local_results_path"]) / "maca"
                matches = list(parent.glob(f"{config['name']}_seed{seed}_*/credit_episodes.jsonl*"))
                assert len(matches) == 1
                print("READ", method, seed, matches[0].stat().st_size, flush=True)
                rows, detail = ledger_bins(matches[0], method, seed)
                assert sha(matches[0]) == detail["sha256"]
                all_bins.extend(rows)
                src.update(detail)
            provenance.append(src)
    write_csv(output / "episode_bins.csv", all_bins)
    write_csv(output / "metric_bins.csv", metric_bins)
    write_csv(output / "sustained_crossings.csv", crossings)
    write_csv(output / "per_seed_auc.csv", auc_rows)
    write_phase_summary(all_bins, metric_bins, output)
    seeds = sorted(int(s) for s in cohorts["mappo"])
    fig, axes = plt.subplots(4, 4, figsize=(18, 12), sharex=True)
    for col, seed in enumerate(seeds):
        metrics = raw_metrics["best_signed_v", seed]
        x, y = metric_series(metrics, "test_return_mean")
        axes[0, col].plot(x / 1e6, y, color="#dc2626")
        axes[0, col].set(title=f"Seed {seed}", ylim=(0, 1.05))
        rows = [r for r in all_bins if r["method"] == "best_signed_v" and r["seed"] == seed and r["stratum"] == "all"]
        x = np.array([(r["start"] + r["stop"]) / 2e6 for r in rows])
        for group, color in (("zero", "#64748b"), ("partial", "#d97706"), ("full", "#15803d")):
            axes[1, col].plot(x, [r[group + "_fraction"] for r in rows], label=group, color=color)
        axes[1, col].set_ylim(0, 1.05)
        for row, metric in ((2, "pi_max"), (3, "critic_loss")):
            x, y = metric_series(metrics, metric)
            axes[row, col].plot(x / 1e6, y, color="#2563eb", lw=1)
        axes[2, col].set_ylim(0, 1.05)
        axes[3, col].set_yscale("log")
        axes[3, col].set_xlabel("Environment steps (millions)")
    for row, label in enumerate(("Evaluation return", "Training outcome fraction", "Mean max action probability", "Critic loss (log scale)")):
        axes[row, 0].set_ylabel(label)
    for ax in axes.flat:
        ax.set_xlim(0, 3); ax.grid(alpha=.2); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Current ±V β=.05 · Seed-level learning diagnostics", fontsize=16)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .965), ncol=3, frameon=False)
    fig.text(.5, .015, "Outcome fractions: episode-weighted 250k-step bins, raw environment returns; full means R ≥ 1−1e−6\npi_max is an average probability, not entropy; these observations do not establish a causal explanation or a local optimum.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .93))
    for suffix in ("png", "pdf"):
        fig.savefig(output / "plots" / f"seed_diagnostics.{suffix}", dpi=180)
    plt.close(fig)
    metadata = dict(current_source=str(args.current), previous_source=str(args.previous),
        previous_selected=selected, sources=provenance, bin_width=BIN,
        outcome_definition="zero <=0; full >=1-1e-6; partial otherwise",
        sustained_crossing="First of three consecutive logged evaluation means at/above threshold",
        metric_bins="Unweighted mean of logged observations inside each bin; not a population estimate",
        episode_bins="Episode-weighted, including zeros/partial/full; outcome-specific fit errors retained",
        limitations="No entropy/action trajectories or per-board evaluation outcomes are logged. Different seeds change initialization, experience and donor bank. Losses use evolving reward units. Later improvement argues against permanent trapping but cannot prove absence of local optima. No rollout or learner changes.")
    (output / "diagnostic_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("OUTPUT", output, flush=True)


if __name__ == "__main__":
    main()
