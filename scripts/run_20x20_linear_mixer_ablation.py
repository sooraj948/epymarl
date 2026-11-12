"""LBF 20x20 4p3f MACA ablation: Linear Mixer vs Non-linear MLP Mixer (plus Vanilla MAPPO).

Reuses the completed 4-seed 5M-step Non-linear MACA control (maca_cumulative_v_b0p065_r0p2:
score_kind=cumulative_value_mean, beta=0.065, beta_ramp=0.2, counterfactual_mode=splice,
shape_nonperfect=True, return_sign_switch=False) and Vanilla MAPPO baseline on
lbforaging:Foraging-20x20-4p-3f-v3 (seeds 1587, 2398, 2875, 3370).

Trains only the 4-seed Linear-mixer MACA cohort (maca.mixer_type=linear) with all other
parameters held identical, reusing any seed that has already completed with matching
parameters. Automatically generates comparative plots (both 3-way with Vanilla MAPPO and
2-way MACA-only, plus publication-style combined/per-seed evaluation figures) and exports
final performance and normalized AUC tables (CSV, Markdown, and text).
"""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_paths import (  # noqa: E402
    create_run_directory,
    describe_jobs,
    resolve_result_path,
    settings_for,
)
from plot_lbf_experiment import plot_experiment  # noqa: E402
from plot_shared_suite import metric_series, write_csv  # noqa: E402
from run_comparison import Job, print_resources, resources, run_pool  # noqa: E402
from run_lbf_level_experiments import SEEDS, preflight  # noqa: E402
from summarize_best_maca_auc import SCIENTIFIC_KEYS, exact_paired_pvalue  # noqa: E402
from summarize_lbf_cf_auc import normalized_auc  # noqa: E402

TASK = "20x20_4p_3f"
ENVIRONMENT = "lbforaging:Foraging-20x20-4p-3f-v3"
NATIVE_DIMENSIONS = [20, 20, 4, 3, 20]
BUDGET_STEPS = 5_000_000
SMOKE_STEPS = 6_000

NONLINEAR_METHOD = "maca_cumulative_v_b0p065_r0p2"
LINEAR_METHOD = "maca_linear_cumulative_v_b0p065_r0p2"
VANILLA_METHOD = "mappo"

BETA = 0.065
RAMP = 0.2
SCORE_KIND = "cumulative_value_mean"

PARENT = ROOT / "results/lbf_linear_mixer_ablation"
REFERENCE_COMPARISON = (
    ROOT
    / "results/large_lbf_sweep"
    / "lbf4tasks__vanilla+maca-b0p008-0p5-random6+signedV__reward-norm__3m-4m-5m__4seeds__20261031T034030Z_uh9bnal9"
    / "20x20_4p_3f/comparison_sources.json"
)

PINNED_VANILLA_RUNS = {
    1587: "results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/1",
    2398: "results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/2",
    2875: "results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/3",
    3370: "results/sacred/mappo/lbforaging:Foraging-20x20-4p-3f-v3/4",
}

PINNED_NONLINEAR_RUNS = {
    1587: "results/sacred/maca_mappo/lbforaging:Foraging-20x20-4p-3f-v3/17",
    2398: "results/sacred/maca_mappo/lbforaging:Foraging-20x20-4p-3f-v3/18",
    2875: "results/sacred/maca_mappo/lbforaging:Foraging-20x20-4p-3f-v3/19",
    3370: "results/sacred/maca_mappo/lbforaging:Foraging-20x20-4p-3f-v3/20",
}

PLOT_LABELS = {
    VANILLA_METHOD: "Vanilla MAPPO",
    NONLINEAR_METHOD: "MACA (Non-linear MLP Mixer) · β=0.065 · ramp=0.2",
    LINEAR_METHOD: "MACA (Linear Mixer) · β=0.065 · ramp=0.2",
}

PLOT_COLORS = {
    VANILLA_METHOD: "#2563eb",
    NONLINEAR_METHOD: "#7c3aed",
    LINEAR_METHOD: "#dc2626",
}

IDENTITY_KEYS = {"name", "label", "local_results_path", "unique_token"}


def expected_maca_config(mixer_type="mlp"):
    cfg = {
        "beta": BETA,
        "beta_ramp": RAMP,
        "beta_threshold": -0.01,
        "counterfactual_mode": "splice",
        "fit_freq": 100,
        "mixer_epochs": 20,
        "n_samples": 16,
        "ppo_gae_lambda": 0.95,
        "return_sign_switch": False,
        "reward_standardization": "environment",
        "score_kind": SCORE_KIND,
        "shape_nonperfect": True,
        "shape_wins": False,
        "warmup_episodes": 0,
    }
    if mixer_type != "mlp":
        cfg["mixer_type"] = mixer_type
    return cfg


def base_command_settings(seed, budget_steps, label, name, local_results_path, smoke=False):
    return {
        "seed": seed,
        "env_args.key": ENVIRONMENT,
        "env_args.time_limit": 50,
        "common_reward": True,
        "reward_scalarisation": "sum",
        "t_max": budget_steps,
        "use_cuda": False,
        "test_nepisode": 10 if smoke else 100,
        "test_interval": 1000 if smoke else 50000,
        "log_interval": 1000 if smoke else 10000,
        "runner_log_interval": 1000 if smoke else 10000,
        "learner_log_interval": 1000 if smoke else 10000,
        "save_model": not smoke,
        "save_model_interval": 100000,
        "label": label,
        "name": name,
        "local_results_path": str(local_results_path),
    }


def make_maca_settings(seed, budget_steps, label, method, local_results_path, mixer_type="mlp", smoke=False):
    settings = base_command_settings(
        seed=seed,
        budget_steps=budget_steps,
        label=label,
        name=f"{TASK}_{method}_{label}",
        local_results_path=local_results_path,
        smoke=smoke,
    )
    settings.update(
        {
            "maca.score_kind": SCORE_KIND,
            "maca.return_sign_switch": False,
            "maca.beta": BETA,
            "maca.beta_ramp": RAMP,
            "maca.shape_nonperfect": True,
            "maca.counterfactual_mode": "splice",
        }
    )
    if mixer_type != "mlp":
        settings["maca.mixer_type"] = mixer_type
    return settings


def build_command(settings, maca=True):
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "src/main.py"),
        "--config=" + ("maca_mappo" if maca else "mappo"),
        "--env-config=gymma",
        "with",
    ]
    cmd += [f"{k}={v}" for k, v in settings.items()]
    return cmd


def make_stage(output, seeds=SEEDS, smoke=False):
    output = Path(output)
    budget = SMOKE_STEPS if smoke else BUDGET_STEPS
    label = output.name
    jobs = []
    for seed in seeds:
        nonlinear_settings = make_maca_settings(
            seed, budget, label, NONLINEAR_METHOD, output, mixer_type="mlp", smoke=smoke
        )
        linear_settings = make_maca_settings(
            seed, budget, label, LINEAR_METHOD, output, mixer_type="linear", smoke=smoke
        )
        # Prove that the linear-mixer command differs from the non-linear MACA command
        # solely in maca.mixer_type=linear and run identity.
        diff_keys = {
            k
            for k in nonlinear_settings.keys() | linear_settings.keys()
            if nonlinear_settings.get(k) != linear_settings.get(k)
        }
        assert diff_keys == {"name", "maca.mixer_type"}, f"Unexpected parameter diff: {diff_keys}"
        assert linear_settings["maca.mixer_type"] == "linear"
        command = build_command(linear_settings, maca=True)
        jobs.append(
            {
                "method": LINEAR_METHOD,
                "seed": int(seed),
                "command": command,
                "budget_steps": budget,
            }
        )
    if smoke:
        # In smoke mode, also include short smoke jobs for non-linear MACA and vanilla MAPPO
        # if full 5M baselines are not being used, or keep full baselines when >= smoke budget.
        pass
    return {
        "number": 1,
        "task": TASK,
        "environment": ENVIRONMENT,
        "budget_steps": budget,
        "full_budget_steps": BUDGET_STEPS,
        "output": str(output),
        "seeds": [int(s) for s in seeds],
        "smoke": bool(smoke),
        "baseline_suite": "",
        "method": LINEAR_METHOD,
        "nonlinear_method": NONLINEAR_METHOD,
        "vanilla_method": VANILLA_METHOD,
        "beta": BETA,
        "beta_ramp": RAMP,
        "score_kind": SCORE_KIND,
        "mixer_type": "linear",
        "plot_labels": PLOT_LABELS,
        "plot_colors": PLOT_COLORS,
        "plot_title": "LBF 20×20 · 4p · 3f — Non-linear MLP Mixer vs Linear Mixer MACA",
        "plot_note": (
            "Splice mixer (MLP 128→64→1 vs Lineard→1); cumulative reward + mean V; "
            "β=0.065, ramp=0.2; agent + food levels; shape R < 1; environment reward normalization"
        ),
        "native_dimensions": list(NATIVE_DIMENSIONS),
        "pinned_vanilla_runs": {str(s): PINNED_VANILLA_RUNS[int(s)] for s in seeds},
        "pinned_nonlinear_runs": {str(s): PINNED_NONLINEAR_RUNS[int(s)] for s in seeds},
        "jobs": jobs,
    }


def verify_pinned_cohort(run_map, algorithm, minimum_budget, expected_maca=None):
    expected_alg = {}
    for filename in ("default.yaml", "envs/gymma.yaml", f"algs/{algorithm}.yaml"):
        expected_alg.update(yaml.safe_load((ROOT / "src/config" / filename).read_text()))
    expected_alg.update(common_reward=True, reward_scalarisation="sum")
    verified = {}
    for seed_str, rel_path in run_map.items():
        seed = int(seed_str)
        folder = resolve_result_path(ROOT / rel_path)
        config = json.loads((folder / "config.json").read_text())
        run_info = json.loads((folder / "run.json").read_text())
        if run_info.get("status") != "COMPLETED":
            raise ValueError(f"Pinned {algorithm} run for seed {seed} is not COMPLETED: {folder}")
        if config.get("seed") != seed or config.get("env_args", {}).get("key") != ENVIRONMENT:
            raise ValueError(f"Pinned {algorithm} run seed/env mismatch: {folder}")
        if config.get("t_max", 0) < minimum_budget:
            raise ValueError(f"Pinned {algorithm} run budget < {minimum_budget}: {folder}")
        if any(config.get(k) != expected_alg.get(k) for k in SCIENTIFIC_KEYS):
            raise ValueError(f"Pinned {algorithm} run policy/normalization differs from stock: {folder}")
        if expected_maca is not None:
            recorded_maca = config.get("maca", {})
            for k, v in expected_maca.items():
                if recorded_maca.get(k) != v:
                    raise ValueError(
                        f"Pinned MACA run {folder} mismatch on maca.{k}: "
                        f"expected {v!r}, got {recorded_maca.get(k)!r}"
                    )
            if recorded_maca.get("mixer_type", "mlp") != expected_maca.get("mixer_type", "mlp"):
                raise ValueError(f"Pinned MACA run {folder} has unexpected mixer_type")
        verified[seed] = str(folder)
    return verified


def find_completed_linear_runs(stage):
    """Discover completed Sacred runs matching every scientific parameter of the linear mixer cohort."""
    expected_alg = {}
    for filename in ("default.yaml", "envs/gymma.yaml", "algs/maca_mappo.yaml"):
        expected_alg.update(yaml.safe_load((ROOT / "src/config" / filename).read_text()))
    expected_alg.update(common_reward=True, reward_scalarisation="sum")
    expected_maca = expected_maca_config(mixer_type="linear")
    planned_names = {int(j["seed"]): settings_for(j)["name"] for j in stage["jobs"]}

    sacred_root = ROOT / "results/sacred/maca_mappo" / ENVIRONMENT
    found = {}
    if not sacred_root.exists():
        return found

    candidates = sorted(
        sacred_root.glob("*/config.json"),
        key=lambda p: int(p.parent.name) if p.parent.name.isdigit() else -1,
    )
    for config_path in candidates:
        try:
            config = json.loads(config_path.read_text())
            run_info = json.loads(config_path.with_name("run.json").read_text())
        except (ValueError, OSError):
            continue
        seed = config.get("seed")
        if seed not in stage["seeds"] or run_info.get("status") != "COMPLETED":
            continue
        if config.get("t_max", 0) < stage["budget_steps"]:
            continue
        if stage["smoke"] and config.get("name") != planned_names.get(int(seed)):
            continue
        if config.get("env_args") != {"key": ENVIRONMENT, "time_limit": 50, "pretrained_wrapper": None}:
            continue
        if any(config.get(k) != expected_alg.get(k) for k in SCIENTIFIC_KEYS):
            continue
        maca = config.get("maca", {})
        if maca.get("mixer_type") != "linear":
            continue
        if any(maca.get(k) != v for k, v in expected_maca.items()):
            continue
        if maca.get("intrinsic_signal", "cf_credit") != "cf_credit":
            continue
        if maca.get("occupancy_level_input") not in (None, True):
            continue
        if config.get("teacher_checkpoint", ""):
            continue
        found[int(seed)] = str(config_path.parent.resolve())
    return found


def compute_final_and_auc_tables(stage, cohorts, output):
    """Compute exact common-support normalized AUC and final performance tables."""
    output = Path(output)
    seeds = [int(s) for s in stage["seeds"]]
    limit = float(stage["budget_steps"])
    methods = [NONLINEAR_METHOD, LINEAR_METHOD, VANILLA_METHOD]
    methods = [m for m in methods if m in cohorts]

    summary_rows = []
    per_seed_rows = []
    text_lines = [
        "LBF 20x20 4p3f — Non-linear MLP Mixer vs Linear Mixer MACA (and Vanilla MAPPO)",
        "Normalized AUC = exact piecewise-linear integral(return) / observed window length.",
        "Common Final Return = linearly interpolated return at the end of the shared observed window.",
        "Last Logged Return = final recorded evaluation/training return at each seed's last step <= budget.",
        "Uncertainties are sample SD (ddof=1) across matched seeds. Deltas are paired by seed.",
        "",
    ]
    md_lines = [
        "# LBF 20×20 4p3f — Linear vs Non-linear Mixer MACA Ablation",
        "",
        "- **Environment**: `lbforaging:Foraging-20x20-4p-3f-v3` (full sight, 50-step horizon)",
        f"- **Budget**: {int(limit):,} steps across {len(seeds)} matched seeds ({', '.join(map(str, seeds))})",
        "- **MACA settings**: `score_kind=cumulative_value_mean`, `beta=0.065`, `beta_ramp=0.2`, "
        "`counterfactual_mode=splice`, `shape_nonperfect=True`, `return_sign_switch=False`, "
        "environment reward standardization, agent + food level context",
        "- **Mixer architectures**:",
        "  - **Non-linear MLP Mixer**: `Linear(d, 128) -> BatchNorm1d -> ReLU -> Linear(128, 64) -> BatchNorm1d -> ReLU -> Linear(64, 1)`",
        "  - **Linear Mixer**: `Linear(d, 1)` trained with identical Adam (`lr=0.001`), batch size (`64`), epochs (`20`), and MSE loss",
        "",
    ]

    for metric, metric_label in (
        ("test_return_mean", "Evaluation Return (`test_return_mean`)"),
        ("return_mean", "Training Return (`return_mean`)"),
    ):
        series = {}
        for method in methods:
            for seed in seeds:
                folder = resolve_result_path(cohorts[method].get(seed, cohorts[method].get(str(seed))))
                metrics = json.loads((folder / "metrics.json").read_text())
                series[method, seed] = metric_series(metrics, metric)

        start = float(max(steps[0] for steps, _ in series.values()))
        stop = float(min(limit, min(steps[-1] for steps, _ in series.values())))
        if stop <= start:
            raise ValueError(f"No shared observed window for {metric}")

        aucs = {}
        common_finals = {}
        last_finals = {}
        last_steps = {}
        for method in methods:
            aucs[method] = np.array(
                [normalized_auc(*series[method, s], start, stop) for s in seeds], dtype=float
            )
            common_finals[method] = np.array(
                [float(np.interp(stop, *series[method, s])) for s in seeds], dtype=float
            )
            last_vals, l_steps = [], []
            for s in seeds:
                steps, vals = series[method, s]
                keep = steps <= limit
                last_vals.append(float(vals[keep][-1]))
                l_steps.append(float(steps[keep][-1]))
            last_finals[method] = np.array(last_vals, dtype=float)
            last_steps[method] = l_steps

        for method in methods:
            for idx, seed in enumerate(seeds):
                row = {
                    "task": stage["task"],
                    "metric": metric,
                    "method": method,
                    "label": PLOT_LABELS[method],
                    "seed": seed,
                    "window_start": start,
                    "window_stop": stop,
                    "normalized_auc": float(aucs[method][idx]),
                    "common_final_return": float(common_finals[method][idx]),
                    "last_logged_return": float(last_finals[method][idx]),
                    "last_logged_step": float(last_steps[method][idx]),
                }
                if NONLINEAR_METHOD in aucs:
                    row["auc_delta_vs_nonlinear"] = float(
                        aucs[method][idx] - aucs[NONLINEAR_METHOD][idx]
                    )
                    row["common_final_delta_vs_nonlinear"] = float(
                        common_finals[method][idx] - common_finals[NONLINEAR_METHOD][idx]
                    )
                    row["last_logged_delta_vs_nonlinear"] = float(
                        last_finals[method][idx] - last_finals[NONLINEAR_METHOD][idx]
                    )
                if VANILLA_METHOD in aucs:
                    row["auc_delta_vs_mappo"] = float(
                        aucs[method][idx] - aucs[VANILLA_METHOD][idx]
                    )
                    row["common_final_delta_vs_mappo"] = float(
                        common_finals[method][idx] - common_finals[VANILLA_METHOD][idx]
                    )
                    row["last_logged_delta_vs_mappo"] = float(
                        last_finals[method][idx] - last_finals[VANILLA_METHOD][idx]
                    )
                per_seed_rows.append(row)

        text_lines.append(f"{stage['task']} | {metric} | common window {start:g}–{stop:g} steps")
        md_lines.extend(
            [
                f"## {metric_label}",
                "",
                f"Common observed window: **{start:,.0f} – {stop:,.0f}** environment steps.",
                "",
                "| Method | Normalized AUC (Mean ± SD) | Δ AUC vs Non-linear MACA | Δ AUC vs Vanilla MAPPO | "
                "Final Return @ Common End (Mean ± SD) | Last Logged Return (Mean ± SD) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )

        for method in methods:
            auc_arr = aucs[method]
            cf_arr = common_finals[method]
            lf_arr = last_finals[method]
            sd_auc = float(auc_arr.std(ddof=1)) if len(seeds) > 1 else 0.0
            sd_cf = float(cf_arr.std(ddof=1)) if len(seeds) > 1 else 0.0
            sd_lf = float(lf_arr.std(ddof=1)) if len(seeds) > 1 else 0.0

            s_row = {
                "task": stage["task"],
                "metric": metric,
                "method": method,
                "label": PLOT_LABELS[method],
                "n_seeds": len(seeds),
                "window_start": start,
                "window_stop": stop,
                "normalized_auc_mean": float(auc_arr.mean()),
                "normalized_auc_sd": sd_auc,
                "common_final_return_mean": float(cf_arr.mean()),
                "common_final_return_sd": sd_cf,
                "last_logged_return_mean": float(lf_arr.mean()),
                "last_logged_return_sd": sd_lf,
            }

            for ref_key, ref_method in (("nonlinear", NONLINEAR_METHOD), ("mappo", VANILLA_METHOD)):
                if ref_method in aucs:
                    d_auc = auc_arr - aucs[ref_method]
                    d_cf = cf_arr - common_finals[ref_method]
                    d_lf = lf_arr - last_finals[ref_method]
                    s_row[f"paired_auc_delta_vs_{ref_key}_mean"] = float(d_auc.mean())
                    s_row[f"paired_auc_delta_vs_{ref_key}_sd"] = (
                        float(d_auc.std(ddof=1)) if len(seeds) > 1 else 0.0
                    )
                    s_row[f"exact_paired_p_auc_vs_{ref_key}"] = (
                        1.0 if method == ref_method else float(exact_paired_pvalue(d_auc))
                    )
                    s_row[f"paired_common_final_delta_vs_{ref_key}_mean"] = float(d_cf.mean())
                    s_row[f"paired_common_final_delta_vs_{ref_key}_sd"] = (
                        float(d_cf.std(ddof=1)) if len(seeds) > 1 else 0.0
                    )
                    s_row[f"paired_last_logged_delta_vs_{ref_key}_mean"] = float(d_lf.mean())
                    s_row[f"paired_last_logged_delta_vs_{ref_key}_sd"] = (
                        float(d_lf.std(ddof=1)) if len(seeds) > 1 else 0.0
                    )

            summary_rows.append(s_row)

            delta_nl_str = (
                "—"
                if method == NONLINEAR_METHOD or NONLINEAR_METHOD not in aucs
                else f"{s_row['paired_auc_delta_vs_nonlinear_mean']:+.4f} ± {s_row['paired_auc_delta_vs_nonlinear_sd']:.4f}"
            )
            delta_mp_str = (
                "—"
                if method == VANILLA_METHOD or VANILLA_METHOD not in aucs
                else f"{s_row['paired_auc_delta_vs_mappo_mean']:+.4f} ± {s_row['paired_auc_delta_vs_mappo_sd']:.4f}"
            )
            md_lines.append(
                f"| {PLOT_LABELS[method]} | {auc_arr.mean():.4f} ± {sd_auc:.4f} | {delta_nl_str} | {delta_mp_str} | "
                f"{cf_arr.mean():.4f} ± {sd_cf:.4f} | {lf_arr.mean():.4f} ± {sd_lf:.4f} |"
            )

            text_lines.append(
                f"  {PLOT_LABELS[method]}: "
                f"AUC {auc_arr.mean():.6f} ± {sd_auc:.6f} | "
                f"Final (common) {cf_arr.mean():.6f} ± {sd_cf:.6f} | "
                f"Final (last logged) {lf_arr.mean():.6f} ± {sd_lf:.6f}"
            )
            if NONLINEAR_METHOD in aucs and method != NONLINEAR_METHOD:
                text_lines.append(
                    f"    vs Non-linear MACA: ΔAUC {s_row['paired_auc_delta_vs_nonlinear_mean']:+.6f} "
                    f"± {s_row['paired_auc_delta_vs_nonlinear_sd']:.6f} "
                    f"(p={s_row['exact_paired_p_auc_vs_nonlinear']:.4f}); "
                    f"ΔFinal(common) {s_row['paired_common_final_delta_vs_nonlinear_mean']:+.6f} "
                    f"± {s_row['paired_common_final_delta_vs_nonlinear_sd']:.6f}"
                )
            if VANILLA_METHOD in aucs and method != VANILLA_METHOD:
                text_lines.append(
                    f"    vs Vanilla MAPPO:   ΔAUC {s_row['paired_auc_delta_vs_mappo_mean']:+.6f} "
                    f"± {s_row['paired_auc_delta_vs_mappo_sd']:.6f} "
                    f"(p={s_row['exact_paired_p_auc_vs_mappo']:.4f}); "
                    f"ΔFinal(common) {s_row['paired_common_final_delta_vs_mappo_mean']:+.6f} "
                    f"± {s_row['paired_common_final_delta_vs_mappo_sd']:.6f}"
                )
            text_lines.append(
                "    Per-seed AUC: "
                + "; ".join(f"seed {s}: {v:.6f}" for s, v in zip(seeds, auc_arr))
            )
            text_lines.append(
                "    Per-seed Final (common): "
                + "; ".join(f"seed {s}: {v:.6f}" for s, v in zip(seeds, cf_arr))
            )
        text_lines.append("")

        md_lines.extend(
            [
                "",
                f"### Per-Seed Breakdown — {metric_label}",
                "",
                "| Method | Seed | Normalized AUC | Final Return @ Common End | Last Logged Return | "
                "Δ AUC vs Non-linear MACA | Δ AUC vs Vanilla MAPPO |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in [r for r in per_seed_rows if r["metric"] == metric]:
            d_nl = f"{row['auc_delta_vs_nonlinear']:+.4f}" if "auc_delta_vs_nonlinear" in row else "—"
            d_mp = f"{row['auc_delta_vs_mappo']:+.4f}" if "auc_delta_vs_mappo" in row else "—"
            md_lines.append(
                f"| {row['label']} | {row['seed']} | {row['normalized_auc']:.4f} | "
                f"{row['common_final_return']:.4f} | {row['last_logged_return']:.4f} | {d_nl} | {d_mp} |"
            )
        md_lines.append("")

    write_csv(output / "auc_and_final_summary.csv", summary_rows)
    write_csv(output / "auc_and_final_per_seed.csv", per_seed_rows)
    write_csv(output / "plots/auc_summary.csv", summary_rows)
    write_csv(output / "plots/auc_per_seed.csv", per_seed_rows)
    (output / "auc_comparisons.txt").write_text("\n".join(text_lines) + "\n")
    (output / "final_and_auc_table.md").write_text("\n".join(md_lines) + "\n")
    return summary_rows, per_seed_rows, "\n".join(text_lines)


def plot_maca_only_comparison(stage, cohorts, output):
    """Plot a direct 2-way comparison of Non-linear MLP MACA vs Linear Mixer MACA."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in stage["seeds"]]
    limit = float(stage["budget_steps"])
    maca_methods = [NONLINEAR_METHOD, LINEAR_METHOD]

    runs = {}
    for method in maca_methods:
        for seed in seeds:
            folder = resolve_result_path(cohorts[method].get(seed, cohorts[method].get(str(seed))))
            runs[method, seed] = json.loads((folder / "metrics.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    seed_fig, seed_axes = plt.subplots(
        2, len(seeds), figsize=(4.5 * len(seeds), 8), sharex=True, sharey=True, squeeze=False
    )

    for row, (metric, title) in enumerate(
        (("return_mean", "Training return"), ("test_return_mean", "Evaluation return"))
    ):
        series = {key: metric_series(metrics, metric) for key, metrics in runs.items()}
        start = max(steps[0] for steps, _ in series.values())
        stop = min(limit, min(steps[-1] for steps, _ in series.values()))
        grid = np.linspace(start, stop, 401)
        ax = axes[row]
        for method in maca_methods:
            values = []
            for col, seed in enumerate(seeds):
                steps, scores = series[method, seed]
                keep = steps <= limit
                values.append(np.interp(grid, steps, scores))
                ax.plot(steps[keep] / 1e6, scores[keep], color=PLOT_COLORS[method], alpha=0.15, lw=0.8)
                seed_axes[row, col].plot(
                    steps[keep] / 1e6,
                    scores[keep],
                    color=PLOT_COLORS[method],
                    lw=1.8,
                    label=PLOT_LABELS[method],
                )
            values = np.stack(values)
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
            ax.plot(grid / 1e6, mean, color=PLOT_COLORS[method], label=PLOT_LABELS[method], lw=2.4)
            ax.fill_between(
                grid / 1e6, mean - std, mean + std, color=PLOT_COLORS[method], alpha=0.15, lw=0
            )
        ax.set(title=title, xlabel="Environment steps (millions)", ylabel="Summed environment return")
        for col, seed in enumerate(seeds):
            seed_axes[row, col].set_title(f"Seed {seed} · {title}", fontsize=11)
            if row == 1:
                seed_axes[row, col].set_xlabel("Environment steps (millions)")
            if col == 0:
                seed_axes[row, col].set_ylabel("Summed environment return")

    for ax in [*axes, *seed_axes.flat]:
        ax.set_xlim(0, limit / 1e6)
        ax.set_ylim(-0.025, 1.025)
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    for current, per_seed in ((fig, False), (seed_fig, True)):
        current.suptitle(
            "LBF 20×20 · 4p · 3f — Non-linear MLP Mixer vs Linear Mixer MACA"
            + (" (Per-seed)" if per_seed else ""),
            fontsize=15.5,
            y=0.98,
        )
        current.legend(
            handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.93),
            ncol=2,
            frameon=False,
            fontsize=10.5,
        )
        detail = (
            "Each column is one matched seed · Original logged points"
            if per_seed
            else f"Mean ±1 sample SD across {len(seeds)} seeds · Faint lines: individual seeds"
        )
        current.text(
            0.5,
            0.025,
            f"{detail} · No smoothing\n{stage['plot_note']} · Display capped at {limit / 1e6:g}M steps",
            ha="center",
            fontsize=9,
            color="#475569",
        )
        current.tight_layout(rect=(0, 0.09, 1, 0.85 if per_seed else 0.82))
        stem = "maca_linear_vs_nonlinear_per_seed" if per_seed else "maca_linear_vs_nonlinear_only"
        for suffix in ("png", "pdf"):
            current.savefig(plots / f"{stem}.{suffix}", dpi=180, facecolor="white")
        plt.close(current)


def plot_eval_panel_figure(stage, cohorts, summary_rows, per_seed_rows, output):
    """Render combined + 4-seed evaluation comparison figure (Mean ± 1 SD and Mean ± 1 SEM)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    output = Path(output)
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in stage["seeds"]]
    limit = float(stage["budget_steps"])
    methods = [NONLINEAR_METHOD, LINEAR_METHOD, VANILLA_METHOD]

    series = {}
    for m in methods:
        for s in seeds:
            folder = resolve_result_path(cohorts[m].get(s, cohorts[m].get(str(s))))
            metrics = json.loads((folder / "metrics.json").read_text())
            series[m, s] = metric_series(metrics, "test_return_mean")

    start = float(max(x[0] for x, _ in series.values()))
    stop = float(min(limit, min(x[-1] for x, _ in series.values())))
    grid = np.linspace(start, stop, 401)

    stats_data = {}
    for m in methods:
        vals_interp = np.stack([np.interp(grid, *series[m, s]) for s in seeds])
        mean = vals_interp.mean(axis=0)
        sd = vals_interp.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
        sem = sd / np.sqrt(len(seeds)) if len(seeds) > 1 else np.zeros_like(mean)
        stats_data[m] = {"mean": mean, "sd": sd, "sem": sem}

    auc_by_method = {
        r["method"]: (r["normalized_auc_mean"], r["normalized_auc_sd"])
        for r in summary_rows
        if r["metric"] == "test_return_mean"
    }
    seed_auc = {
        (r["method"], int(r["seed"])): r
        for r in per_seed_rows
        if r["metric"] == "test_return_mean"
    }

    for band_kind, band_label in (("sd", "1 Sample SD"), ("sem", "1 SEM")):
        fig = plt.figure(figsize=(14, 8.5), dpi=240)
        gs = gridspec.GridSpec(
            2,
            len(seeds),
            figure=fig,
            height_ratios=[1.25, 0.85],
            top=0.86,
            bottom=0.08,
            left=0.07,
            right=0.97,
            hspace=0.42,
            wspace=0.16,
        )
        top_ax = fig.add_subplot(gs[0, :])
        seed_axes = [fig.add_subplot(gs[1, i]) for i in range(len(seeds))]

        fig.suptitle(
            "LBF 20×20 · 4 Players · 3 Foods (Full Sight) — Non-linear MLP vs Linear Mixer MACA",
            fontsize=14,
            fontweight="bold",
            y=0.965,
            color="#0F172A",
        )
        handles = [plt.Line2D([0], [0], color=PLOT_COLORS[m], lw=2.3) for m in methods]
        legend_labels = [
            f"{PLOT_LABELS[m]} (AUC {auc_by_method[m][0]:.3f} ± {auc_by_method[m][1]:.3f})"
            for m in methods
        ]
        fig.legend(
            handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.925),
            ncol=len(methods),
            frameon=False,
            fontsize=9.5,
        )

        top_ax.set_title(
            f"Combined Evaluation Return across {len(seeds)} Seeds (Mean ± {band_label})",
            fontsize=12,
            fontweight="bold",
            pad=10,
            color="#0F172A",
        )
        for m in methods:
            mean = stats_data[m]["mean"]
            band = stats_data[m][band_kind]
            color = PLOT_COLORS[m]
            top_ax.plot(grid / 1e6, mean, color=color, lw=2.3, zorder=4)
            top_ax.fill_between(
                grid / 1e6, mean - band, mean + band, color=color, alpha=0.15, zorder=3, lw=0
            )

        top_ax.set_xlim(0, limit / 1e6)
        top_ax.set_ylim(-0.02, 0.85)
        top_ax.set_xlabel("Environment steps (millions)", fontsize=10, color="#1E293B")
        top_ax.set_ylabel("Evaluation Return", fontsize=10.5, color="#1E293B")
        top_ax.grid(True, linestyle="-", alpha=0.2, color="#94A3B8")
        top_ax.spines[["top", "right"]].set_visible(False)

        for i, s in enumerate(seeds):
            ax = seed_axes[i]
            for m in methods:
                steps, vals = series[m, s]
                keep = steps <= limit
                ax.plot(steps[keep] / 1e6, vals[keep], color=PLOT_COLORS[m], lw=1.7)
            nl_r = seed_auc.get((NONLINEAR_METHOD, s), {})
            lin_r = seed_auc.get((LINEAR_METHOD, s), {})
            delta_vs_nl = lin_r.get("auc_delta_vs_nonlinear", 0.0)
            ax.set_title(
                f"Seed {s}\nLin AUC={lin_r.get('normalized_auc', 0.0):.3f} "
                f"(Δ vs MLP {delta_vs_nl:+.3f})",
                fontsize=9.5,
                color="#0F172A",
            )
            ax.set_xlim(0, limit / 1e6)
            ax.set_ylim(-0.02, 0.85)
            ax.set_xlabel("Steps (M)", fontsize=9)
            if i == 0:
                ax.set_ylabel("Evaluation Return", fontsize=9.5)
            ax.grid(True, linestyle="-", alpha=0.2, color="#94A3B8")
            ax.spines[["top", "right"]].set_visible(False)

        for suffix in ("png", "pdf"):
            fig.savefig(
                plots / f"linear_vs_nonlinear_eval_{band_kind}.{suffix}",
                dpi=240,
                facecolor="white",
            )
        plt.close(fig)


def export_all_comparisons(stage, cohorts, output):
    """Export 3-way plots, 2-way MACA-only plots, panel plots, and final/AUC tables."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison_sources.json").write_text(
        json.dumps({"stage": stage, "cohorts": cohorts, "limit": stage["budget_steps"]}, indent=2)
        + "\n"
    )
    plot_experiment(stage, cohorts, output, limit=stage["budget_steps"])
    plot_maca_only_comparison(stage, cohorts, output)
    summary_rows, per_seed_rows, text_report = compute_final_and_auc_tables(stage, cohorts, output)
    plot_eval_panel_figure(stage, cohorts, summary_rows, per_seed_rows, output)
    return summary_rows, per_seed_rows, text_report


def launch_tmux(args):
    PARENT.mkdir(parents=True, exist_ok=True)
    session = "epymarl-maca"
    if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode:
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fd, log = tempfile.mkstemp(prefix=f"launch_{stamp}_", suffix=".log", dir=PARENT)
    os.close(fd)
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--max-parallel",
        str(args.max_parallel),
    ]
    if args.smoke:
        command.append("--smoke")
    if args.seeds:
        command += ["--seeds", *[str(s) for s in args.seeds]]
    if args.resume:
        command += ["--resume", str(resolve_result_path(args.resume))]
    if args.output:
        command += ["--output", str(args.output.resolve())]
    window = subprocess.check_output(
        [
            "tmux",
            "new-window",
            "-d",
            "-P",
            "-F",
            "#{window_id}",
            "-t",
            session + ":",
            "-n",
            "20x20-linear-mixer",
            "-c",
            str(ROOT),
            f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1",
        ],
        text=True,
    ).strip()
    print(f"Started {session} window {window}; log: {log}\nAttach: tmux attach -t {session}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tmux", action="store_true", help="Run detached in tmux session epymarl-maca")
    parser.add_argument("--dry-run", action="store_true", help="Preview output path and commands without training")
    parser.add_argument("--smoke", action="store_true", help="Short 6k-step integration check")
    parser.add_argument("--resume", type=Path, help="Resume an existing experiment directory")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate plots and AUC tables from completed runs")
    parser.add_argument("--suite", type=Path, help="Experiment directory for --plot-only")
    parser.add_argument("--seeds", nargs="*", type=int, help="Optional subset of seeds (default: 1587 2398 2875 3370)")
    parser.add_argument("--max-parallel", type=int, default=4, help="Maximum concurrent trainers (default: 4)")
    parser.add_argument("--output", type=Path, help="Explicit output directory")
    args = parser.parse_args(argv)

    if args.max_parallel < 1:
        parser.error("Concurrency must be positive")
    if args.dry_run and (args.tmux or args.resume or args.plot_only):
        parser.error("Use --dry-run separately from --tmux, --resume, and --plot-only")

    seeds = [int(s) for s in (args.seeds if args.seeds else SEEDS)]
    if any(s not in PINNED_NONLINEAR_RUNS for s in seeds):
        parser.error(f"Supported seeds are {sorted(PINNED_NONLINEAR_RUNS)}")

    if args.tmux:
        return launch_tmux(args)

    if args.plot_only:
        target = resolve_result_path(args.suite or args.resume or args.output)
        if not target or not (target / "experiment_plan.json").exists():
            parser.error("--plot-only requires --suite <experiment-dir> with experiment_plan.json")
        stage = json.loads((target / "experiment_plan.json").read_text())[0]
        vanilla = verify_pinned_cohort(stage["pinned_vanilla_runs"], "mappo", stage["budget_steps"])
        nonlinear = verify_pinned_cohort(
            stage["pinned_nonlinear_runs"],
            "maca_mappo",
            stage["budget_steps"],
            expected_maca=expected_maca_config(mixer_type="mlp"),
        )
        linear = find_completed_linear_runs(stage)
        if set(linear) != set(stage["seeds"]):
            missing = sorted(set(stage["seeds"]) - set(linear))
            raise RuntimeError(f"Missing completed linear-mixer seeds for --plot-only: {missing}")
        cohorts = {
            VANILLA_METHOD: {str(s): vanilla[s] for s in stage["seeds"]},
            NONLINEAR_METHOD: {str(s): nonlinear[s] for s in stage["seeds"]},
            LINEAR_METHOD: {str(s): linear[s] for s in stage["seeds"]},
        }
        _, _, report_txt = export_all_comparisons(stage, cohorts, target)
        print(report_txt, flush=True)
        return 0

    if args.resume:
        output = resolve_result_path(args.resume)
        stages = json.loads((output / "experiment_plan.json").read_text())
        if (
            len(stages) != 1
            or stages[0].get("method") != LINEAR_METHOD
            or stages[0].get("environment") != ENVIRONMENT
            or stages[0].get("mixer_type") != "linear"
        ):
            parser.error("Resume a matching 20x20 4p3f linear-mixer ablation experiment")
        stage = stages[0]
        if args.smoke and not stage["smoke"]:
            parser.error("Cannot resume a full-budget campaign with --smoke")
        stage["output"] = str(output)
    else:
        preview = make_stage(PARENT / "preview", seeds=seeds, smoke=args.smoke)
        description = describe_jobs(preview["jobs"], [preview["task"]])
        output = (
            args.output.resolve()
            if args.output
            else create_run_directory(PARENT, description, args.dry_run)
        )
        if args.output and not args.dry_run:
            output.mkdir(parents=True, exist_ok=True)
        stage = make_stage(output, seeds=seeds, smoke=args.smoke)

    # Verify native 20x20 4p3f environment rules and pinned completed baselines.
    preflight([stage])
    vanilla_runs = verify_pinned_cohort(stage["pinned_vanilla_runs"], "mappo", stage["budget_steps"])
    nonlinear_runs = verify_pinned_cohort(
        stage["pinned_nonlinear_runs"],
        "maca_mappo",
        stage["budget_steps"],
        expected_maca=expected_maca_config(mixer_type="mlp"),
    )
    already_done = find_completed_linear_runs(stage)

    print(
        f"Output: {output}\n"
        f"Task: {ENVIRONMENT} ({stage['budget_steps']:,} steps, seeds {stage['seeds']})\n"
        f"Reusing completed Non-linear MLP MACA ({NONLINEAR_METHOD}) and Vanilla MAPPO ({VANILLA_METHOD}).\n"
        f"Linear-mixer MACA ({LINEAR_METHOD}): {len(already_done)}/{len(stage['seeds'])} seeds already complete.",
        flush=True,
    )

    if args.dry_run:
        for job in stage["jobs"]:
            print(shlex.join(job["command"]))
        return 0

    with (output / ".campaign.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This campaign is already running")

        (output / "experiment_plan.json").write_text(json.dumps([stage], indent=2) + "\n")
        (output / "commands.json").write_text(json.dumps(stage["jobs"], indent=2) + "\n")

        pending = [
            Job(j["method"], int(j["seed"]), j["command"], int(j["budget_steps"]))
            for j in stage["jobs"]
            if int(j["seed"]) not in already_done
        ]

        def status(**values):
            tmp = output / "campaign_status.tmp"
            tmp.write_text(json.dumps(values, indent=2) + "\n")
            tmp.replace(output / "campaign_status.json")

        print_resources(resources(), args.max_parallel, 10)
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

        def cancel(signum, frame):
            raise KeyboardInterrupt

        for sig in previous:
            signal.signal(sig, cancel)

        try:
            status(
                status="running",
                pending_jobs=len(pending),
                completed_jobs=len(stage["jobs"]) - len(pending),
                max_parallel=args.max_parallel,
            )
            if pending:
                run_pool(pending, output, args.max_parallel)

            completed_linear = find_completed_linear_runs(stage)
            if set(completed_linear) != set(stage["seeds"]):
                missing = sorted(set(stage["seeds"]) - set(completed_linear))
                raise RuntimeError(f"Linear-mixer MACA seeds did not complete: {missing}")

            cohorts = {
                VANILLA_METHOD: {str(s): vanilla_runs[int(s)] for s in stage["seeds"]},
                NONLINEAR_METHOD: {str(s): nonlinear_runs[int(s)] for s in stage["seeds"]},
                LINEAR_METHOD: {str(s): completed_linear[int(s)] for s in stage["seeds"]},
            }
            _, _, report_txt = export_all_comparisons(stage, cohorts, output)
            status(
                status="completed",
                pending_jobs=0,
                completed_jobs=len(stage["jobs"]),
                plots=str(output / "plots/comparison.png"),
                maca_only_plots=str(output / "plots/maca_linear_vs_nonlinear_only.png"),
                eval_panel_plots=str(output / "plots/linear_vs_nonlinear_eval_sd.png"),
                summary_csv=str(output / "auc_and_final_summary.csv"),
                markdown_table=str(output / "final_and_auc_table.md"),
            )
            print("\n" + report_txt, flush=True)
        except BaseException as exc:
            status(
                status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=str(exc),
            )
            if isinstance(exc, KeyboardInterrupt):
                return 130
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
