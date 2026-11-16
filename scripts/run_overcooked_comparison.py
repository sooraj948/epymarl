"""Run four-seed MACA/MAPPO/QMIX comparisons on cramped_room; partial reward by default."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time
import psutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment_paths import create_run_directory
from run_comparison import Job, ROOT, resources, run_pool

SEEDS = (1587, 2398, 2875, 3370)
METHODS = ("maca_mappo", "mappo", "qmix")
MODES = ("sparse", "partial")


def command_for(mode, method, seed, steps, horizon, suite):
    reward = "shaped" if mode == "partial" else "sparse"
    overrides = [
        "env_args.key=cramped_room", f"env_args.time_limit={horizon}",
        f"env_args.reward_type={reward}", "common_reward=True",
        "reward_scalarisation=sum", f"t_max={steps}",
        "test_interval=50000", "test_nepisode=20", "log_interval=50000",
        "runner_log_interval=10000", "learner_log_interval=10000",
        "use_cuda=False", "save_model=True", "save_model_interval=100000",
        f"seed={seed}",
    ]
    if method in {"mappo", "maca_mappo"}:
        overrides += ["lr=0.0005", "entropy_coef=0.01"]
    elif method == "qmix":
        # Keep previous-action inputs disabled for the shared comparison.
        overrides += ["lr=0.0005", "hidden_dim=64", "use_rnn=True",
                      "obs_last_action=False", "target_update_interval_or_tau=200"]
    if method == "maca_mappo":
        overrides += ["maca.beta=0.1", "maca.beta_threshold=-0.01",
                      "maca.beta_ramp=0.35", "maca.score_kind=cumulative_value_mean",
                      "maca.counterfactual_mode=splice"]
        overrides += ["maca.shape_wins=True"]
    identity = hashlib.sha256("\n".join([method, mode, *overrides]).encode()).hexdigest()[:12]
    label = f"overcooked_cramped_{mode}_{method}_s{seed}_{identity}"
    overrides += [f"label={label}", f"local_results_path={suite / 'artifacts'}"]
    return [sys.executable, "-u", str(ROOT / "src/main.py"),
            f"--config={method}", "--env-config=overcooked", "with", *overrides], label


def sacred_run(method, label, layout="cramped_room"):
    directory = ROOT / "results/sacred" / method / layout
    for config_file in directory.glob("*/config.json"):
        try:
            config = json.loads(config_file.read_text())
            if config.get("label") != label:
                continue
            run = json.loads(config_file.with_name("run.json").read_text())
            if run.get("status") == "COMPLETED":
                return config_file.parent
        except (OSError, ValueError):
            continue
    return None


def write_report(suite, planned):
    rows = []
    curves = {}
    modes = list(dict.fromkeys(item["mode"] for item in planned))
    fig, panels = plt.subplots(len(modes), 1, figsize=(10, 4 * len(modes)), squeeze=False)
    axes = list(panels[:, 0])
    colors = {"maca_mappo": "#dc2626", "mappo": "#2563eb", "qmix": "#15803d"}
    for item in planned:
        run = sacred_run(item["method"], item["label"])
        if run is None:
            continue
        try:
            metrics = json.loads((run / "metrics.json").read_text())
            series = metrics.get("test_return_mean") or metrics.get("return_mean")
            points = sorted({float(s): float(v) for s, v in zip(series["steps"], series["values"])}.items())
            if not points:
                continue
            x, y = np.array(points, dtype=float).T
            curves[(item["mode"], item["method"], item["seed"])] = (x, y)
            auc = float(np.trapezoid(y, x)) if len(x) > 1 else 0.0
            normalized = auc / (x[-1] - x[0]) if x[-1] > x[0] else float(y[-1])
            rows.append((item["mode"], item["method"], item["seed"], str(run.relative_to(ROOT)),
                         len(x), x[0], x[-1], y[-1], auc, normalized))
            ax = axes[modes.index(item["mode"])]
            ax.plot(x, y, color=colors[item["method"]], alpha=.45,
                    label=f"{item['method']} s{item['seed']}")
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for ax, mode in zip(axes, modes):
        ax.set(title=f"cramped_room · {mode} common reward", xlabel="Environment steps",
               ylabel="Return (evaluation if available, else training)")
        if ax.lines:
            ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(suite / "return_plot.png", dpi=130)
    plt.close(fig)
    with (suite / "auc_comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("reward_mode", "method", "seed", "sacred_path", "points",
                         "first_step", "last_step", "last_return", "trapezoid_auc", "mean_return_auc"))
        writer.writerows(rows)
    seeds = list(dict.fromkeys(item["seed"] for item in planned))
    for mode in modes:
        fig, panels = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
        for panel, seed in zip(panels.flat, seeds):
            for method in METHODS:
                curve = curves.get((mode, method, seed))
                if curve is None:
                    continue
                x, y = curve
                maca = method == "maca_mappo"
                panel.plot(x / 1e6, y, label=method, color=colors[method],
                           linestyle="--" if maca else "-", marker="o" if maca else None,
                           markevery=5, markersize=4, zorder=4 if maca else 2)
            panel.set(title=f"Seed {seed}", xlabel="Environment steps (millions)",
                      ylabel="Evaluation return")
            panel.grid(alpha=.2)
            if panel.lines:
                panel.legend()
        fig.suptitle(f"cramped_room · {mode} common reward · no smoothing")
        fig.tight_layout()
        fig.savefig(suite / f"{mode}_per_seed.png", dpi=150)
        plt.close(fig)


def check_common_rewards(horizon):
    sys.path.insert(0, str(ROOT / "src"))
    from envs import REGISTRY
    for reward_type in ("sparse", "shaped"):
        env = REGISTRY["overcooked"](key="cramped_room", time_limit=horizon,
            reward_type=reward_type, common_reward=True, reward_scalarisation="sum")
        try:
            env.reset(seed=1)
            _, reward, _, _, info = env.step([4, 4])
            expected = info["sparse_reward" if reward_type == "sparse" else "shaping_reward"]
            assert np.isscalar(reward) and reward == expected
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse-steps", type=int, default=3_000_000)
    parser.add_argument("--partial-steps", type=int, default=3_000_000)
    parser.add_argument("--reward-modes", nargs="+", choices=MODES, default=["partial"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs=4, default=SEEDS)
    parser.add_argument("--output", type=Path, help="Resume an existing suite directory")
    parser.add_argument("--wait-for-pids", type=int, nargs="*", default=[],
                        help="Wait for existing trainers before resuming their suite")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.sparse_steps, args.partial_steps, args.horizon) < 1 or len(set(args.seeds)) != 4:
        parser.error("Budgets and horizon must be positive; provide four distinct seeds")
    if args.output and args.dry_run:
        parser.error("--output and --dry-run cannot be combined")
    budgets = "-".join(f"{args.sparse_steps if mode == 'sparse' else args.partial_steps}{mode}"
                       for mode in args.reward_modes)
    description = f"cramped_room__maca-b0p1+mappo+qmix__reward-norm__{budgets}__4seeds"
    suite = args.output or create_run_directory(ROOT / "results/overcooked_comparison",
                                                description, args.dry_run)
    planned = []
    for mode in args.reward_modes:
        for method in args.methods:
            for seed in args.seeds:
                steps = args.sparse_steps if mode == "sparse" else args.partial_steps
                command, label = command_for(mode, method, seed, steps, args.horizon, suite)
                planned.append({"mode": mode, "method": method, "seed": seed,
                                "budget_steps": steps, "label": label, "command": command})
    print(f"Suite: {suite}; {len(planned)} jobs, four seeds per condition, four concurrent trainers", flush=True)
    if args.dry_run:
        for item in planned:
            print(shlex.join(item["command"]))
        return
    waiting = []
    for pid in args.wait_for_pids:
        try:
            process = psutil.Process(pid)
            command = process.cmdline()
            if not any("src/main.py" in part for part in command) or not any(str(suite) in part for part in command):
                raise ValueError(f"PID {pid} is not a trainer for this suite")
            waiting.append(process)
        except psutil.NoSuchProcess:
            pass
    if waiting:
        print(f"Waiting for existing trainers: {[p.pid for p in waiting]}", flush=True)
    while waiting:
        alive = []
        for process in waiting:
            try:
                if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                    alive.append(process)
            except psutil.NoSuchProcess:
                pass
        waiting = alive
        if waiting:
            time.sleep(5)
    check_common_rewards(args.horizon)
    suite.mkdir(parents=True, exist_ok=True)
    manifest = suite / "commands.json"
    if manifest.exists() and json.loads(manifest.read_text()) != planned:
        raise ValueError("The existing suite manifest differs from this request")
    manifest.write_text(json.dumps(planned, indent=2) + "\n")
    write_report(suite, planned)
    print("Resource ceiling:", {k: resources()[k] for k in ("effective_cpu_cores", "memory_headroom_bytes")}, flush=True)
    for mode in args.reward_modes:
        for method in args.methods:
            stage = [x for x in planned if x["mode"] == mode and x["method"] == method]
            pending = [x for x in stage if sacred_run(method, x["label"]) is None]
            print(f"Stage {mode}/{method}: {len(pending)} pending, {4-len(pending)} reused", flush=True)
            if pending:
                jobs = [Job(f"{mode}_{method}", x["seed"], x["command"], x["budget_steps"]) for x in pending]
                run_pool(jobs, suite / "logs" / mode / method, parallel=4,
                         on_complete=lambda _: write_report(suite, planned))
            write_report(suite, planned)
    print("All stages complete; plots and AUC table updated.", flush=True)


if __name__ == "__main__":
    main()
