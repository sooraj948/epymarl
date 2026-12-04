"""MAPPO, QMIX and MACA-MAPPO on SMAClite (2s3z, 3s5z) with the kill-only ("pseudo-sparse") reward.

Reward (env_args.reward_kill_only=True, see src/envs/smaclite_wrapper.py): REWARD_KILL (10) per
enemy killed + REWARD_WIN (200) on victory; no HP/shield damage reward. Scaled so a flawless win
sums to 20, matching native SMAC kill-only. Uses C++ RVO2 collision avoidance (use_cpp_rvo2=True).
Jobs are queued algorithm-major in the order given by --algorithms (default mappo, qmix, maca)
and run --max-parallel at a time.
"""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path
from run_comparison import Job, resources, run_pool
from run_smac_baselines import ROOT, completed, effective_config, jobs_for, write_auc_summary
from run_smac_benchmark import DEFAULT_SEEDS
from run_smac_maca import parse_duration_seconds, parse_start_at, wait_until_scheduled

DEFAULT_STEPS = 5000000
ALGORITHMS = {"mappo": "mappo", "qmix": "qmix", "maca": "maca_mappo_smac", "coma": "coma"}
COLORS = {"mappo": "#2563eb", "qmix": "#16a34a", "maca_mappo_smac": "#dc2626", "coma": "#6b7280"}
LABELS = {"mappo": "MAPPO", "qmix": "QMIX", "maca_mappo_smac": "MACA-MAPPO", "coma": "COMA"}
SMACLITE_MAPS = [
    "2s3z", "3s5z", "3s5z_vs_3s6z", "10m_vs_11m", "27m_vs_30m",
    "mmm", "mmm2", "2c_vs_64zg", "bane_vs_bane", "corridor",
    "2s_vs_1sc", "3s_vs_5z",
]


def smaclite_pool_limit(snapshot, requested):
    """Estimate safe concurrent SMAClite trainer count from host CPU and RAM."""
    cpu = max(1, int(snapshot["effective_cpu_cores"]) // 4)
    memory = max(1, int(snapshot["memory_headroom_bytes"]) // (4 * 1024**3))
    return min(requested, cpu, memory)


def preflight_smaclite(args):
    """Verify SMAClite, C++ RVO2, map specs, local sockets, and optional CUDA."""
    import gymnasium as gym
    import rvo2  # noqa: F401
    import smaclite  # noqa: F401

    if not hasattr(rvo2.PyRVOSimulator, "resetAgents"):
        raise RuntimeError("Installed rvo2 lacks SMAClite extensions (resetAgents); install uoe-agents/SMAClite-Python-RVO2")
    for name in args.maps:
        gym.spec(f"smaclite/{name}-v0")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use --device cpu or select a GPU host")


def killreward_jobs(args):
    """Algorithm-major job list (all maps/seeds of the first algorithm come first)."""
    smoke = getattr(args, "smoke", False)
    jobs = []
    for name in args.algorithms:
        method = ALGORITHMS[name]
        for job in jobs_for(SimpleNamespace(envs=["smaclite"], maps=args.maps, algorithms=[method],
                                            seeds=args.seeds, steps=args.steps, smoke=smoke)):
            command = ["--env-config=smaclite_killreward" if a == "--env-config=smaclite" else a for a in job["command"]]
            if args.device == "cuda":
                command = [a.replace("use_cuda=False", "use_cuda=True") for a in command]
            if not smoke:
                command = ["log_interval=50000" if a.startswith("log_interval=") else a for a in command]
            elif method == "maca_mappo_smac":
                command = ["buffer_size=2" if a.startswith("buffer_size=") else a for a in command]
            command += ["env_args.use_cpp_rvo2=True", "env_args.reward_kill_only=True"]
            if method == "maca_mappo_smac":
                command += [
                    "maca.counterfactual_mode=splice",
                    f"maca.score_kind={args.score_kind}",
                    "maca.return_sign_switch=False",
                    f"maca.beta={args.beta}",
                    f"maca.beta_threshold={args.beta_threshold}",
                    f"maca.beta_ramp={args.beta_ramp}",
                    "maca.reward_standardization=environment",
                ]
                if smoke:
                    command += ["maca.n_samples=2", "maca.fit_freq=2", "maca.mixer_epochs=1"]
            job["command"] = command
            job["config"] = effective_config(command)
            identity = dict(config=job["config"])
            job["key"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
            job["reward_mode"] = "killonly"
            jobs.append(job)
    return jobs


def load_curves(jobs):
    curves = {}
    for job in jobs:
        run = completed(job)
        if run is None or not (run / "metrics.json").exists():
            continue
        metrics = json.loads((run / "metrics.json").read_text())
        for metric in ("test_return_mean", "test_battle_won_mean"):
            series = metrics.get(metric)
            if series and len(series["steps"]) >= 2:
                x, y = np.array(series["steps"], float), np.array(series["values"], float)
                curves.setdefault(("smaclite-killonly", job["map"], metric), []).append((job, x, y))
    return curves


def plot_results(jobs, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = load_curves(jobs)
    maps = list(dict.fromkeys(job["map"] for job in jobs))
    methods = list(dict.fromkeys(job["method"] for job in jobs))
    seeds = list(dict.fromkeys(job["seed"] for job in jobs))
    budget = max(job["budget_steps"] for job in jobs)

    # Mean +/- SD per algorithm.
    fig, axes = plt.subplots(len(maps), 2, figsize=(13, 4.3 * len(maps)), squeeze=False)
    for r, map_name in enumerate(maps):
        for c, (metric, title) in enumerate((("test_return_mean", "test return"),
                                             ("test_battle_won_mean", "test win rate"))):
            ax = axes[r][c]
            for method in methods:
                group = [(x, y) for job, x, y in curves.get(("smaclite-killonly", map_name, metric), [])
                         if job["method"] == method]
                if not group:
                    continue
                stop = min(x[-1] for x, _ in group)
                grid = np.linspace(0, stop, 200)
                interp = np.stack([np.interp(grid, x, y) for x, y in group])
                mean, sd = interp.mean(0), interp.std(0)
                ax.plot(grid, mean, color=COLORS.get(method), linewidth=2,
                        label=f"{LABELS.get(method, method)} (n={len(group)})")
                ax.fill_between(grid, mean - sd, mean + sd, color=COLORS.get(method), alpha=0.15)
            ax.set(title=f"smaclite kill-only / {map_name}: {title}", xlabel="environment steps", xlim=(0, budget))
            ax.grid(True, alpha=0.25)
            if ax.lines:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)

    # One subplot per seed (win rate), rows = maps.
    fig, axes = plt.subplots(len(maps), len(seeds), figsize=(4.5 * len(seeds), 3.8 * len(maps)),
                             squeeze=False, sharex=True, sharey=True)
    for r, map_name in enumerate(maps):
        for c, seed in enumerate(seeds):
            ax = axes[r][c]
            for job, x, y in curves.get(("smaclite-killonly", map_name, "test_battle_won_mean"), []):
                if job["seed"] == seed:
                    ax.plot(x, y, color=COLORS.get(job["method"]), label=LABELS.get(job["method"], job["method"]))
            ax.set(title=f"{map_name} seed {seed}", xlim=(0, budget), ylim=(-0.02, 1.02))
            ax.grid(True, alpha=0.25)
            if ax.lines and c == len(seeds) - 1:
                ax.legend(fontsize=7)
    fig.supxlabel("environment steps")
    fig.supylabel("test win rate")
    fig.tight_layout()
    fig.savefig(output / "per_seed_win_rate.png", dpi=150)
    plt.close(fig)

    rows = []
    for (_, map_name, metric), series in curves.items():
        for job, x, y in series:
            area = float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))
            rows.append(dict(map=map_name, algorithm=job["method"], seed=job["seed"], metric=metric,
                             first_step=int(x[0]), last_step=int(x[-1]), auc=area,
                             mean_over_observed_steps=area / (x[-1] - x[0]), final=float(y[-1])))
    with (output / "auc.csv").open("w") as stream:
        writer = csv.DictWriter(stream, ["map", "algorithm", "seed", "metric", "first_step", "last_step",
                                         "auc", "mean_over_observed_steps", "final"])
        writer.writeheader()
        writer.writerows(rows)
    write_auc_summary(curves, output)


def launch_in_tmux(args, parent):
    parent.mkdir(parents=True, exist_ok=True)
    session = args.tmux_session
    if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode != 0:
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    fd, log_path = tempfile.mkstemp(prefix=f"launch_smaclite_killreward_{stamp}_", suffix=".log", dir=parent)
    os.close(fd)
    forwarded = [sys.executable, "-u", str(Path(__file__).resolve()),
                 "--algorithms", *args.algorithms, "--maps", *args.maps,
                 "--seeds", *(str(s) for s in args.seeds), "--steps", str(args.steps),
                 "--max-parallel", str(args.max_parallel), "--device", args.device,
                 "--beta", str(args.beta), "--beta-threshold", str(args.beta_threshold),
                 "--beta-ramp", str(args.beta_ramp), "--score-kind", args.score_kind]
    if args.output:
        forwarded += ["--output", str(resolve_result_path(args.output))]
    if args.start_at:
        forwarded += ["--start-at", args.start_at]
    if args.delay:
        forwarded += ["--delay", args.delay]
    if args.smoke:
        forwarded.append("--smoke")
    shell_cmd = f"exec {shlex.join(forwarded)} >> {shlex.quote(log_path)} 2>&1"
    window = subprocess.check_output([
        "tmux", "new-window", "-d", "-P", "-F", "#{window_index}:#{window_name}",
        "-t", session + ":", "-n", args.tmux_window, "-c", str(ROOT), shell_cmd,
    ], text=True).strip()
    target = f"{session}:{window.split(':', 1)[0]}"
    subprocess.run(["tmux", "set-option", "-w", "-t", target, "remain-on-exit", "on"], check=False)
    print(f"Started tmux window {session}:{window}", flush=True)
    print(f"Launcher log: {log_path}", flush=True)
    print(f"Attach with: tmux attach -t {session} \\; select-window -t {target}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithms", nargs="+", choices=list(ALGORITHMS), default=["mappo", "qmix", "maca"],
                        help="Queue order (algorithm-major)")
    parser.add_argument("--maps", nargs="+", choices=SMACLITE_MAPS, default=["2s3z", "3s5z"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--steps", type=int, default=None, help=f"Default {DEFAULT_STEPS} (240 with --smoke)")
    parser.add_argument("--max-parallel", type=int, default=6)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--beta-threshold", type=float, default=-0.01)
    parser.add_argument("--beta-ramp", type=float, default=0.35)
    parser.add_argument("--score-kind", default="cumulative_value_mean",
                        choices=["cumulative_value_mean", "negative_mean_gae", "mean_value", "initial_td_mean"])
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--tmux-session", default="epymarl-maca")
    parser.add_argument("--tmux-window", default="smaclite-killreward")
    parser.add_argument("--start-at", help="Local time 'HH:MM' or 'YYYY-MM-DD HH:MM'")
    parser.add_argument("--delay", help="e.g. '2h', '90m'")
    parser.add_argument("--output", type=Path, help="Existing suite directory to resume")
    parser.add_argument("--smoke", action="store_true", help="240 steps, tiny batches")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate plots/AUC for --output and exit")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.steps = args.steps if args.steps is not None else (240 if args.smoke else DEFAULT_STEPS)
    args.wait_for_baselines = False
    if args.steps <= 0 or args.max_parallel <= 0:
        parser.error("--steps and --max-parallel must be positive")
    if any(len(set(v)) != len(v) for v in (args.algorithms, args.maps, args.seeds)):
        parser.error("Algorithms, maps and seeds must be unique")
    if args.dry_run and args.tmux:
        parser.error("Use --dry-run separately from --tmux")
    if args.start_at:
        parse_start_at(args.start_at)
    if args.delay:
        parse_duration_seconds(args.delay)

    parent = ROOT / "results/smaclite_killreward"
    if args.tmux:
        return launch_in_tmux(args, parent)

    jobs = killreward_jobs(args)
    task = f"smaclite-killonly-{'+'.join(args.maps)}"
    description = describe_jobs([dict(j, method=j["method"].replace("_smac", "")) for j in jobs], [task])
    output = resolve_result_path(args.output) if args.output else create_run_directory(parent, description, dry_run=True)
    if args.plot_only:
        plot_results(jobs, output)
        print(f"Plots: {output}")
        return 0
    parallel = min(len(jobs), smaclite_pool_limit(resources(), args.max_parallel))
    print(f"{len(jobs)} runs ({', '.join(args.algorithms)}; maps={','.join(args.maps)}; "
          f"seeds={len(args.seeds)}; {args.steps:,} steps); up to {parallel} concurrent trainers", flush=True)
    print(f"Output: {output}", flush=True)
    if args.dry_run:
        for job in jobs:
            print(shlex.join(job["command"]))
        return 0

    if args.output is None:
        output = create_run_directory(parent, description)
        print(f"Created: {output}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".launcher.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / "commands.json"
        if manifest.exists() and json.loads(manifest.read_text()) != jobs:
            raise ValueError("Resume options/configs differ from commands.json; supply the original settings")
        manifest.write_text(json.dumps(jobs, indent=2) + "\n")

        wait_until_scheduled(args)
        preflight_smaclite(args)
        snapshot = resources()
        parallel = min(len(jobs), smaclite_pool_limit(snapshot, args.max_parallel))
        (output / "resources.json").write_text(json.dumps(dict(resources=snapshot, parallel=parallel), indent=2) + "\n")

        statuses, pending, lookup = {}, [], {}
        for job in jobs:
            existing = completed(job)
            statuses[job["key"]] = dict(map=job["map"], method=job["method"], seed=job["seed"],
                                        status="reused" if existing else "pending",
                                        sacred_path=str(existing) if existing else None)
            if existing:
                continue
            method_id = f"{job['map']}_{job['method']}_{job['key']}"
            command = job["command"] + ["label=smac_baseline_" + job["key"], f"local_results_path={output}"]
            pending.append(Job(method_id, job["seed"], command, job["budget_steps"]))
            lookup[method_id] = job

        def save_status():
            (output / "status.json").write_text(json.dumps(list(statuses.values()), indent=2) + "\n")

        def on_complete(pool_job):
            job = lookup[pool_job.method]
            run = completed(job)
            if run is None:
                raise RuntimeError(f"Trainer exited without completed Sacred record: {pool_job.method}")
            statuses[job["key"]].update(status="completed", sacred_path=str(run))
            save_status()
            plot_results(jobs, output)

        def cancel(signum, frame):
            raise KeyboardInterrupt

        previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
        save_status()
        try:
            if pending:
                run_pool(pending, output, parallel, on_complete=on_complete)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            for row in statuses.values():
                if row["status"] == "pending":
                    row["status"] = "incomplete"
            save_status()
            plot_results(jobs, output)
    print(f"Results: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

