"""Launch MACA (splice + cumulative_value_mean) on native SMAC 3m and 2s3z (dense and sparse)."""
import argparse
import csv
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path
from run_comparison import Job, resources, run_pool
from run_smac_baselines import ROOT, completed, effective_config, jobs_for, write_auc_summary
from run_smac_benchmark import DEFAULT_SEEDS, benchmark_jobs, pool_limit, preflight

DEFAULT_DENSE_STEPS = 2050000
DEFAULT_SPARSE_STEPS = 4000000


def parse_duration_seconds(text):
    """Parse duration strings like '90m', '2h30m', '3600', '1.5h' into seconds."""
    raw = str(text).strip().lower()
    if not raw:
        raise ValueError("Empty duration")
    if re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return float(raw)
    pattern = re.compile(r"^\s*(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s)?\s*$")
    match = pattern.match(raw)
    if not match or not any(match.groups()):
        raise ValueError(f"Invalid duration '{text}'; use e.g. '2h', '90m', '1h30m', or seconds")
    hours, minutes, seconds = (float(g) if g else 0.0 for g in match.groups())
    return hours * 3600.0 + minutes * 60.0 + seconds


def parse_start_at(text, now=None):
    """Parse 'HH:MM', 'HH:MM:SS', or 'YYYY-MM-DD HH:MM[:SS]' into a target local datetime."""
    now = now or datetime.now()
    raw = str(text).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            target = datetime.strptime(raw, fmt)
            if target <= now:
                raise ValueError(f"Requested --start-at '{raw}' is already in the past (now: {now:%Y-%m-%d %H:%M:%S})")
            return target
        except ValueError as exc:
            if "already in the past" in str(exc):
                raise
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            parsed = datetime.strptime(raw, fmt).time()
            target = datetime.combine(now.date(), parsed)
            if target <= now:
                target += timedelta(days=1)
            return target
        except ValueError:
            continue
    raise ValueError(f"Invalid --start-at '{raw}'; use 'HH:MM' or 'YYYY-MM-DD HH:MM'")


def active_baseline_pids():
    """Return PIDs of currently running run_smac_benchmark.py processes."""
    result = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, check=False)
    pids = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and "run_smac_benchmark.py" in parts[1]:
            try:
                pid = int(parts[0])
                if pid != os.getpid():
                    pids.append(pid)
            except ValueError:
                continue
    return sorted(pids)


def wait_until_scheduled(args):
    """Wait for --start-at, --delay, and/or --wait-for-baselines before launching trainers."""
    if args.start_at:
        target = parse_start_at(args.start_at)
        remaining = (target - datetime.now()).total_seconds()
        print(f"Scheduled start at {target:%Y-%m-%d %H:%M:%S} local time ({remaining / 60:.1f} min from now).",
              flush=True)
        while True:
            rem = (target - datetime.now()).total_seconds()
            if rem <= 0:
                break
            time.sleep(min(rem, 30.0))
    if args.delay:
        seconds = parse_duration_seconds(args.delay)
        target = datetime.now() + timedelta(seconds=seconds)
        print(f"Delaying start by {seconds:.0f}s (until {target:%Y-%m-%d %H:%M:%S} local time).", flush=True)
        end_monotonic = time.monotonic() + seconds
        while True:
            rem = end_monotonic - time.monotonic()
            if rem <= 0:
                break
            time.sleep(min(rem, 30.0))
    if args.wait_for_baselines:
        pids = active_baseline_pids()
        if pids:
            print(f"Waiting for active run_smac_benchmark.py PIDs {pids} to finish...", flush=True)
            while True:
                pids = active_baseline_pids()
                if not pids:
                    print("All active run_smac_benchmark.py processes finished.", flush=True)
                    break
                time.sleep(30.0)


def steps_for_mode(args, reward_mode):
    if args.steps is not None:
        return args.steps
    if getattr(args, "smoke", False):
        return 240
    return args.sparse_steps if reward_mode == "sparse" else args.dense_steps


def maca_jobs(args):
    """Build MACA splice + cumulative_value_mean jobs across requested reward modes and maps."""
    smoke = getattr(args, "smoke", False)
    all_jobs = []
    for reward_mode in args.reward_modes:
        steps = steps_for_mode(args, reward_mode)
        mode_jobs = jobs_for(SimpleNamespace(
            envs=["sc2"], maps=args.maps, algorithms=["maca_mappo_smac"],
            seeds=args.seeds, steps=steps, smoke=smoke,
        ))
        for job in mode_jobs:
            command = [arg.replace("use_cuda=False", "use_cuda=True") if args.device == "cuda" else arg
                       for arg in job["command"]]
            if smoke:
                command = ["buffer_size=2" if arg.startswith("buffer_size=") else arg for arg in command]
            else:
                command = ["log_interval=50000" if arg.startswith("log_interval=") else arg for arg in command]
            command.append("env_args.game_version='4.10'")
            if reward_mode == "sparse":
                command.extend(["env_args.reward_sparse=True", "env_args.reward_scale=False"])
            maca_overrides = [
                f"maca.counterfactual_mode={args.counterfactual_mode}",
                f"maca.score_kind={args.score_kind}",
                f"maca.return_sign_switch={args.return_sign_switch}",
                f"maca.beta={args.beta}",
                f"maca.beta_threshold={args.beta_threshold}",
                f"maca.beta_ramp={args.beta_ramp}",
                f"maca.reward_standardization={args.reward_standardization}",
            ]
            if smoke:
                maca_overrides.extend(["maca.n_samples=2", "maca.fit_freq=2", "maca.mixer_epochs=1"])
            command.extend(maca_overrides)
            job["reward_mode"] = reward_mode
            job["command"] = command
            job["config"] = effective_config(command)
            identity = dict(
                config=job["config"],
                sc2path=os.environ.get("SC2PATH", str(ROOT / "3rdparty/StarCraftII")),
            )
            job["key"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
            all_jobs.append(job)
    return all_jobs


def reference_mappo_jobs(args):
    """Build matching vanilla MAPPO jobs so completed baseline runs are reused in plots/AUC tables."""
    refs = []
    for reward_mode in args.reward_modes:
        steps = steps_for_mode(args, reward_mode)
        for device in dict.fromkeys([args.device, "cpu"]):
            jobs = benchmark_jobs(SimpleNamespace(
                maps=args.maps, algorithms=["mappo"], reward_mode=reward_mode,
                seeds=args.seeds, steps=steps, device=device,
            ))
            for job in jobs:
                job["reward_mode"] = reward_mode
                refs.append(job)
    # Deduplicate by (reward_mode, map, seed), preferring a completed run if one exists on either device.
    chosen = {}
    for job in refs:
        slot = (job["reward_mode"], job["map"], job["seed"])
        if slot not in chosen or (completed(chosen[slot]) is None and completed(job) is not None):
            chosen[slot] = job
    return list(chosen.values())


def plot_maca_comparison(maca_job_list, ref_job_list, output):
    """Generate combined and per-reward-mode learning curves and AUC comparison tables."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    combined_jobs = []
    for job in ref_job_list + maca_job_list:
        tagged = dict(job)
        tagged["env"] = f"sc2-{job['reward_mode']}"
        combined_jobs.append(tagged)

    rows = []
    curves = {}
    tasks = sorted({(job["env"], job["map"]) for job in combined_jobs})
    fig, axes = plt.subplots(len(tasks), 2, figsize=(13, 4.2 * max(1, len(tasks))), squeeze=False)
    colors = {"mappo": "#2563eb", "maca_mappo_smac": "#dc2626"}

    for job in combined_jobs:
        run = completed(job)
        if run is None:
            continue
        metrics_file = run / "metrics.json"
        if not metrics_file.exists():
            continue
        metrics = json.loads(metrics_file.read_text())
        for column, metric in enumerate(("test_return_mean", "test_battle_won_mean")):
            series = metrics.get(metric)
            if not series or len(series["steps"]) < 2:
                continue
            x, y = np.array(series["steps"]), np.array(series["values"])
            if not np.isfinite(y).all():
                raise ValueError(f"Non-finite evaluation values: {run}")
            curves.setdefault((job["env"], job["map"], metric), []).append((job, x, y))
            ax = axes[tasks.index((job["env"], job["map"]))][column]
            color = colors.get(job["method"], None)
            ax.plot(x, y, alpha=0.35, linewidth=1.2, color=color,
                    label=f"{job['method']} s{job['seed']}")
            area = float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))
            rows.append(dict(
                env=job["env"], reward_mode=job["reward_mode"], map=job["map"],
                algorithm=job["method"], seed=job["seed"], metric=metric,
                first_step=int(x[0]), last_step=int(x[-1]), auc=area,
                mean_over_observed_steps=area / (x[-1] - x[0]),
                final=float(y[-1]), sacred_path=str(run),
            ))

    # Overlay mean +/- SD across completed seeds when >= 2 seeds are available
    for (env_label, map_name, metric), series in curves.items():
        row_idx = tasks.index((env_label, map_name))
        col_idx = 0 if metric == "test_return_mean" else 1
        ax = axes[row_idx][col_idx]
        for method in sorted({j["method"] for j, _, _ in series}):
            m_series = [(j, x, y) for j, x, y in series if j["method"] == method]
            if len(m_series) < 2:
                continue
            start = max(x[0] for _, x, _ in m_series)
            stop = min(min(x[-1], j["budget_steps"]) for j, x, _ in m_series)
            if stop <= start:
                continue
            grid = np.unique(np.concatenate([
                np.r_[start, x[(x > start) & (x < stop)], stop] for _, x, _ in m_series
            ]))
            interp = np.stack([np.interp(grid, x, y) for _, x, y in m_series], axis=0)
            mean = interp.mean(axis=0)
            sd = interp.std(axis=0, ddof=1)
            color = colors.get(method, None)
            ax.plot(grid, mean, linewidth=2.4, color=color, label=f"{method} mean (n={len(m_series)})")
            ax.fill_between(grid, mean - sd, mean + sd, color=color, alpha=0.15)

    for task, pair in zip(tasks, axes):
        for metric, ax in zip(("return", "win rate"), pair):
            ax.set(title=f"{task[0]} / {task[1]}: {metric}", xlabel="environment steps")
            ax.grid(True, alpha=0.25)
            if ax.lines:
                ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)

    fields = ["env", "reward_mode", "map", "algorithm", "seed", "metric", "first_step", "last_step",
              "auc", "mean_over_observed_steps", "final", "sacred_path"]
    with (output / "auc.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    write_auc_summary(curves, output)

    # Also write per-reward-mode subdirectories for clean separation
    for mode in sorted({j["reward_mode"] for j in combined_jobs}):
        mode_dir = output / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        mode_curves = {k: v for k, v in curves.items() if k[0] == f"sc2-{mode}"}
        mode_rows = [r for r in rows if r["reward_mode"] == mode]
        with (mode_dir / "auc.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(mode_rows)
        write_auc_summary(mode_curves, mode_dir)


def launch_in_tmux(args, parent):
    parent.mkdir(parents=True, exist_ok=True)
    session = args.tmux_session
    if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode != 0:
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    fd, log_path = tempfile.mkstemp(prefix=f"launch_smac_maca_{stamp}_", suffix=".log", dir=parent)
    os.close(fd)

    forwarded = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--maps", *args.maps,
        "--reward-modes", *args.reward_modes,
        "--seeds", *(str(s) for s in args.seeds),
        "--dense-steps", str(args.dense_steps),
        "--sparse-steps", str(args.sparse_steps),
        "--max-parallel", str(args.max_parallel),
        "--device", args.device,
        "--beta", str(args.beta),
        "--beta-threshold", str(args.beta_threshold),
        "--beta-ramp", str(args.beta_ramp),
        "--score-kind", args.score_kind,
        "--counterfactual-mode", args.counterfactual_mode,
        "--reward-standardization", args.reward_standardization,
    ]
    if args.steps is not None:
        forwarded += ["--steps", str(args.steps)]
    if args.return_sign_switch:
        forwarded.append("--return-sign-switch")
    if args.output:
        forwarded += ["--output", str(resolve_result_path(args.output))]
    if args.start_at:
        forwarded += ["--start-at", args.start_at]
    if args.delay:
        forwarded += ["--delay", args.delay]
    if args.wait_for_baselines:
        forwarded.append("--wait-for-baselines")
    if args.smoke:
        forwarded.append("--smoke")

    window_name = args.tmux_window
    shell_cmd = f"exec {shlex.join(forwarded)} >> {shlex.quote(log_path)} 2>&1"
    window = subprocess.check_output([
        "tmux", "new-window", "-d", "-P", "-F", "#{window_index}:#{window_name}",
        "-t", session + ":", "-n", window_name, "-c", str(ROOT), shell_cmd,
    ], text=True).strip()
    win_target = f"{session}:{window.split(':', 1)[0]}"
    subprocess.run(["tmux", "set-option", "-w", "-t", win_target, "remain-on-exit", "on"], check=False)
    print(f"Started tmux window {session}:{window}", flush=True)
    print(f"Launcher log: {log_path}", flush=True)
    print(f"Attach with: tmux attach -t {session} \\; select-window -t {win_target}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", nargs="+", choices=["3m", "2s3z"], default=["3m", "2s3z"])
    parser.add_argument("--reward-modes", nargs="+", choices=["dense", "sparse"], default=["dense", "sparse"],
                        help="Run dense (2.05M default), sparse (+1/-1 terminal, 4M default), or both")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--dense-steps", type=int, default=DEFAULT_DENSE_STEPS)
    parser.add_argument("--sparse-steps", type=int, default=DEFAULT_SPARSE_STEPS)
    parser.add_argument("--steps", type=int, default=None,
                        help="Optional single step budget overriding both --dense-steps and --sparse-steps")
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--beta-threshold", type=float, default=-0.01)
    parser.add_argument("--beta-ramp", type=float, default=0.35)
    parser.add_argument("--score-kind", choices=["cumulative_value_mean", "negative_mean_gae",
                                                 "mean_value", "initial_td_mean"],
                        default="cumulative_value_mean")
    parser.add_argument("--counterfactual-mode", choices=["splice"], default="splice")
    parser.add_argument("--return-sign-switch", action="store_true", default=False)
    parser.add_argument("--reward-standardization", choices=["environment", "shaped"], default="environment")
    parser.add_argument("--tmux", action="store_true", help="Launch in a detached tmux window")
    parser.add_argument("--tmux-session", default="epymarl-maca")
    parser.add_argument("--tmux-window", default="smac-maca-cumv")
    parser.add_argument("--start-at", type=str, default=None,
                        help="Schedule start at local time 'HH:MM' or 'YYYY-MM-DD HH:MM'")
    parser.add_argument("--delay", type=str, default=None,
                        help="Delay start by duration, e.g. '2h', '90m', '1h30m'")
    parser.add_argument("--wait-for-baselines", action="store_true",
                        help="Wait for active run_smac_benchmark.py processes to exit before starting")
    parser.add_argument("--output", type=Path, help="Existing suite directory to resume")
    parser.add_argument("--smoke", action="store_true", help="Short integration smoke check (240 steps, batch_size=2)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.dense_steps <= 0 or args.sparse_steps <= 0 or (args.steps is not None and args.steps <= 0):
        parser.error("Step budgets must be positive")
    if args.max_parallel <= 0:
        parser.error("--max-parallel must be positive")
    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.maps)) != len(args.maps)
            or len(set(args.reward_modes)) != len(args.reward_modes)):
        parser.error("Maps, reward modes, and seeds must be unique")
    if args.dry_run and args.tmux:
        parser.error("Use --dry-run separately from --tmux")
    if args.start_at:
        parse_start_at(args.start_at)
    if args.delay:
        parse_duration_seconds(args.delay)

    parent = ROOT / "results/smac_maca"
    if args.tmux:
        return launch_in_tmux(args, parent)

    jobs = maca_jobs(args)
    ref_jobs = reference_mappo_jobs(args)
    mode_tag = "+".join(args.reward_modes)
    task_name = f"smac-{mode_tag}-{'+'.join(args.maps)}"
    score_tag = "cumv" if args.score_kind == "cumulative_value_mean" else args.score_kind.replace("_", "-")
    beta_tag = str(args.beta).replace(".", "p")
    descriptive_jobs = [dict(j, method=f"maca-splice-{score_tag}-b{beta_tag}") for j in jobs]
    description = describe_jobs(descriptive_jobs, [task_name])
    output = resolve_result_path(args.output) if args.output else create_run_directory(
        parent, description, dry_run=True)

    snapshot = resources()
    parallel = min(len(jobs), pool_limit(snapshot, args.max_parallel))
    print(f"{len(jobs)} MACA runs ({mode_tag}; maps={','.join(args.maps)}; score={args.score_kind}; "
          f"beta={args.beta}); up to {parallel} concurrent trainers; device={args.device}", flush=True)
    print(f"Output: {output}", flush=True)

    if args.dry_run:
        if args.start_at:
            print(f"# Scheduled start-at: {parse_start_at(args.start_at):%Y-%m-%d %H:%M:%S}")
        if args.delay:
            print(f"# Scheduled delay: {parse_duration_seconds(args.delay):.0f}s")
        if args.wait_for_baselines:
            print(f"# Wait for baseline PIDs: {active_baseline_pids()}")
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
        preflight(args)
        snapshot = resources()
        parallel = min(len(jobs), pool_limit(snapshot, args.max_parallel))
        (output / "resources.json").write_text(json.dumps(dict(
            resources=snapshot, parallel=parallel, device=args.device,
        ), indent=2) + "\n")

        statuses = {}
        pending, lookup = [], {}
        for job in jobs:
            key = job["key"]
            existing = completed(job)
            statuses[key] = dict(
                env="sc2", reward_mode=job["reward_mode"], map=job["map"],
                method=job["method"], score_kind=args.score_kind, beta=args.beta,
                seed=job["seed"], status="reused" if existing else "pending",
                sacred_path=str(existing) if existing else None,
            )
            if existing:
                continue
            method_id = f"{job['reward_mode']}_{job['map']}_{job['method']}_{key}"
            command = job["command"] + ["label=smac_baseline_" + key, f"local_results_path={output}"]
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
            plot_maca_comparison(jobs, reference_mappo_jobs(args), output)

        def cancel(signum, frame):
            raise KeyboardInterrupt

        previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
        save_status()
        plot_maca_comparison(jobs, ref_jobs, output)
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
            plot_maca_comparison(jobs, reference_mappo_jobs(args), output)

    print(f"Results: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
