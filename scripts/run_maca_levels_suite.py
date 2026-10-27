"""Run level-aware MAPPO MACA beta 0.1 on both three-player/two-food tasks."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile

from run_comparison import Job, ROOT, print_resources, resources, run_pool
from experiment_paths import create_run_directory, describe_jobs


SEEDS = (1587, 2398, 2875, 3370)
TASKS = (
    ("8x8_3p2f", "lbforaging:Foraging-8x8-3p-2f-v3", 2_000_000),
    ("10x10_3p2f", "lbforaging:Foraging-10x10-3p-2f-v3", 4_000_000),
)


def jobs_for(output, smoke=False):
    output = Path(output)
    jobs = []
    for task, environment, budget in TASKS:
        for seed in SEEDS[:1] if smoke else SEEDS:
            steps = 6000 if smoke else budget
            name = f"maca_levels_beta_0p1_{task}"
            settings = {
                "seed": seed, "env_args.key": environment, "env_args.time_limit": 50,
                "common_reward": True, "reward_scalarisation": "sum", "t_max": steps,
                "use_cuda": False, "test_nepisode": 10 if smoke else 100,
                "test_interval": 6000 if smoke else 50000,
                "log_interval": 1000 if smoke else 10000,
                "runner_log_interval": 1000 if smoke else 10000,
                "learner_log_interval": 1000 if smoke else 10000,
                "save_model": not smoke, "save_model_interval": 100000,
                "label": output.name, "name": f"{name}_{output.name}",
                "local_results_path": str(output / task), "maca.beta": 0.1,
            }
            command = [sys.executable, "-u", str(ROOT / "src/main.py"),
                       "--config=maca_mappo", "--env-config=gymma", "with"]
            command += [f"{key}={value}" for key, value in settings.items()]
            jobs.append(Job(name, seed, command, steps))
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tmux", action="store_true")
    args = parser.parse_args(argv)
    if args.tmux and args.dry_run:
        parser.error("Use --dry-run separately from --tmux")
    parent = ROOT / "results/level_suite"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if args.tmux:
        subprocess.run(["tmux", "has-session", "-t", "=epymarl-maca"], check=True)
        parent.mkdir(parents=True, exist_ok=True)
        fd, log_name = tempfile.mkstemp(prefix=f"launch_{stamp}_", suffix=".log", dir=parent)
        os.close(fd)
        command = [sys.executable, "-u", str(Path(__file__).resolve())]
        if args.smoke:
            command.append("--smoke")
        shell_command = f"exec {shlex.join(command)} >> {shlex.quote(log_name)} 2>&1"
        window = subprocess.check_output([
            "tmux", "new-window", "-d", "-P", "-F", "#{window_id}",
            "-t", "epymarl-maca:", "-n", "maca-levels-3p2f", "-c", str(ROOT), shell_command,
        ], text=True).strip()
        print(f"Started in epymarl-maca window {window}; console log: {log_name}", flush=True)
        return 0
    preview = jobs_for(parent / "preview", args.smoke)
    description = "levels__" + describe_jobs(preview, [task[0] for task in TASKS])
    output = create_run_directory(parent, description, args.dry_run)
    jobs = jobs_for(output, args.smoke)
    print(f"Suite output: {output}", flush=True)
    print(f"{len(jobs)} jobs in one shared pool; at most eight simultaneous trainers", flush=True)
    if args.dry_run:
        for job in jobs:
            print(shlex.join(job.command), flush=True)
        return 0
    sys.path.insert(0, str(ROOT / "src"))
    import gymnasium as gym
    from maca.config import MACAConfig
    from modules.maca_adapter import state_from_observations
    for _, key, _ in TASKS:
        env = gym.make(key)
        try:
            assert not env.unwrapped.force_coop and env.unwrapped.sight >= env.unwrapped.rows
            obs, _ = env.reset(seed=SEEDS[0])
            state_from_observations(obs, MACAConfig.from_env_name(key))
        finally:
            env.close()
    (output / "commands.json").write_text(json.dumps([vars(job) for job in jobs], indent=2) + "\n")
    print_resources(resources(), min(8, len(jobs)), 10)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    def cancel(signum, frame):
        raise KeyboardInterrupt
    for sig in previous:
        signal.signal(sig, cancel)
    try:
        run_pool(jobs, output, min(8, len(jobs)))
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    print(f"All jobs completed. Results: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
