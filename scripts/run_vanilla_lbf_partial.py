"""Run stock MAPPO on the paper's 8x8-2p-2f-2s-c task, four seeds, 2M steps each."""

import argparse
import json
from pathlib import Path
import shlex
import signal
import sys

from experiment_paths import create_run_directory, describe_jobs
from run_comparison import Job, ROOT, run_pool


ENVIRONMENT = "lbforaging:Foraging-2s-8x8-2p-2f-coop-v3"
SEEDS = (1587, 2398, 2875, 3370)
STEPS = 2_000_000


def jobs_for(output):
    output = Path(output)
    jobs = []
    for seed in SEEDS:
        settings = {
            "seed": seed, "env_args.key": ENVIRONMENT, "env_args.time_limit": 50,
            "common_reward": True, "reward_scalarisation": "sum", "t_max": STEPS,
            "use_cuda": False, "test_nepisode": 100, "test_interval": 50000,
            "log_interval": 10000, "runner_log_interval": 10000,
            "learner_log_interval": 10000, "save_model": True,
            "save_model_interval": 100000, "label": output.name,
            "name": f"mappo_{output.name}", "local_results_path": str(output),
        }
        command = [sys.executable, "-u", str(ROOT / "src/main.py"),
                   "--config=mappo", "--env-config=gymma", "with"]
        command += [f"{key}={value}" for key, value in settings.items()]
        jobs.append(Job("mappo", seed, command, STEPS))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    import gymnasium as gym
    import lbforaging  # noqa: F401; registers native LBF tasks
    env = gym.make(ENVIRONMENT)
    try:
        native = env.unwrapped
        assert (native.rows, native.cols, native.n_agents, native.sight) == (8, 8, 2, 2)
        assert native.force_coop and native._max_episode_steps == 50
        assert env.spec.kwargs["max_num_food"] == 2
        env.reset(seed=SEEDS[0])
    finally:
        env.close()
    parent = ROOT / "results/vanilla_partial"
    output = create_run_directory(parent, describe_jobs(jobs_for(parent / "preview")), args.dry_run)
    jobs = jobs_for(output)
    print(f"Suite output: {output}", flush=True)
    if args.dry_run:
        for job in jobs:
            print(shlex.join(job.command))
        return 0
    (output / "commands.json").write_text(json.dumps([vars(job) for job in jobs], indent=2) + "\n")
    (output / "task_verification.json").write_text(json.dumps({
        "paper": "https://arxiv.org/html/2006.07869",
        "paper_task": "8x8-2p-2f-2s-c", "environment": ENVIRONMENT,
        "sight": 2, "force_coop": True, "episode_limit": 50,
        "algorithm": "stock mappo.yaml; no algorithm hyperparameter overrides",
    }, indent=2) + "\n")
    def cancel(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, cancel)
    try:
        run_pool(jobs, output, parallel=4)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
