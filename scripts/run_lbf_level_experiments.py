"""Six prescribed LBF comparisons with level-aware MACA and automatic plots."""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path, settings_for, suite_labels
from run_comparison import Job, ROOT, print_resources, resources, run_pool
from plot_lbf_experiment import plot_experiment

SEEDS = (1587, 2398, 2875, 3370)


@dataclass(frozen=True)
class Experiment:
    number: int
    task: str
    budget_steps: int
    baseline_suite: str = ""
    shape_nonperfect: bool = False

    @property
    def environment(self):
        return "lbforaging:Foraging-" + self.task.replace("_", "-") + "-v3"


EXPERIMENTS = (
    Experiment(1, "15x15_3p_5f", 4_000_000),
    Experiment(2, "15x15_4p_3f", 4_000_000, "results/shared_suite/20261027T133022Z_x3wfvax9"),
    Experiment(3, "10x10_3p_3f", 3_000_000, "results/shared_suite/20261025T224414Z_wwvf5p9f"),
    Experiment(4, "8x8_3p_2f_coop", 3_000_000),
    Experiment(5, "10x10_3p_3f", 3_000_000, "results/shared_suite/20261025T224414Z_wwvf5p9f", True),
    Experiment(6, "15x15_4p_3f", 4_000_000, "results/shared_suite/20261027T133022Z_x3wfvax9", True),
)


def stages_for(output, numbers=None, smoke=False):
    stages = []
    for experiment in EXPERIMENTS:
        if numbers and experiment.number not in numbers:
            continue
        budget = 6000 if smoke else experiment.budget_steps
        mode = "nonperfect" if experiment.shape_nonperfect else "zero_return"
        folder = Path(output) / f"experiment_{experiment.number}_{experiment.task}_{mode}"
        stage = {**asdict(experiment), "environment": experiment.environment, "budget_steps": budget,
                 "output": str(folder), "seeds": list(SEEDS), "smoke": smoke, "jobs": []}
        methods = ["maca_nonperfect_beta_0p1" if experiment.shape_nonperfect else "maca_beta_0p1"]
        if not experiment.baseline_suite:
            methods.insert(0, "mappo")
        for method in methods:
            for seed in SEEDS:
                maca = method != "mappo"
                settings = {
                    "seed": seed, "env_args.key": experiment.environment, "env_args.time_limit": 50,
                    "common_reward": True, "reward_scalarisation": "sum", "t_max": budget,
                    "use_cuda": False, "test_nepisode": 10 if smoke else 100,
                    "test_interval": 1000 if smoke else 50000,
                    "log_interval": 1000 if smoke else 10000,
                    "runner_log_interval": 1000 if smoke else 10000,
                    "learner_log_interval": 1000 if smoke else 10000,
                    "save_model": not smoke, "save_model_interval": 100000,
                    "label": Path(output).name, "name": f"e{experiment.number}_{method}_{Path(output).name}",
                    "local_results_path": str(folder),
                }
                if maca:
                    settings.update({"maca.beta": 0.1, "maca.shape_nonperfect": experiment.shape_nonperfect})
                command = [sys.executable, "-u", str(ROOT / "src/main.py"),
                           "--config=" + ("maca_mappo" if maca else "mappo"), "--env-config=gymma", "with"]
                command.extend(f"{key}={value}" for key, value in settings.items())
                stage["jobs"].append(asdict(Job(method, seed, command, budget)))
        stages.append(stage)
    return stages


def completed_runs(environment, algorithm, seeds, labels=None, planned=None, required=True, minimum_budget=0):
    found = {}
    for path in (ROOT / "results/sacred" / algorithm / environment).glob("*/config.json"):
        config = json.loads(path.read_text())
        seed = config.get("seed")
        if planned is not None:
            if seed not in planned or config.get("name") != planned[seed]:
                continue
        elif config.get("label") not in labels or seed not in seeds:
            continue
        if json.loads(path.with_name("run.json").read_text())["status"] != "COMPLETED":
            continue
        if config["t_max"] < minimum_budget:
            raise ValueError(f"Reference budget is too short: {path}")
        if seed in found:
            raise ValueError(f"Duplicate completed {algorithm} seed {seed}: {path}")
        found[seed] = str(path.parent)
    if required and set(found) != set(seeds):
        raise ValueError(f"Missing completed {algorithm} seeds for {environment}: {set(seeds) - set(found)}")
    return found


def new_runs(stage, maca, required=True):
    jobs = [j for j in stage["jobs"] if (j["method"] != "mappo") == maca]
    planned = {j["seed"]: settings_for(j)["name"] for j in jobs}
    return completed_runs(stage["environment"], "maca_mappo" if maca else "mappo", stage["seeds"],
                          planned=planned, required=required, minimum_budget=stage["budget_steps"])


def existing_baseline(stage):
    source = resolve_result_path(ROOT / stage["baseline_suite"])
    return completed_runs(stage["environment"], "mappo", stage["seeds"], labels=suite_labels(source),
                          minimum_budget=stage["budget_steps"])


def preflight(stages):
    sys.path.insert(0, str(ROOT / "src"))
    import gymnasium as gym
    from maca.lbf_registration import ensure_lbf_task
    from maca.config import MACAConfig
    from modules.maca_adapter import state_from_observations
    for stage in stages:
        ensure_lbf_task(stage["environment"])
        env = gym.make(stage["environment"])
        try:
            native = env.unwrapped
            if (native.force_coop != ("-coop-" in stage["environment"]) or
                    native.sight < native.rows or native._max_episode_steps != 50):
                raise ValueError(f"Wrong cooperation/sight/horizon: {stage['environment']}")
            observations, _ = env.reset(seed=SEEDS[0])
            state_from_observations(observations, MACAConfig.from_env_name(stage["environment"]))
        finally:
            env.close()
        if stage["baseline_suite"]:
            existing_baseline(stage)


def run_stages(stages, output, max_parallel):
    status_path = Path(output) / "campaign_status.json"
    state = {"status": "running", "completed_experiments": [], "active_experiment": None}
    def record():
        status_path.write_text(json.dumps(state, indent=2) + "\n")
    try:
        for stage in stages:
            folder = resolve_result_path(stage["output"])
            folder.mkdir(parents=True, exist_ok=True)
            state.update(active_experiment=stage["number"], phase="training")
            record()
            completed = {**{("mappo", s): p for s, p in new_runs(stage, False, False).items()},
                         **{("maca", s): p for s, p in new_runs(stage, True, False).items()}}
            pending = [Job(**j) for j in stage["jobs"] if
                       ("mappo" if j["method"] == "mappo" else "maca", j["seed"]) not in completed]
            pending = [replace(j, command=[f"local_results_path={folder}" if arg.startswith("local_results_path=")
                                           else arg for arg in j.command]) for j in pending]
            if pending:
                print(f"Experiment {stage['number']}: {len(pending)} pending jobs", flush=True)
                run_pool(pending, folder, max_parallel)
            state["phase"] = "plotting"
            record()
            cohorts = {"mappo": existing_baseline(stage) if stage["baseline_suite"] else new_runs(stage, False)}
            cohorts["maca_nonperfect" if stage["shape_nonperfect"] else "maca"] = new_runs(stage, True)
            if stage["shape_nonperfect"]:
                previous = next((s for s in stages if s["number"] < stage["number"]
                                 and not s["shape_nonperfect"]
                                 and s["environment"] == stage["environment"]
                                 and s["budget_steps"] >= stage["budget_steps"]), None)
                if previous:
                    cohorts["maca_zero"] = new_runs(previous, True)
                    cohorts = {k: cohorts[k] for k in ("mappo", "maca_zero", "maca_nonperfect")}
            sources = {"stage": {k: v for k, v in stage.items() if k != "jobs"},
                       "cohorts": cohorts, "limit": stage["budget_steps"]}
            (folder / "comparison_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
            plot_experiment(stage, cohorts, folder)
            state["completed_experiments"].append(stage["number"])
            record()
        state.update(status="completed", active_experiment=None, phase="completed")
        record()
    except BaseException as error:
        state.update(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        record()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", type=int, choices=[e.number for e in EXPERIMENTS])
    parser.add_argument("--max-parallel", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    if args.max_parallel < 1 or (args.experiments and len(set(args.experiments)) != len(args.experiments)):
        parser.error("Use positive concurrency and unique experiment numbers")
    if args.dry_run and (args.tmux or args.resume):
        parser.error("Use --dry-run separately from --tmux/--resume")
    parent = ROOT / "results/lbf_level_experiments"
    if args.tmux:
        subprocess.run(["tmux", "has-session", "-t", "=epymarl-maca"], check=True)
        parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fd, log = tempfile.mkstemp(prefix=f"launch_{stamp}_", suffix=".log", dir=parent)
        os.close(fd)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--max-parallel", str(args.max_parallel)]
        if args.experiments:
            command += ["--experiments", *map(str, args.experiments)]
        if args.smoke:
            command.append("--smoke")
        if args.resume:
            command += ["--resume", str(resolve_result_path(args.resume))]
        window = subprocess.check_output(["tmux", "new-window", "-d", "-P", "-F", "#{window_id}",
            "-t", "epymarl-maca:", "-n", "lbf-level-experiments", "-c", str(ROOT),
            f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1"], text=True).strip()
        print(f"Started epymarl-maca window {window}; console log: {log}", flush=True)
        return 0
    if args.resume:
        output = resolve_result_path(args.resume)
        stages = json.loads((output / "experiment_plan.json").read_text())
        if args.experiments and args.experiments != [s["number"] for s in stages]:
            parser.error("Resume the same experiment selection recorded in the plan")
        if args.smoke and not all(s["smoke"] for s in stages):
            parser.error("Cannot resume a full-budget campaign with --smoke")
    else:
        preview = stages_for(parent / "preview", args.experiments, args.smoke)
        flat = [Job(**j) for stage in preview for j in stage["jobs"]]
        descriptive_jobs = [replace(j, method="mappo" if j.method == "mappo" else "maca_beta_0p1") for j in flat]
        output = create_run_directory(parent, "levels__" + describe_jobs(descriptive_jobs, [s["task"] for s in preview]), args.dry_run)
        stages = stages_for(output, args.experiments, args.smoke)
    count = sum(len(s["jobs"]) for s in stages)
    steps = sum(j["budget_steps"] for s in stages for j in s["jobs"])
    print(f"Campaign output: {output}\n{count} new jobs; {steps:,} budgeted steps; sequential experiment groups; max {args.max_parallel} concurrent trainers", flush=True)
    if args.dry_run:
        preflight(stages)
        for stage in stages:
            print(f"\nExperiment {stage['number']}: {stage['environment']}, {stage['budget_steps']:,} steps, {len(stage['jobs'])} new runs", flush=True)
            print(f"Existing baseline: {stage['baseline_suite'] or 'train new MAPPO'}; shape_nonperfect={stage['shape_nonperfect']}; automatic aggregate and per-seed plots", flush=True)
            for job in stage["jobs"]:
                print(shlex.join(job["command"]), flush=True)
        return 0
    with (output / ".campaign.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This campaign is already running")
        preflight(stages)
        if not args.resume:
            (output / "experiment_plan.json").write_text(json.dumps(stages, indent=2) + "\n")
            (output / "commands.json").write_text(json.dumps([j for s in stages for j in s["jobs"]], indent=2) + "\n")
        print_resources(resources(), args.max_parallel, 10)
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        def cancel(signum, frame):
            raise KeyboardInterrupt
        for sig in previous:
            signal.signal(sig, cancel)
        try:
            run_stages(stages, output, args.max_parallel)
        except KeyboardInterrupt:
            return 130
        except (OSError, ValueError, RuntimeError) as error:
            print(str(error), file=sys.stderr)
            return 1
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    print(f"All experiments and plots completed: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
