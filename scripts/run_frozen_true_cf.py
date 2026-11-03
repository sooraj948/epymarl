"""Train one vanilla teacher, then a fresh true-CF policy with fixed teacher units."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from experiment_paths import create_run_directory, describe_jobs, settings_for
from plot_lbf_experiment import plot_experiment
from run_comparison import Job, ROOT, run_pool
from run_lbf_level_experiments import completed_runs

ENV = "lbforaging:Foraging-15x15-4p-3f-v3"
METHOD = "frozen_true_cf_k8_b0p065_r0p7"


def jobs_for(output, seed, smoke):
    budget = 2000 if smoke else 3_000_000
    jobs = []
    for method, algorithm in (("mappo", "mappo"), (METHOD, "maca_mappo")):
        settings = {"seed": seed, "env_args.key": ENV, "env_args.time_limit": 50,
                    "common_reward": True, "reward_scalarisation": "sum", "use_cuda": False,
                    "test_nepisode": 10 if smoke else 100,
                    "test_interval": 500 if smoke else 50000,
                    "log_interval": 500 if smoke else 10000,
                    "runner_log_interval": 500 if smoke else 10000,
                    "learner_log_interval": 500 if smoke else 10000,
                    "save_model": True, "save_model_interval": 100000, "t_max": budget,
                    "local_results_path": str(output / method), "label": output.name,
                    "name": f"{method}_{output.name}"}
        if method != "mappo":
            settings.update({"maca.teacher_checkpoint": str(output / "teacher.th"),
                             "maca.counterfactual_mode": "true", "maca.true_cf_samples": 8,
                             "maca.score_kind": "cumulative_value_mean", "maca.beta": .065,
                             "maca.beta_ramp": .7, "maca.shape_nonperfect": True,
                             "maca.return_sign_switch": False})
        command = [sys.executable, "-u", str(ROOT / "src/main.py"),
                   f"--config={algorithm}", "--env-config=gymma", "with"]
        jobs.append({"method": method, "seed": seed, "budget_steps": budget,
                     "command": command + [f"{k}={v}" for k, v in settings.items()]})
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1587)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--tmux", action="store_true", help="Launch in a detached epymarl-maca tmux window")
    args = parser.parse_args()
    if args.dry_run and (args.resume or args.tmux):
        parser.error("Use --dry-run separately from --resume/--tmux")
    if args.tmux:
        parent = ROOT / "results/lbf_frozen_true_cf"
        parent.mkdir(parents=True, exist_ok=True)
        session = "epymarl-maca"
        if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode:
            subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fd, log = tempfile.mkstemp(prefix=f"launch_{stamp}_", suffix=".log", dir=parent)
        os.close(fd)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--seed", str(args.seed)]
        if args.smoke:
            command.append("--smoke")
        if args.resume:
            command += ["--resume", str(args.resume.resolve())]
        window = subprocess.check_output([
            "tmux", "new-window", "-d", "-P", "-F", "#{window_id}",
            "-t", session + ":", "-n", f"frozen-true-cf-{args.seed}", "-c", str(ROOT),
            f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1",
        ], text=True).strip()
        print(f"Started {session} window {window}; log: {log}", flush=True)
        print(f"Attach: tmux attach -t {session}", flush=True)
        return
    if not args.resume and not args.dry_run:
        parent = ROOT / "results/lbf_frozen_true_cf"
        matches = []
        for path in parent.glob("*/experiment_plan.json"):
            recorded = json.loads(path.read_text())
            if recorded["seed"] == args.seed and recorded["smoke"] == args.smoke:
                matches.append(path.parent)
        if matches:
            args.resume = max(matches, key=lambda p: p.stat().st_mtime)
            print(f"Reusing existing campaign: {args.resume}", flush=True)
    if args.resume:
        output = args.resume.resolve()
        plan = json.loads((output / "experiment_plan.json").read_text())
        if plan["seed"] != args.seed or plan["smoke"] != args.smoke:
            parser.error("Resume seed and smoke settings must match the saved plan")
        jobs = plan["jobs"]
    else:
        parent = ROOT / "results/lbf_frozen_true_cf"
        output = create_run_directory(parent, describe_jobs(
            jobs_for(parent / "preview", args.seed, args.smoke), ["15x15_4p_3f"]), args.dry_run)
        jobs = jobs_for(output, args.seed, args.smoke)
        plan = {"seed": args.seed, "smoke": args.smoke, "jobs": jobs}
    print(f"Output: {output}", flush=True)
    if args.dry_run:
        for job in jobs:
            print(shlex.join(job["command"]))
        return
    with (output / ".campaign.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (output / "experiment_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        (output / "commands.json").write_text(json.dumps(jobs, indent=2) + "\n")
        cohorts = {}
        for job in jobs:
            method = job["method"]
            settings = settings_for(job)
            algorithm = "mappo" if method == "mappo" else "maca_mappo"
            def completed():
                return completed_runs(ENV, algorithm, [args.seed],
                                      planned={args.seed: settings["name"]}, required=False,
                                      minimum_budget=job["budget_steps"])
            runs = completed()
            if not runs:
                run_pool([Job(**job)], output / method, 1)
                runs = completed()
            if args.seed not in runs:
                raise RuntimeError(f"No completed run for {method}")
            cohorts[method] = runs
            if method == "mappo":
                model_root = Path(settings["local_results_path"]) / "models"
                candidates = list(model_root.glob(f'{settings["name"]}_seed{args.seed}_*'))
                if len(candidates) != 1:
                    raise RuntimeError(f"Expected one teacher model directory, found {candidates}")
                models = candidates[0]
                latest = max((p for p in models.iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
                if int(latest.name) < job["budget_steps"]:
                    raise RuntimeError("Vanilla run is missing its final checkpoint")
                destination = output / "teacher.th"
                if not destination.exists():
                    shutil.copyfile(latest / "teacher.th", destination)
                (output / "teacher_source.json").write_text(json.dumps({
                    "run": runs[args.seed], "checkpoint": str(latest / "teacher.th")}, indent=2) + "\n")
        stage = {"number": 1, "task": "15x15_4p_3f", "environment": ENV,
                 "budget_steps": jobs[0]["budget_steps"],
                 "plot_labels": {METHOD: "True CF · frozen vanilla critic"},
                 "plot_colors": {METHOD: "#dc2626"},
                 "plot_title": "15×15 4p3f · Frozen vanilla teacher",
                 "plot_note": "One seed; teacher preparation adds a separate training budget"}
        (output / "comparison_sources.json").write_text(json.dumps({
            "stage": stage, "cohorts": cohorts, "limit": stage["budget_steps"]}, indent=2) + "\n")
        plot_experiment(stage, cohorts, output)
        (output / "campaign_status.json").write_text('{"status": "completed"}\n')


if __name__ == "__main__":
    main()
