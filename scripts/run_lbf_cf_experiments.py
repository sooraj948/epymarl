"""Seven matched LBF cohorts: lower beta, native CF and return-conditioned scores."""

import argparse
from dataclasses import replace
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

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path
from run_comparison import Job, ROOT, print_resources, resources, run_pool
from run_lbf_level_experiments import SEEDS, existing_baseline, new_runs, preflight, stages_for as old_stages
from plot_lbf_experiment import plot_experiment

OLD_CAMPAIGN = "results/lbf_level_experiments/levels__lbf6tasks__mappo+maca-b0p1__reward-norm__3m-4m__4seeds__20261027T222133Z_wuzdz8if"
# number, original task, method, beta, CF mode, teacher, sign switch
SPECS = (
    (1, 1, "splice_b0p075", .075, "splice", "negative_mean_gae", False),
    (2, 2, "splice_b0p075", .075, "splice", "negative_mean_gae", False),
    (3, 3, "splice_b0p075", .075, "splice", "negative_mean_gae", False),
    (5, 2, "splice_signed_gae_b0p1", .1, "splice", "negative_mean_gae", True),
    (6, 2, "splice_signed_v_b0p08", .08, "splice", "mean_value", True),
    (4, 2, "true_gae_b0p1", .1, "true", "negative_mean_gae", False),
    (7, 2, "true_signed_v_b0p08", .08, "true", "mean_value", True),
)
LABELS = {
    "mappo": "Vanilla MAPPO", "reference": "Splice −GAE β=.1 · Zero returns",
    "splice_b0p075": "Splice −GAE β=.075 · Zero returns",
    "true_gae_b0p1": "True CF −GAE β=.1 · Zero returns",
    "splice_signed_gae_b0p1": "Splice ±GAE β=.1 · R < 1",
    "splice_signed_v_b0p08": "Splice ±V β=.08 · R < 1",
    "true_signed_v_b0p08": "True CF ±V β=.08 · R < 1",
}
COLORS = dict(zip(LABELS, ["#2563eb", "#64748b", "#d97706", "#7c3aed", "#15803d", "#dc2626", "#0891b2"]))


def stages_for(output, numbers=None, smoke=False):
    stages = []
    originals = {s["number"]: s for s in old_stages(output, smoke=smoke)}
    for number, old, method, beta, mode, score, switch in SPECS:
        if numbers and number not in numbers:
            continue
        original = originals[old]
        budget = 6000 if smoke else 3_000_000
        folder = Path(output) / f"experiment_{number}_{original['task']}_{method}"
        stage = {**original, "number": number, "original_experiment": old, "method": method,
                 "budget_steps": budget, "output": str(folder), "shape_nonperfect": switch,
                 "baseline_suite": original["baseline_suite"] or OLD_CAMPAIGN,
                 "plot_labels": LABELS, "plot_colors": COLORS,
                 "plot_title": f"LBF {original['task'].replace('_', ' · ')} · CF and score experiments",
                 "plot_note": "Mixer inputs include agent + food levels; true CF: direct teacher, 3 rollouts/agent",
                 "jobs": []}
        for job in original["jobs"]:
            if job["method"] == "mappo":
                continue
            settings = {"t_max": budget, "label": Path(output).name,
                        "name": f"cf{number}_{method}_{Path(output).name}", "local_results_path": folder,
                        "maca.beta": beta, "maca.shape_nonperfect": switch,
                        "maca.counterfactual_mode": mode, "maca.score_kind": score,
                        "maca.return_sign_switch": switch}
            command = list(job["command"])
            command = [arg for arg in command if arg.split("=", 1)[0] not in settings]
            command.extend(f"{k}={v}" for k, v in settings.items())
            stage["jobs"].append(vars(Job(method, job["seed"], command, budget)))
        stages.append(stage)
    return stages


def reference_runs(stage):
    # Completed, level-aware, zero-return beta=.1 reference. Experiment 3 was
    # interrupted by disk exhaustion, so never silently substitute partial runs.
    reference = old_stages(ROOT / OLD_CAMPAIGN, [stage["original_experiment"]])[0]
    return new_runs(reference, True, required=False)


def run_stages(stages, output, parallel):
    state = {"status": "running", "completed_experiments": [], "active_experiment": None}
    status = Path(output) / "campaign_status.json"
    def record():
        temporary = status.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(status)
    try:
        for stage in stages:
            folder = resolve_result_path(stage["output"])
            folder.mkdir(parents=True, exist_ok=True)
            state.update(active_experiment=stage["number"], phase="training")
            record()
            done = new_runs(stage, True, required=False)
            pending = [replace(Job(**j), command=[f"local_results_path={folder}" if a.startswith("local_results_path=") else a
                                                  for a in j["command"]]) for j in stage["jobs"] if j["seed"] not in done]
            print(f"Experiment {stage['number']} ({stage['method']}): {len(pending)} pending jobs", flush=True)
            if pending:
                run_pool(pending, folder, parallel)
            state["phase"] = "plotting"
            record()
            cohorts = {"mappo": existing_baseline(stage)}
            if not stage["smoke"]:
                try:
                    reference = reference_runs(stage)
                except (ValueError, json.JSONDecodeError) as error:
                    print(f"Skipping incomplete historical beta=.1 reference: {error}", flush=True)
                    reference = {}
                if set(reference) == set(SEEDS):
                    cohorts["reference"] = reference
            for earlier in stages:
                if (earlier["number"] in state["completed_experiments"] + [stage["number"]]
                        and earlier["environment"] == stage["environment"]):
                    cohorts[earlier["method"]] = new_runs(earlier, True)
            sources = {"stage": {k:v for k,v in stage.items() if k != "jobs"},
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
    parser.add_argument("--experiments", nargs="+", type=int, choices=range(1,8))
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    if args.max_parallel < 1 or args.experiments and len(set(args.experiments)) != len(args.experiments):
        parser.error("Use positive concurrency and unique experiment numbers")
    if args.dry_run and (args.tmux or args.resume):
        parser.error("Use --dry-run separately from --tmux/--resume")
    parent = ROOT / "results/lbf_cf_experiments"
    if args.tmux:
        parent.mkdir(parents=True, exist_ok=True)
        session = "epymarl-maca"
        if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode:
            subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fd, log = tempfile.mkstemp(prefix=f"launch_{stamp}_", suffix=".log", dir=parent)
        os.close(fd)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--max-parallel", str(args.max_parallel)]
        if args.experiments: command += ["--experiments", *map(str,args.experiments)]
        if args.smoke: command += ["--smoke"]
        if args.resume: command += ["--resume", str(resolve_result_path(args.resume))]
        window = subprocess.check_output(["tmux", "new-window", "-d", "-P", "-F", "#{window_id}",
            "-t", session + ":", "-n", "lbf-cf-experiments", "-c", str(ROOT),
            f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1"], text=True).strip()
        print(f"Started {session} window {window}; console log: {log}", flush=True)
        return 0
    if args.resume:
        output = resolve_result_path(args.resume)
        stages = json.loads((output / "experiment_plan.json").read_text())
        if args.experiments and set(args.experiments) != {s["number"] for s in stages}:
            parser.error("Resume the same experiment selection recorded in the plan")
        if args.smoke and not all(s["smoke"] for s in stages):
            parser.error("Cannot resume full training with --smoke")
    else:
        preview = stages_for(parent / "preview", args.experiments, args.smoke)
        jobs = [Job(**j) for s in preview for j in s["jobs"]]
        description = "maca-levels-cf-b0p075-0p1-0p08__" + describe_jobs(jobs, sorted({s["task"] for s in preview}))
        output = create_run_directory(parent, description, args.dry_run)
        stages = stages_for(output, args.experiments, args.smoke)
    print(f"Campaign output: {output}\n{sum(len(s['jobs']) for s in stages)} new jobs; "
          f"{sum(j['budget_steps'] for s in stages for j in s['jobs']):,} policy environment steps; "
          f"max {args.max_parallel} trainers. Native CF simulator steps are additional and logged.", flush=True)
    preflight(stages)
    if args.dry_run:
        for stage in stages:
            print(f"Experiment {stage['number']}: {stage['task']} · {stage['method']} · {stage['budget_steps']:,} steps", flush=True)
            for job in stage["jobs"]: print(shlex.join(job["command"]), flush=True)
        return 0
    with (output / ".campaign.lock").open("w") as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError("This campaign is already running")
        if not args.resume:
            (output / "experiment_plan.json").write_text(json.dumps(stages, indent=2) + "\n")
            (output / "commands.json").write_text(json.dumps([j for s in stages for j in s["jobs"]], indent=2) + "\n")
        print_resources(resources(), args.max_parallel, 10)
        previous = {sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
        def cancel(signum, frame): raise KeyboardInterrupt
        for sig in previous: signal.signal(sig,cancel)
        try: run_stages(stages, output, args.max_parallel)
        except KeyboardInterrupt: return 130
        except (OSError,ValueError,RuntimeError) as error:
            print(str(error),file=sys.stderr);return 1
        finally:
            for sig,handler in previous.items(): signal.signal(sig,handler)
    print(f"All experiments and plots completed: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
