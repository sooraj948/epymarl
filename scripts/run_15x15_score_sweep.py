"""Thirteen 15x15 4p3f score/beta/ramp/true-CF experiments in one eight-job pool."""

import argparse
import copy
from dataclasses import dataclass, replace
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
from plot_lbf_experiment import plot_experiment
from run_15x15_initial_td import make_stage as initial_td_stage
from run_comparison import Job, ROOT, print_resources, resources, run_pool
from run_lbf_level_experiments import SEEDS, existing_baseline, new_runs, preflight


@dataclass(frozen=True)
class Spec:
    number: int
    group: str
    score: str
    beta: float
    ramp: float = .35
    mode: str = "splice"

    @property
    def method(self):
        return f"e{self.number:02d}_{self.mode}_{self.score}_b{self.beta:g}_r{self.ramp:g}".replace(".", "p")

    @property
    def label(self):
        score = "±V" if self.score == "signed_v" else "Initial TD"
        mode = "True CF" if self.mode == "true" else "Splice"
        return f"{self.number}: {mode} {score} · β={self.beta:g} · ramp={self.ramp:g}"


SPECS = (
    Spec(1, "beta", "signed_v", .05),
    Spec(2, "beta", "signed_v", .01),
    Spec(3, "beta", "signed_v", .1),
    Spec(4, "beta", "initial_td", .05),
    Spec(5, "beta", "initial_td", .01),
    Spec(6, "beta", "initial_td", .1),
    Spec(7, "ramp", "signed_v", .075, .5),
    Spec(8, "ramp", "signed_v", .075, .7),
    Spec(9, "ramp", "initial_td", .075, .5),
    Spec(10, "ramp", "initial_td", .075, .7),
    Spec(11, "true_cf", "signed_v", .06, mode="true"),
    Spec(12, "true_cf", "signed_v", .03, mode="true"),
    Spec(13, "true_cf", "signed_v", .01, mode="true"),
)
PALETTE = ("#dc2626", "#d97706", "#15803d", "#7c3aed", "#0891b2", "#be185d",
           "#65a30d", "#9333ea", "#ea580c", "#0d9488", "#475569", "#a16207", "#4f46e5")


def stages_for(output, numbers=None, smoke=False):
    template = initial_td_stage(output, smoke)
    labels = {"mappo": "Vanilla MAPPO", **{s.method: s.label for s in SPECS}}
    colors = {"mappo": "#2563eb", **{s.method: PALETTE[i] for i, s in enumerate(SPECS)}}
    stages = []
    for spec in SPECS:
        if numbers and spec.number not in numbers:
            continue
        folder = Path(output) / f"experiment_{spec.number:02d}_{spec.method}"
        stage = copy.deepcopy(template)
        kind = "mean_value" if spec.score == "signed_v" else "initial_td_mean"
        switch = spec.score == "signed_v"
        stage.update(number=spec.number, group=spec.group, method=spec.method,
            output=str(folder), beta=spec.beta, beta_ramp=spec.ramp,
            counterfactual_mode=spec.mode, score_kind=kind, return_sign_switch=switch,
            plot_labels=labels, plot_colors=colors,
            plot_title=f"15×15 4p3f · {spec.label}",
            plot_note="Agent + food levels; nonperfect shaping; true CF uses 3 reactive rollouts/agent")
        for job in stage["jobs"]:
            settings = {"maca.beta": spec.beta, "maca.beta_ramp": spec.ramp,
                "maca.score_kind": kind, "maca.return_sign_switch": switch,
                "maca.counterfactual_mode": spec.mode, "maca.shape_nonperfect": True,
                "local_results_path": str(folder), "label": Path(output).name,
                "name": f"{spec.method}_{Path(output).name}"}
            job["method"] = spec.method
            job["command"] = [a for a in job["command"] if a.split("=", 1)[0] not in settings]
            job["command"] += [f"{k}={v}" for k, v in settings.items()]
        stages.append(stage)
    return stages


def run_stages(stages, output, parallel=8):
    """Queue seeds from every selected configuration in one global pool."""
    output = Path(output)
    state = dict(status="running", phase="preparing", completed_experiments=[])
    status = output / "campaign_status.json"
    def record(**updates):
        state.update(updates)
        temporary = status.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(status)
    try:
        # Pin/reuse vanilla before starting any of the MACA runs.
        baseline = existing_baseline(stages[0])
        pending = []
        for stage in stages:
            folder = output / Path(stage["output"]).name
            folder.mkdir(parents=True, exist_ok=True)
            stage["output"] = str(folder)
            done = new_runs(stage, True, required=False)
            if set(done) == set(SEEDS):
                state["completed_experiments"].append(stage["number"])
            pending.extend(replace(Job(**j), command=[
                f"local_results_path={folder}" if a.startswith("local_results_path=") else a
                for a in j["command"]]) for j in stage["jobs"] if j["seed"] not in done)
        record(phase="training", pending_jobs=len(pending), max_parallel=parallel,
               total_experiments=len(stages), total_jobs=sum(len(s["jobs"]) for s in stages))
        print(f"One shared pool: {len(pending)} pending jobs, at most {parallel} trainers; vanilla reused.", flush=True)
        if pending:
            run_pool(pending, output, parallel)
        record(phase="plotting")
        completed = {stage["method"]: new_runs(stage, True) for stage in stages}
        for stage in stages:
            folder = Path(stage["output"])
            cohorts = {"mappo": baseline, stage["method"]: completed[stage["method"]]}
            sources = dict(stage={k: v for k, v in stage.items() if k != "jobs"},
                           cohorts=cohorts, limit=stage["budget_steps"])
            (folder / "comparison_sources.json").write_text(json.dumps(sources, indent=2) + "\n")
            plot_experiment(stage, cohorts, folder)
            if stage["number"] not in state["completed_experiments"]:
                state["completed_experiments"].append(stage["number"])
            record()
        # Also compare all requested variants within each of the three groups.
        for group in dict.fromkeys(stage["group"] for stage in stages):
            members = [s for s in stages if s["group"] == group]
            stage = {**members[0], "plot_title": f"15×15 4p3f · {group.replace('_', ' ')} sweep"}
            folder = output / f"comparison_{group}"
            folder.mkdir(exist_ok=True)
            cohorts = {"mappo": baseline, **{s["method"]: completed[s["method"]] for s in members}}
            source = dict(stage={k: v for k, v in stage.items() if k != "jobs"},
                          cohorts=cohorts, limit=stage["budget_steps"])
            (folder / "comparison_sources.json").write_text(json.dumps(source, indent=2) + "\n")
            plot_experiment(stage, cohorts, folder)
        record(status="completed", phase="completed", pending_jobs=0)
    except BaseException as error:
        record(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", type=int, choices=range(1, 14))
    parser.add_argument("--max-parallel", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)
    if args.max_parallel < 1 or args.experiments and len(set(args.experiments)) != len(args.experiments):
        parser.error("Use positive concurrency and unique experiment numbers")
    if args.dry_run and (args.tmux or args.resume):
        parser.error("Use --dry-run separately from --tmux/--resume")
    parent = ROOT / "results/lbf_15x15_score_sweep"
    if args.tmux:
        parent.mkdir(parents=True, exist_ok=True)
        session = "epymarl-maca"
        if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode:
            subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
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
            "-t", session + ":", "-n", "15x15-score-sweep", "-c", str(ROOT),
            f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1"], text=True).strip()
        print(f"Started {session} window {window}; log: {log}", flush=True)
        return 0
    if args.resume:
        output = resolve_result_path(args.resume)
        stages = json.loads((output / "experiment_plan.json").read_text())
        expected = stages_for(output, [s["number"] for s in stages], stages[0]["smoke"])
        identity = ("number", "method", "group", "score_kind", "return_sign_switch",
                    "beta", "beta_ramp", "counterfactual_mode", "environment", "budget_steps")
        if [[s.get(k) for k in identity] for s in stages] != [[s[k] for k in identity] for s in expected]:
            parser.error("Resume a matching 15x15 score-sweep plan")
        if args.experiments and set(args.experiments) != {s["number"] for s in stages}:
            parser.error("Resume the same experiment selection recorded in the plan")
        if args.smoke and not all(s["smoke"] for s in stages):
            parser.error("Cannot resume full training with --smoke")
    else:
        preview = stages_for(parent / "preview", args.experiments, args.smoke)
        jobs = [j for s in preview for j in s["jobs"]]
        description = describe_jobs(jobs, ["15x15_4p_3f"]).replace(
            "multi-method-comparison", f"{len(preview)}variants-beta-ramp-truecf")
        output = create_run_directory(parent, description, args.dry_run)
        stages = stages_for(output, args.experiments, args.smoke)
    jobs = [j for s in stages for j in s["jobs"]]
    print(f"Output: {output}\n{len(stages)} experiments, {len(jobs)} MACA jobs, "
          f"{sum(j['budget_steps'] for j in jobs):,} configured policy steps; "
          f"one pool of {args.max_parallel}. Native CF steps are additional.", flush=True)
    preflight([stages[0]])  # Same native task and baseline for every configuration.
    if args.dry_run:
        for stage in stages:
            print(f"Experiment {stage['number']}: {stage['plot_labels'][stage['method']]}")
            for job in stage["jobs"]:
                print(shlex.join(job["command"]))
        return 0
    with (output / ".campaign.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This campaign is already running")
        if not args.resume:
            (output / "experiment_plan.json").write_text(json.dumps(stages, indent=2) + "\n")
            (output / "commands.json").write_text(json.dumps(jobs, indent=2) + "\n")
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
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
