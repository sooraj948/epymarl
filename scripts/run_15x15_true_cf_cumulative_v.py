"""Four 3M-step 15x15 4p3f native true-CF runs, cumulative reward + mean V, K=8.

Matches the best splice cohort of the walkthrough-106 sweep on this task
(cumulative_value_mean, no sign switch, beta .065, ramp .7, nonperfect shaping,
seeds 1587/2398/2875/3370, 3M steps) except counterfactual_mode=true with eight
reactive-teammate native rollouts per replaced agent. Vanilla is reused.
"""

import argparse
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
import run_lbf_cf_experiments as campaign
from run_15x15_initial_td import make_stage as initial_stage
from run_comparison import ROOT, print_resources, resources
from run_lbf_level_experiments import preflight

METHOD = "maca_true_cf_k8_cumulative_v_b0p065_r0p7"
BETA, RAMP, SAMPLES = .065, .7, 8
SPLICE_REFERENCE = ("results/large_lbf_sweep/lbf4tasks__vanilla+maca-b0p008-0p5-random6+signedV__reward-norm__"
                    "3m-4m-5m__4seeds__20261031T034030Z_uh9bnal9 (maca_cumulative_v_b0p065_r0p7, 15x15_4p_3f)")


def make_stage(output, smoke=False):
    stage = initial_stage(output, smoke)
    stage.update(method=METHOD, score_kind="cumulative_value_mean", beta=BETA, beta_ramp=RAMP,
        counterfactual_mode="true", true_cf_samples=SAMPLES, splice_reference=SPLICE_REFERENCE,
        plot_labels={"mappo": "Vanilla MAPPO", METHOD: "True CF K=8 · collected reward + V · β=.065 · ramp=.7",
                     "reference": "MACA −GAE · β=.1 · Zero returns"},
        plot_colors={"mappo": "#2563eb", METHOD: "#dc2626", "reference": "#64748b"},
        plot_title="15×15 4p3f · True CF (K=8) · Collected reward + value",
        plot_note="Native reactive true CF, 8 rollouts/agent; mean(V + prior reward prefix); β max=.065; ramp=.7")
    for job in stage["jobs"]:
        settings = {"maca.beta": BETA, "maca.beta_ramp": RAMP,
            "maca.score_kind": "cumulative_value_mean", "maca.return_sign_switch": False,
            "maca.shape_nonperfect": True, "maca.counterfactual_mode": "true",
            "maca.true_cf_samples": SAMPLES, "name": f"{METHOD}_{Path(output).name}"}
        job["method"] = METHOD
        job["command"] = [a for a in job["command"] if a.split("=", 1)[0] not in settings]
        job["command"] += [f"{key}={value}" for key, value in settings.items()]
    return stage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)  # tests and reproducibility checks
    args = parser.parse_args(argv)
    if args.max_parallel < 1:
        parser.error("Concurrency must be positive")
    if args.dry_run and (args.tmux or args.resume):
        parser.error("Use --dry-run separately from --tmux/--resume")
    parent = ROOT / "results/lbf_true_cf_cumulative_v"
    if args.tmux:
        parent.mkdir(parents=True, exist_ok=True)
        session = "epymarl-maca"
        if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode:
            subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fd, log = tempfile.mkstemp(prefix=f"launch_{stamp}_", suffix=".log", dir=parent)
        os.close(fd)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--max-parallel", str(args.max_parallel)]
        if args.smoke:
            command.append("--smoke")
        if args.resume:
            command += ["--resume", str(resolve_result_path(args.resume))]
        window = subprocess.check_output(["tmux", "new-window", "-d", "-P", "-F", "#{window_id}",
            "-t", session + ":", "-n", "15x15-true-cf-k8", "-c", str(ROOT),
            f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1"], text=True).strip()
        print(f"Started {session} window {window}; log: {log}", flush=True)
        return 0
    if args.resume:
        output = resolve_result_path(args.resume)
        stages = json.loads((output / "experiment_plan.json").read_text())
        if (len(stages) != 1 or stages[0].get("method") != METHOD
                or stages[0]["environment"] != "lbforaging:Foraging-15x15-4p-3f-v3"
                or stages[0].get("true_cf_samples") != SAMPLES):
            parser.error("Resume a matching 15x15 true-CF K=8 cumulative-value experiment")
        stage = stages[0]
        if args.smoke and not stage["smoke"]:
            parser.error("Cannot resume full training with --smoke")
        stage["output"] = str(output)
    else:
        preview = make_stage(parent / "preview", args.smoke)
        output = args.output or create_run_directory(
            parent, describe_jobs(preview["jobs"], [preview["task"]]), args.dry_run)
        if args.output:
            output.mkdir(parents=True, exist_ok=True)
        stage = make_stage(output, args.smoke)
    print(f"Output: {output}\n4 true-CF seeds × {stage['budget_steps']:,} steps, K={SAMPLES}; vanilla reused.",
          flush=True)
    preflight([stage])
    if args.dry_run:
        for job in stage["jobs"]:
            print(shlex.join(job["command"]))
        return 0
    with (output / ".campaign.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This campaign is already running")
        if not args.resume:
            (output / "experiment_plan.json").write_text(json.dumps([stage], indent=2) + "\n")
            (output / "commands.json").write_text(json.dumps(stage["jobs"], indent=2) + "\n")
        print_resources(resources(), args.max_parallel, 10)
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        def cancel(signum, frame):
            raise KeyboardInterrupt
        for sig in previous:
            signal.signal(sig, cancel)
        try:
            campaign.run_stages([stage], output, args.max_parallel)
        except KeyboardInterrupt:
            return 130
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
