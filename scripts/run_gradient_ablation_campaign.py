"""One entry point for walkthroughs 111-113: gradient alignment and credit-signal ablations.

Runs, with every completed piece reused:
  A. gradient analysis of the pinned CF controls' existing checkpoints
     (its first step trains the missing 8x8 vanilla critic: 500k steps, seed 1587);
  B. the factual-score / shuffled-CF ablations (plus a CF control rerun with full
     checkpoint retention unless --no-rerun-control), with plots and AUC tables;
  C. gradient analysis of the rerun controls' full checkpoint history.
A runs alongside B; C starts when B finishes. ``--tmux`` detaches the whole campaign.
"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
LOGS = ROOT / "results/gradient_ablation_campaigns"
SESSION = "epymarl-maca"


def run(command, log):
    print(f"$ {shlex.join(command)}\n  log: {log}", flush=True)
    with open(log, "a") as stream:
        code = subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
    if code:
        raise RuntimeError(f"Step failed ({code}); see {log}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tmux", action="store_true", help="run detached in a tmux window")
    parser.add_argument("--no-rerun-control", action="store_true",
                        help="skip the CF control rerun (and step C); Exp 1 then covers final checkpoints only")
    parser.add_argument("--max-parallel", type=int, default=12, help="concurrent training runs in step B")
    parser.add_argument("--workers", type=int, default=8, help="parallel checkpoint analyses in steps A and C")
    parser.add_argument("--reference-episodes", type=int, default=4000)
    parser.add_argument("--intrinsic-episodes", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true", help="tiny non-scientific end-to-end check")
    parser.add_argument("--dry-run", action="store_true", help="print every step's plan without running")
    args = parser.parse_args(argv)
    python = sys.executable
    if args.tmux:
        LOGS.mkdir(parents=True, exist_ok=True)
        if subprocess.run(["tmux", "has-session", "-t", "=" + SESSION], capture_output=True).returncode:
            subprocess.run(["tmux", "new-session", "-d", "-s", SESSION, "-c", str(ROOT)], check=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        fd, log = tempfile.mkstemp(prefix=f"campaign_{stamp}_", suffix=".log", dir=LOGS)
        os.close(fd)
        command = [python, "-u", str(Path(__file__).resolve()),
                   *[a for a in (argv if argv is not None else sys.argv[1:]) if a != "--tmux"]]
        window = subprocess.check_output([
            "tmux", "new-window", "-d", "-P", "-F", "#{window_id}", "-t", SESSION + ":",
            "-n", "grad-ablation", "-c", str(ROOT), f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1",
        ], text=True).strip()
        print(f"Started {SESSION} window {window}; log: {log}\nAttach: tmux attach -t {SESSION}", flush=True)
        return

    # Smoke checks use 15x15 only: its vanilla teacher exists, so nothing real is trained for it.
    common = ["--smoke", "--tasks", "15x15_4p3f"] if args.smoke else []
    analysis = [python, "-u", str(SCRIPTS / "analyze_checkpoint_gradients.py"), "--workers", str(args.workers),
                "--reference-episodes", str(args.reference_episodes),
                "--intrinsic-episodes", str(args.intrinsic_episodes), *common]
    ablations = [python, "-u", str(SCRIPTS / "run_credit_signal_ablations.py"),
                 "--max-parallel", str(args.max_parallel), *common]
    if not args.no_rerun_control:
        ablations.append("--rerun-control")
    if args.dry_run:
        for command in (analysis + ["--dry-run"], ablations + ["--dry-run"]):
            print(f"$ {shlex.join(command)}", flush=True)
            subprocess.call(command, cwd=ROOT)
        if not args.no_rerun_control:
            print("Step C: analyze_checkpoint_gradients.py --control-campaign <step B output> (after B completes)")
        return

    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_a, log_b, log_c = (LOGS / f"{stamp}_{name}.log" for name in ("A_analysis", "B_ablations", "C_rerun_analysis"))
    # The teacher must exist before A analyses; B never needs it, so both start now.
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(run, analysis, log_a)
        b = pool.submit(run, ablations, log_b)
        a.result()
        print("Step A complete", flush=True)
        b.result()
        print("Step B complete", flush=True)
    if not args.no_rerun_control:
        campaign = next(line.split("Completed: ", 1)[1].strip() for line in reversed(Path(log_b).read_text().splitlines())
                        if line.startswith("Completed: "))
        run(analysis + ["--control-campaign", campaign], log_c)
        print("Step C complete", flush=True)
    print(f"Campaign finished. Logs: {log_a}, {log_b}" + ("" if args.no_rerun_control else f", {log_c}"), flush=True)


if __name__ == "__main__":
    main()
