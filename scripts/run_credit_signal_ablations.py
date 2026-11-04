"""Factual-score and shuffled-CF credit ablations against the pinned per-task MACA controls.

Four arms per task: existing vanilla MAPPO, the existing CF control, common factual
score (beta from the offline RMS calibration), and shuffled CF credit (control beta).
Every arm copies the control's exact command and changes only the signal, beta and
run identity. ``--rerun-control`` also retrains the CF control with full checkpoint
retention, providing the time-course checkpoints for gradient analysis.
Completed runs with the same settings are reused; plots and AUC tables are written
at the end for every task.
"""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_paths import budget_name, create_run_directory, resolve_result_path, settings_for  # noqa: E402

DEFAULT_MANIFEST = ROOT / "scripts/manifests/credit_signal_controls.json"
PARENT = ROOT / "results/credit_signal_ablations"
IDENTITY_KEYS = ("name", "label", "local_results_path")
LABELS = {"mappo": "Vanilla MAPPO", "cf_control": "CF credit (pinned control)",
          "cf_control_rerun": "CF credit (control rerun, current code)",
          "factual_score": "Common factual score", "shuffled_cf_credit": "Shuffled CF credit"}
COLORS = {"mappo": "#2563eb", "cf_control": "#dc2626", "cf_control_rerun": "#f97316",
          "factual_score": "#15803d", "shuffled_cf_credit": "#7c3aed"}


def control_jobs(env, spec):
    commands = json.loads(resolve_result_path(ROOT / spec["control_commands"]).read_text())
    jobs = [j for stage in commands for j in (stage["jobs"] if "jobs" in stage else [stage])]
    chosen = {}
    for job in jobs:
        if job["method"] == spec["control_method"] and job_task(job) == env:
            chosen.setdefault(job["seed"], []).append(job)
    seeds = [run["seed"] for run in spec["runs"]]
    out = {}
    for seed in seeds:
        matches = chosen.get(seed, [])
        if len(matches) != 1:
            raise ValueError(f"Expected one control command for seed {seed}, found {len(matches)}")
        out[seed] = matches[0]
    return out


def job_task(job):
    return settings_for(job)["env_args.key"]


def make_job(control, method, output, task_short, campaign, overrides, smoke):
    head = control["command"][:control["command"].index("with") + 1]
    head = [sys.executable, "-u", str(ROOT / "src/main.py"), *[a for a in head if a.startswith("--")], "with"]
    settings = settings_for(control)
    settings.update({"name": f"{method}_{campaign}", "label": campaign,
                     "local_results_path": str(output / task_short / method), **overrides})
    if smoke:
        settings.update({"t_max": 2000, "test_nepisode": 10, "test_interval": 500, "log_interval": 500,
                         "runner_log_interval": 500, "learner_log_interval": 500})
    budget = int(settings["t_max"])
    return {"method": method, "seed": control["seed"], "budget_steps": budget, "task": job_task(control),
            "command": head + [f"{k}={v}" for k, v in settings.items()]}


def scientific_settings(job):
    """Settings that define the experiment (run identity excluded) for exact-reuse matching."""
    return {k: v for k, v in settings_for(job).items() if k not in IDENTITY_KEYS}


def load_calibration(manifest_path, manifest):
    digest = sha256(manifest_path.read_bytes()).hexdigest()
    path = PARENT / f"calibration_{digest[:12]}.json"
    if not path.exists():
        from calibrate_intrinsic_score import main as calibrate
        calibrate(["--manifest", str(manifest_path), "--output", str(path)])
    calibration = json.loads(path.read_text())
    if calibration["manifest_sha256"] != digest:
        raise ValueError("Calibration does not match the control manifest")
    return path, calibration


def plan_jobs(manifest, calibration, output, campaign, args):
    jobs, stages = [], []
    for env, spec in manifest["tasks"].items():
        if args.tasks and spec["short"] not in args.tasks:
            continue
        controls = control_jobs(env, spec)
        if args.seeds:
            controls = {s: j for s, j in controls.items() if s in args.seeds}
        cal = calibration["tasks"][env]
        legacy = {k: v for k, v in spec.get("legacy_overrides", {}).items()}
        arms = {"factual_score": {"maca.intrinsic_signal": "factual_score", "maca.beta": repr(cal["direct_beta"])},
                "shuffled_cf_credit": {"maca.intrinsic_signal": "shuffled_cf_credit", "maca.beta": repr(spec["beta"])}}
        if args.rerun_control:
            arms["cf_control_rerun"] = {"checkpoint_retention": "all",
                                        "save_model_interval": spec["rerun_save_interval"]}
        for method, overrides in arms.items():
            for seed, control in sorted(controls.items()):
                jobs.append(make_job(control, method, output, spec["short"], campaign,
                                     {**legacy, **overrides}, args.smoke))
        stages.append({"environment": env, "task": spec["short"], "tag": manifest.get("tag"), "seeds": sorted(controls),
                       "budget_steps": 2000 if args.smoke else spec["budget_steps"],
                       "auc_windows": [2000] if args.smoke else spec["auc_windows"],
                       "vanilla_runs": spec["vanilla_runs"],
                       "control_runs": {run["seed"]: run["sacred"] for run in spec["runs"] if run["seed"] in controls},
                       "direct_beta": cal["direct_beta"], "cf_beta": spec["beta"],
                       "rms_ratio_k": cal["rms_ratio_k"], "methods": list(arms)})
    return jobs, stages


def find_reusable(signature):
    for path in PARENT.glob("*/experiment_plan.json"):
        recorded = json.loads(path.read_text())
        if recorded.get("signature") == signature and recorded.get("status") != "abandoned":
            return path.parent
    return None


def runs_by_seed(paths):
    out = {}
    for path in paths:
        folder = ROOT / path
        config = json.loads((folder / "config.json").read_text())
        if json.loads((folder / "run.json").read_text())["status"] != "COMPLETED":
            raise ValueError(f"Incomplete reference run {folder}")
        out[int(config["seed"])] = str(folder)
    return out


def auc_tables(stage, cohorts, directory, window):
    from plot_shared_suite import metric_series
    from analyze_checkpoint_gradients import write_csv  # union of fields across rows
    from summarize_lbf_cf_auc import normalized_auc
    from summarize_best_maca_auc import exact_paired_pvalue
    series = {}
    for method, runs in cohorts.items():
        for seed, folder in runs.items():
            metrics = json.loads((resolve_result_path(folder) / "metrics.json").read_text())
            series[method, int(seed)] = metric_series(metrics, "test_return_mean")
    start = max(steps[0] for steps, _ in series.values())
    stop = min(float(window), min(steps[-1] for steps, _ in series.values()))
    seeds = stage["seeds"]
    aucs = {m: np.array([normalized_auc(*series[m, s], start, stop) for s in seeds]) for m in cohorts}
    per_seed = [{"task": stage["task"], "method": m, "seed": s, "auc": float(v), "window_start": start,
                 "window_stop": stop} for m in cohorts for s, v in zip(seeds, aucs[m])]
    summary = []
    for m in cohorts:
        row = {"task": stage["task"], "method": m, "label": LABELS[m], "mean_auc": float(aucs[m].mean()),
               "sample_sd": float(aucs[m].std(ddof=1)) if len(seeds) > 1 else 0.0, "n_seeds": len(seeds),
               "window_start": start, "window_stop": stop}
        for ref in ("cf_control", "mappo"):
            if m != ref:
                delta = aucs[m] - aucs[ref]
                row[f"paired_delta_vs_{ref}"] = float(delta.mean())
                row[f"exact_paired_p_vs_{ref}"] = exact_paired_pvalue(delta)
                row[f"seed_deltas_vs_{ref}"] = ";".join(f"{d:.4f}" for d in delta)
        summary.append(row)
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "auc_per_seed.csv", per_seed)
    write_csv(directory / "auc_summary.csv", summary)
    return summary


def compare(stage, output, new_runs):
    from plot_lbf_experiment import plot_experiment
    cohorts = {"mappo": runs_by_seed(stage["vanilla_runs"]),
               "cf_control": {int(s): str(ROOT / p) for s, p in stage["control_runs"].items()}, **new_runs}
    cohorts = {m: {s: p for s, p in runs.items() if s in stage["seeds"]} for m, runs in cohorts.items()}
    task_dir = output / stage["task"]
    meta = {"number": 1, "task": stage["task"], "environment": stage["environment"],
            "budget_steps": stage["budget_steps"],
            "plot_labels": {m: LABELS[m] for m in cohorts}, "plot_colors": {m: COLORS[m] for m in cohorts},
            "plot_title": f"{stage['task']} · credit-signal ablations" + (f" ({stage['tag']})" if stage.get("tag") else ""),
            "plot_note": (f"Factual-score beta {stage['direct_beta']:.4g} (RMS-matched, k={stage['rms_ratio_k']:.3f}); "
                          f"CF/shuffled beta {stage['cf_beta']}")}
    (task_dir).mkdir(parents=True, exist_ok=True)
    (task_dir / "comparison_sources.json").write_text(json.dumps({"stage": meta, "cohorts": cohorts}, indent=2) + "\n")
    results = {}
    for window in stage["auc_windows"]:
        directory = task_dir if window == stage["budget_steps"] else task_dir / f"window_{window // 1000}k"
        plot_experiment(meta, cohorts, directory, limit=window)
        results[window] = auc_tables(stage, cohorts, directory / "auc", window)
    return results


def launch_tmux(args):
    import os
    import subprocess
    import tempfile
    from datetime import datetime, timezone
    session = "epymarl-maca"
    PARENT.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode:
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    fd, log = tempfile.mkstemp(prefix=f"launch_{stamp}_", suffix=".log", dir=PARENT)
    os.close(fd)
    command = [sys.executable, "-u", str(Path(sys.argv[0]).resolve()), *[a for a in sys.argv[1:] if a != "--tmux"]]
    window = subprocess.check_output([
        "tmux", "new-window", "-d", "-P", "-F", "#{window_id}", "-t", session + ":", "-n", "signal-ablation",
        "-c", str(ROOT), f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1"], text=True).strip()
    print(f"Started {session} window {window}; log: {log}\nAttach: tmux attach -t {session}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tasks", nargs="*", help="short task names (default: all)")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--rerun-control", action="store_true",
                        help="also retrain the CF control with checkpoint_retention=all")
    parser.add_argument("--max-parallel", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="2k-step non-scientific check")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--tmux", action="store_true", help="run detached in a tmux window")
    args = parser.parse_args(argv)
    if args.tmux:
        return launch_tmux(args)
    if args.smoke and not args.seeds:
        args.seeds = [1587]
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    calibration_path, calibration = load_calibration(manifest_path, manifest)

    preview, _ = plan_jobs(manifest, calibration, PARENT / "preview", "preview", args)
    signature = sha256(json.dumps(sorted((j["method"], j["seed"], json.dumps(scientific_settings(j), sort_keys=True))
                                         for j in preview)).encode()).hexdigest()
    tasks = sorted({j["task"] for j in preview})
    short = "+".join(manifest["tasks"][t]["short"] for t in tasks)
    methods = "+".join(dict.fromkeys(j["method"] for j in preview))
    budgets = "-".join(budget_name(b) for b in sorted({j["budget_steps"] for j in preview}))
    tag = f"{manifest['tag']}__" if manifest.get("tag") else ""
    description = f"{short}__{tag}{methods}__reward-norm__{budgets}__{len({j['seed'] for j in preview})}seeds"
    output = args.resume.resolve() if args.resume else (None if args.dry_run else find_reusable(signature))
    if output is not None:
        print(f"Reusing campaign with identical settings: {output}", flush=True)
    else:
        output = create_run_directory(PARENT, description, args.dry_run)
    campaign = output.name if not args.resume else json.loads((output / "experiment_plan.json").read_text())["campaign"]
    jobs, stages = plan_jobs(manifest, calibration, output, campaign, args)
    print(f"Output: {output}", flush=True)
    print(f"Calibration: {calibration_path}", flush=True)
    for stage in stages:
        print(f"  {stage['task']}: direct beta {stage['direct_beta']:.6g} (k={stage['rms_ratio_k']:.4f}), "
              f"CF/shuffled beta {stage['cf_beta']}, seeds {stage['seeds']}")
    if args.dry_run:
        for job in jobs:
            print(shlex.join(job["command"]))
        return output
    from run_comparison import Job, run_pool
    from run_lbf_level_experiments import completed_runs
    with (output / ".campaign.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = {"campaign": campaign, "signature": signature, "smoke": args.smoke,
                "calibration": str(calibration_path), "manifest": str(manifest_path), "stages": stages, "jobs": jobs}
        (output / "experiment_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        (output / "commands.json").write_text(json.dumps(jobs, indent=2) + "\n")

        def done(job):
            name = settings_for(job)["name"]
            return completed_runs(job["task"], "maca_mappo", [job["seed"]], planned={job["seed"]: name},
                                  required=False, minimum_budget=job["budget_steps"])
        pending = [j for j in jobs if not done(j)]
        print(f"{len(jobs) - len(pending)} of {len(jobs)} runs already complete", flush=True)
        if pending:
            run_pool([Job(**{k: j[k] for k in ("method", "seed", "command", "budget_steps")}) for j in pending],
                     output, args.max_parallel)
        summaries = {}
        for stage in stages:
            new_runs = {}
            for method in stage["methods"]:
                runs = {}
                for job in (j for j in jobs if j["task"] == stage["environment"] and j["method"] == method):
                    found = done(job)
                    if job["seed"] not in found:
                        raise RuntimeError(f"Run did not complete: {method} seed {job['seed']}")
                    runs[job["seed"]] = found[job["seed"]]
                new_runs[method] = runs
            summaries[stage["task"]] = compare(stage, output, new_runs)
        (output / "auc_overview.json").write_text(json.dumps(summaries, indent=2, default=float) + "\n")
        (output / "campaign_status.json").write_text('{"status": "completed"}\n')
        print(f"Completed: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
