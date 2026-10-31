"""Four-task MACA beta/ramp sweep, matched seeds, one eight-trainer pool."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import itertools
import json
import os
from pathlib import Path
import random
import shlex
import signal
import subprocess
import sys
import tempfile

import numpy as np
import yaml

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path, settings_for
from plot_lbf_experiment import plot_experiment
from plot_shared_suite import metric_series, write_csv
from run_comparison import Job, ROOT, print_resources, resources, run_pool
from run_lbf_level_experiments import SEEDS, completed_runs, existing_baseline
from summarize_lbf_cf_auc import normalized_auc
from summarize_best_maca_auc import SCIENTIFIC_KEYS

BETAS = (.008, .01, .03, .065, .1, .2, .3, .5)
RAMPS = (.1, .2, .7, .35)
PAIR_SEED = 20261030
BASELINES = {
    "15x15_4p_3f": "results/shared_suite/20261027T133022Z_x3wfvax9",
    "15x15_3p_5f": "results/lbf_level_experiments/levels__lbf6tasks__mappo+maca-b0p1__reward-norm__3m-4m__4seeds__20261027T222133Z_wuzdz8if",
}
TASKS = (
    ("10x10_3p_3f_2s", "2s-10x10-3p-3f", 3_000_000, 10, 3, 3, 2),
    ("15x15_4p_3f", "15x15-4p-3f", 3_000_000, 15, 4, 3, 15),
    ("15x15_3p_5f", "15x15-3p-5f", 4_000_000, 15, 3, 5, 15),
    ("20x20_4p_3f", "20x20-4p-3f", 5_000_000, 20, 4, 3, 20),
)
COLORS = ("#dc2626", "#d97706", "#15803d", "#7c3aed", "#0891b2", "#be185d", "#475569")


def sample_pairs():
    # One reproducible draw, shared across tasks; training RNGs are independent.
    return random.Random(PAIR_SEED).sample(list(itertools.product(BETAS, RAMPS)), 6)


def stages_for(output, smoke=False):
    stages = []
    for number, (task, native, budget, size, players, food, sight) in enumerate(TASKS, 1):
        folder = Path(output) / task
        variants = [("signed_v", .08, .35), ("cumulative_v", .08, .35)] if number == 1 else [
            ("cumulative_v", beta, ramp) for beta, ramp in sample_pairs()]
        if number == 4:
            variants.append(("signed_v", .06, .35))
        methods = {}
        for score, beta, ramp in variants:
            method = f"maca_{score}_b{beta:g}_r{ramp:g}".replace(".", "p")
            methods[method] = {"score_kind": "mean_value" if score == "signed_v" else "cumulative_value_mean",
                               "return_sign_switch": score == "signed_v", "beta": beta, "beta_ramp": ramp}
        labels = {"mappo": "Vanilla MAPPO"}
        for method, config in methods.items():
            score = "±V" if config["return_sign_switch"] else "Cumulative reward + mean V"
            labels[method] = f"{score} · β={config['beta']:g} · ramp={config['beta_ramp']:g}"
        stage = dict(number=number, task=task, environment=f"lbforaging:Foraging-{native}-v3",
            budget_steps=6000 if smoke else budget, output=str(folder), seeds=list(SEEDS), smoke=smoke,
            baseline_suite=BASELINES.get(task, ""), methods=methods,
            plot_labels=labels, plot_colors={"mappo": "#2563eb", **dict(zip(methods, COLORS))},
            plot_title=task.replace("_", " · "),
            plot_note="Splice mixer; agent + food levels; shape R < 1; environment reward normalization",
            native_dimensions=[size, size, players, food, sight], jobs=[])
        for method in (["mappo"] if not stage["baseline_suite"] else []) + list(methods):
            for seed in SEEDS:
                maca = method != "mappo"
                settings = {
                    "seed": seed, "env_args.key": stage["environment"], "env_args.time_limit": 50,
                    "common_reward": True, "reward_scalarisation": "sum", "t_max": stage["budget_steps"],
                    "use_cuda": False, "test_nepisode": 10 if smoke else 100,
                    "test_interval": 1000 if smoke else 50000, "log_interval": 1000 if smoke else 10000,
                    "runner_log_interval": 1000 if smoke else 10000, "learner_log_interval": 1000 if smoke else 10000,
                    "save_model": not smoke, "save_model_interval": 100000,
                    "label": Path(output).name, "name": f"{task}_{method}_{Path(output).name}",
                    "local_results_path": str(folder),
                }
                if maca:
                    settings.update({f"maca.{key}": value for key, value in methods[method].items()})
                    settings.update({"maca.shape_nonperfect": True, "maca.counterfactual_mode": "splice"})
                command = [sys.executable, "-u", str(ROOT / "src/main.py"),
                           "--config=" + ("maca_mappo" if maca else "mappo"), "--env-config=gymma", "with"]
                command += [f"{key}={value}" for key, value in settings.items()]
                stage["jobs"].append(asdict(Job(method, seed, command, stage["budget_steps"])))
        stages.append(stage)
    return stages


def preflight(stages):
    """Check native task rules and pin the two existing vanilla cohorts."""
    sys.path.insert(0, str(ROOT / "src"))
    import gymnasium as gym
    from maca.lbf_registration import ensure_lbf_task
    from maca.config import MACAConfig
    from modules.maca_adapter import state_from_board, state_from_observations
    from envs.gymma import GymmaWrapper
    for stage in stages:
        ensure_lbf_task(stage["environment"])
        env = GymmaWrapper(stage["environment"], 50, None, SEEDS[0], True, "sum")
        try:
            obs, _ = env.reset(seed=SEEDS[0])
            native = env._env.unwrapped
            actual = [native.rows, native.cols, native.n_agents,
                      gym.spec(stage["environment"].split(":")[-1]).kwargs["max_num_food"], native.sight]
            if actual != stage["native_dimensions"] or native.force_coop or native._max_episode_steps != 50:
                raise ValueError(f"Wrong native task rules: {stage['environment']}: {actual}")
            config = MACAConfig.from_env_name(stage["environment"])
            if native.sight < native.rows:
                state_from_board(env.get_maca_board(), obs, config)
            else:
                state_from_observations(obs, config)
        finally:
            env.close()
        if stage["baseline_suite"]:
            pinned = existing_baseline(stage)
            expected = {}
            for filename in ("default.yaml", "envs/gymma.yaml", "algs/mappo.yaml"):
                expected.update(yaml.safe_load((ROOT / "src/config" / filename).read_text()))
            expected.update(common_reward=True, reward_scalarisation="sum", use_cuda=False)
            for path in pinned.values():
                recorded = json.loads((Path(path) / "config.json").read_text())
                if any(recorded.get(key) != expected.get(key) for key in SCIENTIFIC_KEYS):
                    raise ValueError(f"Baseline policy/normalization differs from stock MAPPO: {path}")
                if recorded["env_args"] != dict(key=stage["environment"], time_limit=50, pretrained_wrapper=None):
                    raise ValueError(f"Baseline environment differs: {path}")
            if stage.get("baseline_runs") and stage["baseline_runs"] != {str(k): v for k, v in pinned.items()}:
                raise ValueError("Pinned baseline sources changed")
            stage["baseline_runs"] = {str(k): v for k, v in pinned.items()}


def discover(stage, method, required=True):
    if method == "mappo" and stage["baseline_suite"]:
        return stage["baseline_runs"]
    planned = {j["seed"]: settings_for(j)["name"] for j in stage["jobs"] if j["method"] == method}
    return completed_runs(stage["environment"], "mappo" if method == "mappo" else "maca_mappo",
        stage["seeds"], planned=planned, required=required, minimum_budget=stage["budget_steps"])


def write_auc(stages, all_cohorts, output):
    """Exact piecewise-linear AUC; one shared observed window per task/metric."""
    lines = ["MACA sweep AUC comparisons", "Normalized AUC = integral(return) / observed window length.",
             "Unsmoothed logged points; no extrapolation. SD is sample SD across four seeds.",
             "Deltas are paired by seed against vanilla. Rankings are descriptive on these seeds.", ""]
    summary, individual = [], []
    for stage in stages:
        cohorts = all_cohorts[stage["task"]]
        for metric in ("test_return_mean", "return_mean"):
            series = {}
            for method, paths in cohorts.items():
                if {int(s) for s in paths} != set(stage["seeds"]):
                    raise ValueError("AUC requires all four matched seeds")
                for seed, path in paths.items():
                    path = resolve_result_path(path)
                    config = json.loads((path / "config.json").read_text())
                    if (json.loads((path / "run.json").read_text())["status"] != "COMPLETED"
                            or config["seed"] != int(seed) or config["env_args"]["key"] != stage["environment"]
                            or config["t_max"] < stage["budget_steps"]):
                        raise ValueError(f"Wrong or incomplete AUC source: {path}")
                    series[method, int(seed)] = metric_series(json.loads((path / "metrics.json").read_text()), metric)
            start = max(x[0] for x, _ in series.values())
            stop = min(stage["budget_steps"], min(x[-1] for x, _ in series.values()))
            aucs = {key: normalized_auc(x, y, start, stop) for key, (x, y) in series.items()}
            baseline = np.array([aucs["mappo", seed] for seed in stage["seeds"]])
            lines += [f"{stage['task']} | {metric} | common window {start:g}–{stop:g} steps"]
            ranked = sorted(cohorts, key=lambda m: -np.mean([aucs[m, seed] for seed in stage["seeds"]]))
            for method in ranked:
                values = np.array([aucs[method, seed] for seed in stage["seeds"]])
                deltas = values - baseline
                lines += [f"  {stage['plot_labels'][method]}: AUC {values.mean():.6f} ± {values.std(ddof=1):.6f}; "
                          f"paired Δ {deltas.mean():+.6f} ± {deltas.std(ddof=1):.6f}"]
                lines += ["    " + "; ".join(f"seed {seed}: {v:.6f} (Δ {d:+.6f})"
                    for seed, v, d in zip(stage["seeds"], values, deltas))]
                summary.append(dict(task=stage["task"], metric=metric, method=method,
                    label=stage["plot_labels"][method], start_step=float(start), stop_step=float(stop),
                    mean_auc=float(values.mean()), sample_sd=float(values.std(ddof=1)),
                    mean_paired_delta=float(deltas.mean()), paired_delta_sd=float(deltas.std(ddof=1))))
                individual.extend(dict(task=stage["task"], metric=metric, method=method, seed=seed,
                    auc=float(value), delta_vs_vanilla=float(delta))
                    for seed, value, delta in zip(stage["seeds"], values, deltas))
            lines.append("")
    write_csv(Path(output) / "auc_summary.csv", summary)
    write_csv(Path(output) / "auc_per_seed.csv", individual)
    # Publish the requested text report last, after every task and metric succeeds.
    report = Path(output) / "auc_comparisons.txt"
    temporary = report.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(report)


def run_stages(stages, output, parallel=8):
    output = Path(output)
    state = dict(status="running", phase="preparing", max_parallel=parallel)
    def record(**updates):
        state.update(updates)
        temporary = output / "campaign_status.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(output / "campaign_status.json")
    try:
        pending = []
        for stage in stages:
            Path(stage["output"]).mkdir(parents=True, exist_ok=True)
            completed = {(method, int(seed)) for method in ("mappo", *stage["methods"])
                         for seed in discover(stage, method, required=False)}
            # Prefix only pool IDs/log names: Sacred scientific method identities stay unchanged.
            pending.extend(replace(Job(**job), method=f"{stage['task']}__{job['method']}")
                           for job in stage["jobs"] if (job["method"], job["seed"]) not in completed)
        record(phase="training", pending_jobs=len(pending))
        if pending:
            run_pool(pending, output, parallel)
        record(phase="plotting", pending_jobs=0)
        all_cohorts = {}
        for stage in stages:
            cohorts = {method: discover(stage, method) for method in ("mappo", *stage["methods"])}
            folder = Path(stage["output"])
            source = dict(stage={k: v for k, v in stage.items() if k != "jobs"},
                          cohorts=cohorts, limit=stage["budget_steps"])
            (folder / "comparison_sources.json").write_text(json.dumps(source, indent=2) + "\n")
            plot_experiment(stage, cohorts, folder)
            for method in stage["methods"]:
                comparison = folder / method
                comparison.mkdir(exist_ok=True)
                pair = {"mappo": cohorts["mappo"], method: cohorts[method]}
                pair_source = {**source, "cohorts": pair}
                (comparison / "comparison_sources.json").write_text(json.dumps(pair_source, indent=2) + "\n")
                plot_experiment(stage, pair, comparison)
            all_cohorts[stage["task"]] = cohorts
        record(phase="auc")
        write_auc(stages, all_cohorts, output)
        record(status="completed", phase="completed")
    except BaseException as error:
        record(status="cancelled" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="6k steps, four seeds, existing baselines")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-parallel", type=int, default=8)
    args = parser.parse_args(argv)
    if args.max_parallel < 1:
        parser.error("Concurrency must be positive")
    if args.dry_run and (args.tmux or args.resume):
        parser.error("Use --dry-run separately from --tmux/--resume")
    parent = ROOT / "results/large_lbf_sweep"
    if args.resume:
        output = resolve_result_path(args.resume)
        stages = json.loads((output / "experiment_plan.json").read_text())
        expected = stages_for(output, stages[0]["smoke"])
        identity = ("task", "environment", "budget_steps", "seeds", "methods", "jobs", "baseline_suite")
        if [[s.get(k) for k in identity] for s in stages] != [[s[k] for k in identity] for s in expected]:
            parser.error("Resume a matching large LBF sweep plan with its original commands")
        if args.smoke and not stages[0]["smoke"]:
            parser.error("Cannot resume full training with --smoke")
    if args.tmux:
        parent.mkdir(parents=True, exist_ok=True)
        session = "epymarl-maca"
        if subprocess.run(["tmux", "has-session", "-t", "=" + session], capture_output=True).returncode:
            subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT)], check=True)
        fd, log = tempfile.mkstemp(prefix="launch_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_",
                                   suffix=".log", dir=parent)
        os.close(fd)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--max-parallel", str(args.max_parallel)]
        if args.smoke:
            command.append("--smoke")
        if args.resume:
            command += ["--resume", str(output)]
        window = subprocess.check_output(["tmux", "new-window", "-d", "-P", "-F", "#{window_id}",
            "-t", session + ":", "-n", "large-lbf-sweep", "-c", str(ROOT),
            f"exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1"], text=True).strip()
        print(f"Started {session} window {window}; log: {log}", flush=True)
        return 0
    if not args.resume:
        preview = stages_for(parent / "preview", args.smoke)
        jobs = [j for s in preview for j in s["jobs"]]
        description = describe_jobs(jobs, [s["task"] for s in preview]).replace(
            "multi-method-comparison", "vanilla+maca-b0p008-0p5-random6+signedV")
        output = create_run_directory(parent, description, args.dry_run)
        stages = stages_for(output, args.smoke)
    jobs = [j for s in stages for j in s["jobs"]]
    print(f"Output: {output}\n{len(jobs)} new runs, {sum(j['budget_steps'] for j in jobs):,} policy steps; "
          f"one pool of {args.max_parallel}; seeds {SEEDS}", flush=True)
    print(f"Shared random beta/ramp pairs (draw seed {PAIR_SEED}): {sample_pairs()}", flush=True)
    preflight(stages)
    if args.dry_run:
        for stage in stages:
            print(f"{stage['task']}: {len(stage['jobs'])} new runs; baseline: {stage['baseline_suite'] or 'train fresh'}")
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
            (output / "random_pairs.json").write_text(json.dumps(dict(draw_seed=PAIR_SEED, pairs=sample_pairs()), indent=2) + "\n")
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
    print(f"Sweep complete. AUC report: {output / 'auc_comparisons.txt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
