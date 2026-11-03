"""Checkpoint gradient alignment of MACA's injected rewards (walkthroughs 111-113).

Step 1 prepares any missing frozen vanilla critic declared in the manifest (8x8:
vanilla MAPPO 500k steps, seed 1587, exporting teacher.th with reward moments).
Step 2 analyses every available checkpoint of the pinned CF controls without
training or changing them. Step 3 writes CSV/JSON outputs and the figures.
Completed per-checkpoint results are cached by source hashes and settings, so
identical analyses are never recomputed.
"""

import argparse
import csv
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_paths import create_run_directory, resolve_result_path  # noqa: E402

DEFAULT_MANIFEST = ROOT / "scripts/manifests/gradient_alignment.json"
CACHE = ROOT / "results/gradient_alignment/cache"
SHORT = {"lbforaging:Foraging-8x8-2p-2f-coop-v3": "8x8_2p2f_coop",
         "lbforaging:Foraging-15x15-4p-3f-v3": "15x15_4p3f"}
ANALYSIS_VERSION = 1


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    controls = json.loads((ROOT / manifest["controls"]).read_text())
    return manifest, controls


# ---------------------------------------------------------------- step 1: teachers

def teacher_job(env, spec, directory):
    name = f"mappo_{directory.name}"
    settings = {"seed": spec["seed"], "env_args.key": env, "env_args.time_limit": spec["time_limit"],
                "common_reward": True, "reward_scalarisation": "sum", "use_cuda": False,
                "t_max": spec["steps"], "test_nepisode": 100, "test_interval": 50000,
                "log_interval": 10000, "runner_log_interval": 10000, "learner_log_interval": 10000,
                "save_model": True, "save_model_interval": 100000,
                "local_results_path": str(directory / "mappo"), "label": directory.name, "name": name}
    command = [sys.executable, "-u", str(ROOT / "src/main.py"), "--config=mappo", "--env-config=gymma", "with"]
    return {"method": "mappo", "seed": spec["seed"], "budget_steps": spec["steps"],
            "command": command + [f"{k}={v}" for k, v in settings.items()]}


def prepare_teacher(env, spec, dry_run=False):
    path = ROOT / spec["path"]
    if path.exists():
        print(f"[teacher] {SHORT[env]}: using {path}", flush=True)
        return path
    if "train" not in spec:
        raise FileNotFoundError(f"Declared teacher is missing and has no training recipe: {path}")
    directory = path.parent
    job = teacher_job(env, spec["train"], directory)
    if dry_run:
        print(f"[teacher] {SHORT[env]}: would train vanilla MAPPO {spec['train']['steps']} steps -> {path}")
        print("  " + " ".join(job["command"]))
        return path
    from run_comparison import Job, run_pool
    from run_lbf_level_experiments import completed_runs
    from plot_lbf_experiment import plot_experiment
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return path
        (directory / "commands.json").write_text(json.dumps([job], indent=2) + "\n")
        name = job["command"][-1].split("=", 1)[1]
        seed = spec["train"]["seed"]

        def done():
            return completed_runs(env, "mappo", [seed], planned={seed: name}, required=False,
                                  minimum_budget=spec["train"]["steps"])
        runs = done()
        if not runs:
            print(f"[teacher] {SHORT[env]}: training vanilla MAPPO {spec['train']['steps']} steps", flush=True)
            run_pool([Job(**job)], directory / "mappo", 1)
            runs = done()
        if seed not in runs:
            raise RuntimeError(f"Vanilla teacher run did not complete for {env}")
        models = list((directory / "mappo/models").glob(f"{name}_seed{seed}_*"))
        if len(models) != 1:
            raise RuntimeError(f"Expected one teacher model directory, found {models}")
        latest = max((p for p in models[0].iterdir() if p.name.isdigit()), key=lambda p: int(p.name))
        if int(latest.name) < spec["train"]["steps"] or not (latest / "teacher.th").exists():
            raise RuntimeError("Vanilla run is missing its final teacher checkpoint")
        shutil.copyfile(latest / "teacher.th", path)
        (directory / "teacher_source.json").write_text(json.dumps(
            {"run": runs[seed], "checkpoint": str(latest / "teacher.th"),
             "source_step": int(latest.name), "seed": seed, "task": env}, indent=2) + "\n")
        stage = {"number": 1, "task": SHORT[env], "environment": env, "budget_steps": spec["train"]["steps"],
                 "plot_title": f"{SHORT[env]} · vanilla teacher preparation",
                 "plot_note": "One seed; frozen environmental baseline for gradient analysis"}
        plot_experiment(stage, {"mappo": runs}, directory)
    return path


# ---------------------------------------------------------------- step 2: checkpoints

def rerun_control_runs(campaign, tasks):
    """Replace pinned control runs by a campaign's completed cf_control_rerun runs."""
    from run_lbf_level_experiments import completed_runs
    from experiment_paths import settings_for
    plan = json.loads((campaign / "experiment_plan.json").read_text())
    out = {}
    for env, spec in tasks.items():
        jobs = [j for j in plan["jobs"] if j["task"] == env and j["method"] == "cf_control_rerun"]
        if not jobs:
            continue
        runs = []
        for job in jobs:
            found = completed_runs(env, "maca_mappo", [job["seed"]], planned={job["seed"]: settings_for(job)["name"]},
                                   required=False, minimum_budget=job["budget_steps"])
            if job["seed"] not in found:
                raise RuntimeError(f"Rerun control seed {job['seed']} for {env} has not completed")
            runs.append({"seed": job["seed"], "sacred": str(Path(found[job["seed"]]).relative_to(ROOT))})
        out[env] = {**spec, "runs": runs}
    if not out:
        raise ValueError(f"{campaign} has no cf_control_rerun jobs (launch the ablations with --rerun-control)")
    return out


def discover_checkpoints(sacred, seed):
    config = json.loads((ROOT / sacred / "config.json").read_text())
    if int(config["seed"]) != int(seed):
        raise ValueError(f"{sacred}: seed mismatch")
    base = resolve_result_path(config["local_results_path"]) / "models"
    dirs = sorted(base.glob(f"{config['name']}_seed{seed}_*"))
    if len(dirs) != 1:
        raise ValueError(f"Expected one model directory for {config['name']} seed {seed}, found {len(dirs)}")
    steps = sorted((p for p in dirs[0].iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    complete = [p for p in steps if all((p / f).exists() for f in ("agent.th", "critic.th", "maca_state.th"))]
    return config, complete, int(config["t_max"])


def settings_key(settings):
    return sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def analyse_one(env, run, checkpoint, teacher_path, settings, workdir):
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    torch.set_num_threads(1)  # parallel workers must not oversubscribe cores
    from analysis import checkpoint_stack as cs
    from analysis.checkpoint_analysis import analyse_checkpoint, load_reference_teacher
    hashes = cs.checkpoint_hashes(checkpoint)
    teacher_hash = cs.file_sha256(teacher_path)
    identity = (env, run["seed"], int(checkpoint.name))
    key = settings_key({"version": ANALYSIS_VERSION, "identity": identity, "checkpoint": hashes,
                        "teacher": teacher_hash, **settings})
    cached = CACHE / f"{SHORT[env]}_seed{run['seed']}_{checkpoint.name}_{key[:16]}.json"
    if cached.exists():
        print(f"[cache] {cached.name}", flush=True)
        return json.loads(cached.read_text())
    config = cs.load_sacred_config(ROOT / run["sacred"])
    stack = cs.load_checkpoint(config, checkpoint, workdir / f"stack_{SHORT[env]}_{run['seed']}_{checkpoint.name}",
                               env_seed=0)
    try:
        teacher = load_reference_teacher(teacher_path, stack)
        rows, splits, episodes, summary = analyse_checkpoint(
            stack, teacher, reference_episodes=settings["reference_episodes"],
            intrinsic_episodes=settings["intrinsic_episodes"], master_seed=settings["master_seed"],
            identity=identity, n_splits=settings["splits"], norm_guard=settings["norm_guard"],
            time_weight=settings["time_weight"])
    finally:
        stack.runner.close_env()
    common = {"task": env, "task_short": SHORT[env], "actor_seed": run["seed"], "sacred": run["sacred"],
              "checkpoint": str(checkpoint), "training_step": int(checkpoint.name),
              # Seeds save at slightly different steps; pool them on the run's save grid.
              "step_bin": int(round(int(checkpoint.name) / config["save_model_interval"]) * config["save_model_interval"]),
              "budget_steps": int(config["t_max"]), "teacher_seed": teacher.seed}
    result = {"key": key, "common": common, "checkpoint_sha256": hashes, "teacher_sha256": teacher_hash,
              "teacher": {"path": str(teacher_path), "mean": teacher.mean, "std": teacher.std,
                          "standardised": teacher.standardised},
              "legacy_fields": stack.legacy_fields, "summary": summary,
              "rows": [{**common, **r} for r in rows], "splits": [{**common, **r} for r in splits],
              "episodes": [{**common, **r} for r in episodes]}
    if settings["smoke"]:
        return result  # smoke runs are non-scientific; never cache them
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, default=float))
    tmp.replace(cached)
    return result


# ---------------------------------------------------------------- step 3: outputs

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, n_boot=10000, seed=0):
    """Per task/step/definition mean cosine with a whole-seed bootstrap CI."""
    import numpy as np
    rng = np.random.default_rng(seed)
    groups = {}
    for r in rows:
        groups.setdefault((r["task"], r["step_bin"], r["definition"]), []).append(r)
    out = []
    for (task, step, definition), members in sorted(groups.items()):
        values = np.asarray([m["cosine"] for m in members if isinstance(m["cosine"], float) and math.isfinite(m["cosine"])])
        row = {"task": task, "step_bin": step, "definition": definition,
               "actual_steps": ";".join(str(m["training_step"]) for m in members),
               "seeds": len(members), "valid_seeds": len(values),
               "undefined_seeds": len(members) - len(values),
               "mean_cosine": float(values.mean()) if len(values) else float("nan"),
               "ci_low": float("nan"), "ci_high": float("nan"),
               "mean_self_cosine": float(np.nanmean([m["self_cosine"] for m in members])),
               "actor_seeds": ";".join(str(m["actor_seed"]) for m in members)}
        if len(values) > 1:
            boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
            row["ci_low"], row["ci_high"] = map(float, np.percentile(boots, [2.5, 97.5]))
        out.append(row)
    return out


def git(*command):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *command], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--tasks", nargs="*", help="short names or full keys (default: all)")
    parser.add_argument("--seeds", nargs="*", type=int, help="actor seeds (default: all pinned)")
    parser.add_argument("--checkpoints", choices=("all", "final"), default="all")
    parser.add_argument("--reference-episodes", type=int, default=4000)
    parser.add_argument("--intrinsic-episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261103, help="master analysis seed")
    parser.add_argument("--splits", type=int, default=20, help="repeated disjoint reference halves")
    parser.add_argument("--norm-guard", type=float, default=1e-12)
    parser.add_argument("--time-weight", choices=("none", "discounted"), default="none")
    parser.add_argument("--output", type=Path, help="existing analysis directory to (re)write")
    parser.add_argument("--control-campaign", type=Path,
                        help="analyse the cf_control_rerun runs of this ablation campaign instead of the pinned controls")
    parser.add_argument("--prepare-only", action="store_true", help="only prepare missing teachers")
    parser.add_argument("--smoke", action="store_true", help="tiny non-scientific run (40/20 episodes, final checkpoints)")
    parser.add_argument("--workers", type=int, default=8, help="checkpoints analysed in parallel processes")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.reference_episodes, args.intrinsic_episodes, args.splits, args.checkpoints = 40, 20, 3, "final"

    manifest, controls = load_manifest(args.manifest)
    wanted = None if not args.tasks else {t if t in SHORT else next(k for k, v in SHORT.items() if v == t)
                                          for t in args.tasks}
    tasks = {env: spec for env, spec in controls["tasks"].items() if wanted is None or env in wanted}
    source = "pinned-controls"
    if args.control_campaign:
        tasks = rerun_control_runs(args.control_campaign.resolve(), tasks)
        source = "rerun-controls"

    # Step 1: frozen vanilla critics.
    teachers = {env: prepare_teacher(env, manifest["teachers"][env], args.dry_run) for env in tasks}
    if args.prepare_only:
        return

    # Step 2: checkpoint inventory and analysis.
    plan, unavailable = [], []
    for env, spec in tasks.items():
        for run in spec["runs"]:
            if args.seeds and run["seed"] not in args.seeds:
                continue
            config, checkpoints, budget = discover_checkpoints(run["sacred"], run["seed"])
            if args.checkpoints == "final":
                checkpoints = checkpoints[-1:]
            steps = [int(c.name) for c in checkpoints]
            if not steps or steps[0] > 0.1 * budget:
                unavailable.append({"task": env, "actor_seed": run["seed"], "available_steps": steps,
                                    "missing": "initialization/early-training checkpoints were not retained"})
            plan.extend((env, run, c) for c in checkpoints)
    settings = {"reference_episodes": args.reference_episodes, "intrinsic_episodes": args.intrinsic_episodes,
                "master_seed": args.seed, "splits": args.splits, "norm_guard": args.norm_guard,
                "time_weight": args.time_weight, "smoke": args.smoke}
    n_seeds = len({(e, r["seed"]) for e, r, _ in plan})
    task_text = "+".join(SHORT[e] for e in tasks)
    description = (f"{task_text}__maca-cf-{source}__grad-align-{'smoke' if args.smoke else 'full'}__"
                   f"ref{args.reference_episodes}-int{args.intrinsic_episodes}__{n_seeds}seeds")
    output = args.output.resolve() if args.output else create_run_directory(
        ROOT / "results/gradient_alignment", description, args.dry_run)
    print(f"Output: {output}", flush=True)
    for env, run, c in plan:
        print(f"  {SHORT[env]} seed {run['seed']} step {c.name}")
    for item in unavailable:
        print(f"  [coverage] {SHORT[item['task']]} seed {item['actor_seed']}: only {item['available_steps']}")
    if args.dry_run:
        return output
    output.mkdir(parents=True, exist_ok=True)
    workdir = output / "stacks"
    if args.workers <= 1:
        results = [analyse_one(env, run, c, teachers[env], settings, workdir) for env, run, c in plan]
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(analyse_one, env, run, c, teachers[env], settings, workdir) for env, run, c in plan]
            results = []
            for (env, run, c), future in zip(plan, futures):
                results.append(future.result())
                print(f"[done] {SHORT[env]} seed {run['seed']} step {c.name} ({len(results)}/{len(plan)})", flush=True)
    shutil.rmtree(workdir, ignore_errors=True)

    rows = [r for res in results for r in res["rows"]]
    write_csv(output / "alignment.csv", rows)
    write_csv(output / "reference_splits.csv", [r for res in results for r in res["splits"]])
    write_csv(output / "episode_metrics.csv", [r for res in results for r in res["episodes"]])
    write_csv(output / "aggregate.csv", aggregate(rows))
    validation = {
        "model_state_unchanged": True,  # analyse_checkpoint raises otherwise
        "max_linearity_relative_error": max((r["linearity_relative_error"] for r in rows), default=None),
        "undefined_cosines": [{k: r[k] for k in ("task_short", "actor_seed", "training_step", "definition", "status")}
                              for r in rows if r["status"] != "ok"],
    }
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    import torch
    import numpy
    manifest_out = {
        "description": description, "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(), "settings": settings,
        "analysis_version": ANALYSIS_VERSION, "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")), "python": platform.python_version(),
        "torch": torch.__version__, "numpy": numpy.__version__, "device": "cpu",
        "unavailable_stages": unavailable, "control_source": source,
        "control_campaign": str(args.control_campaign.resolve()) if args.control_campaign else None,
        "conventions": {
            "gradient": "ascent; g(A)=N^-1 sum_e sum_{i,t valid} grad log pi * A; unique actor parameters",
            "units": "raw environment rewards (team sum)",
            "baseline": "frozen vanilla critic, raw units sigma*V^z + mu*H_t, H_t from the fixed time limit",
            "intrinsic": "checkpoint-frozen MACA credit (no buffer/mixer/scale/return-window updates), "
                         "uniform spreading, pre policy normalization",
            "ppo": "epoch one, ratio=1 (clipping inactive), shaped critic for shaped, vanilla critic for "
                   "environmental targets, policy reward coordinates; learner batches weighted equally; "
                   "effective direction clips each learner batch's full gradient",
            "time_weight": args.time_weight,
            "episode_minibatch": "one runner batch (batch_size_run episodes), whole recurrent episodes",
        },
        "sources": [{"key": res["key"], **res["common"], "checkpoint_sha256": res["checkpoint_sha256"],
                     "teacher": res["teacher"], "teacher_sha256": res["teacher_sha256"],
                     "legacy_fields": res["legacy_fields"], "fingerprint": res["summary"]["fingerprint"],
                     "seeds": res["summary"]["seeds"], "parameter_count": res["summary"]["parameter_count"],
                     "policy_reward_coordinates": res["summary"]["policy_reward_coordinates"]} for res in results],
    }
    (output / "manifest.json").write_text(json.dumps(manifest_out, indent=2, default=float) + "\n")
    from plot_gradient_alignment import plot_analysis
    plot_analysis(output)
    print(f"Wrote {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
