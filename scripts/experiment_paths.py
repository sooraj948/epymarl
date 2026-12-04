"""Descriptive experiment directories and resolution of archived result paths."""

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import re
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "results/directory_index.json"


def settings_for(job):
    return dict(arg.split("=", 1) for arg in job["command"]
                if "=" in arg and not arg.startswith("--"))


def budget_name(steps):
    for scale, suffix in ((1_000_000, "m"), (1_000, "k")):
        if steps >= scale and steps % scale == 0:
            return f"{steps // scale}{suffix}"
    return str(steps)


def describe_jobs(jobs, tasks=None):
    """Include task, method/beta, reward mode, budget and number of seeds."""
    jobs = [vars(job) if not isinstance(job, dict) else job for job in jobs]
    settings = [settings_for(job) for job in jobs]
    if tasks is None:
        tasks = list(dict.fromkeys(re.sub(r"^.*Foraging-|(?:-v3)$", "", row.get("env_args.key", "unknown"))
                                   for row in settings))
    methods = list(dict.fromkeys(job["method"] for job in jobs))
    # Repeated task suffixes and audit repetition numbers add no information.
    methods = list(dict.fromkeys(re.sub(r"_repeat_[01]$", "", method) for method in methods))
    methods = [method.replace("_no_reward_norm", "").replace("_shaped_norm", "") for method in methods]
    maca_betas = [method.removeprefix("maca_beta_") for method in methods if method.startswith("maca_beta_")]
    other_methods = [method for method in methods if not method.startswith("maca_beta_")]
    if other_methods and all(method.startswith("maca_levels_beta_") for method in other_methods):
        other_methods = ["maca-levels-b0p1"]
    methods_text = "+".join(other_methods + (["maca-b" + "-".join(maca_betas)] if maca_betas else []))
    if len(methods_text) > 65:
        methods_text = "multi-method-comparison"
    standardized = []
    for row, job in zip(settings, jobs):
        config_name = next((arg.split("=", 1)[1] for arg in job["command"] if arg.startswith("--config=")), None)
        config = yaml.safe_load((ROOT / "src/config/algs" / f"{config_name}.yaml").read_text()) if config_name else {}
        standardized.append(bool(yaml.safe_load(row["standardise_rewards"]))
                            if "standardise_rewards" in row else bool(config.get("standardise_rewards", False)))
    if not any(standardized):
        normalization = "no-reward-norm"
    elif any(row.get("maca.reward_standardization") == "shaped" or "shaped_norm" in job["method"]
             for row, job in zip(settings, jobs)):
        normalization = "shaped-reward-norm"
    elif not all(standardized):
        normalization = "mixed-reward-norm"
    else:
        normalization = "reward-norm"
    budgets = "-".join(budget_name(step) for step in sorted({job["budget_steps"] for job in jobs}))
    seed_count = len({job["seed"] for job in jobs})
    tasks_text = "+".join(tasks) if len(tasks) == 1 else f"lbf{len(tasks)}tasks"
    text = "__".join((tasks_text, methods_text, normalization, budgets, f"{seed_count}seeds"))
    return re.sub(r"[^A-Za-z0-9_.+_-]", "-", text)


def create_run_directory(parent, description, dry_run=False):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # Preserve full descriptors in metadata; keep individual filenames portable.
    description = description[:95].rstrip("_+-")
    if dry_run:
        return Path(parent) / f"{description}__{stamp}_dry_run"
    Path(parent).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{description}__{stamp}_", dir=parent))


def resolve_result_path(path):
    """Resolve old cohort paths, including descendants, without changing run labels."""
    path = Path(path).absolute()
    if INDEX.exists():
        aliases = json.loads(INDEX.read_text()).get("renames", {})
        for old, new in sorted(aliases.items(), key=lambda pair: -len(pair[0])):
            original = ROOT / old
            if path == original or original in path.parents:
                return (ROOT / new / path.relative_to(original)).resolve()
    return path.resolve()


def suite_labels(suite):
    manifest = json.loads((Path(suite) / "commands.json").read_text())
    jobs = [job for stage in manifest for job in stage["jobs"]] if manifest and "jobs" in manifest[0] else manifest
    return {settings_for(job)["label"] for job in jobs if "label" in settings_for(job)}


def resolve_ledger_path(path):
    """Return path if it exists, or its .gz counterpart if compressed."""
    p = Path(path)
    if p.exists():
        return p
    gz = p.with_name(p.name + ".gz") if not p.name.endswith(".gz") else p
    if gz.exists():
        return gz
    return p


def open_ledger(path, mode="rt"):
    """Transparently open credit_episodes.jsonl or credit_episodes.jsonl.gz."""
    p = resolve_ledger_path(path)
    if p.name.endswith(".gz"):
        return gzip.open(p, mode)
    return p.open(mode.replace("t", ""))

