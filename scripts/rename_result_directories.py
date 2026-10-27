"""Rename timestamp-only experiment directories; preserve recorded artifacts and active paths."""

import argparse
import ctypes
import errno
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

from experiment_paths import ROOT, INDEX, describe_jobs, settings_for


PARENTS = ("shared_suite", "qmix_suite", "comparisons", "reproducibility", "level_suite")


def manifest_jobs(path):
    data = json.loads((path / "commands.json").read_text())
    if data and "jobs" in data[0]:
        return [job for stage in data for job in stage["jobs"]], [stage["task"] for stage in data]
    return data, None


def active_labels():
    labels = set()
    for path in (ROOT / "results/sacred").glob("*/*/*/run.json"):
        data = json.loads(path.read_text())
        if data.get("status") == "RUNNING":
            config = json.loads(path.with_name("config.json").read_text())
            labels.add(config.get("label"))
    return labels


def rename_active_directory(original, destination):
    """Atomically exchange a live directory with its backward-compatible symlink.

    After exchange the data lives at destination and original points to it.
    Writers opening the original path see a directory throughout the operation.
    """
    destination.symlink_to(destination.name, target_is_directory=True)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        exchange = libc.renameat2
        exchange.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        exchange.restype = ctypes.c_int
        if exchange(-100, os.fsencode(original), -100, os.fsencode(destination), 2) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), str(original))
    except BaseException as error:
        # Only remove the newly created, self-referential symlink on failure.
        if destination.is_symlink() and os.readlink(destination) == destination.name:
            destination.unlink()
        if isinstance(error, OSError) and error.errno in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
            # Some shared filesystems cannot exchange a directory and symlink.
            # Expose the descriptive name now; promote it after training ends.
            destination.symlink_to(original.name, target_is_directory=True)
            return False
        raise
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Perform the printed renames; default only prints a plan")
    args = parser.parse_args()
    prior = json.loads(INDEX.read_text()) if INDEX.exists() else {}
    renames = dict(prior.get("renames", {}))
    compatibility = list(prior.get("active_compatibility_links", []))
    active = active_labels()
    plans = []
    # Finish prior live aliases once their writers have completed.
    for old, new in renames.items():
        original, destination = ROOT / old, ROOT / new
        if original.is_dir() and not original.is_symlink() and destination.is_symlink():
            jobs, _ = manifest_jobs(original)
            labels = {settings_for(job).get("label") for job in jobs}
            if not labels & active:
                print(f"Finalize completed live alias: {old} -> {new}")
                if args.apply:
                    destination.unlink()
                    original.rename(destination)
                    compatibility = [path for path in compatibility if path != old]
    for parent in PARENTS:
        for path in sorted((ROOT / "results" / parent).glob("*")):
            if path.is_symlink() or not path.is_dir() or not re.match(r"^\d{8}T\d{6}Z_", path.name):
                continue
            if not (path / "commands.json").exists():
                continue
            jobs, tasks = manifest_jobs(path)
            if parent == "reproducibility":
                report = json.loads((path / "report.json").read_text())
                description = f"lbf3tasks__exact-reproducibility__{report['steps_per_run']}steps__seed{report['seed']}"
            else:
                description = describe_jobs(jobs, tasks)
                if parent == "level_suite":
                    description = "levels__" + description
            target = path.with_name(description[:95].rstrip("_+-") + "__" + path.name)
            if target.exists() or target.is_symlink():
                if str(path.relative_to(ROOT)) in renames:
                    continue
                raise FileExistsError(target)
            labels = {settings_for(job).get("label") for job in jobs}
            live = bool(labels & active)
            state_path = path / "suite_status.json"
            if state_path.exists():
                live = json.loads(state_path.read_text()).get("status") == "running"
            summary_path = path / "summary.json"
            if summary_path.exists() and json.loads(summary_path.read_text()).get("status") in {"completed", "cancelled", "failed"}:
                live = False
            plans.append((path, target, live))
    for path, target, live in plans:
        print(f"{path.relative_to(ROOT)} -> {target.name}" + (" [active path retained]" if live else ""))
    if not args.apply:
        print(f"{len(plans)} planned renames. Use --apply to perform them.")
        return
    for path, target, live in plans:
        old, new = str(path.relative_to(ROOT)), str(target.relative_to(ROOT))
        renames[old] = new
        # Save the map before each rename so an interrupted migration can be resolved.
        data = {"version": 1, "updated_utc": datetime.now(timezone.utc).isoformat(),
                "renames": renames, "active_compatibility_links": compatibility}
        INDEX.write_text(json.dumps(data, indent=2) + "\n")
        if live:
            rename_active_directory(path, target)
            compatibility.append(old)
        else:
            path.rename(target)
    data = {"version": 1, "updated_utc": datetime.now(timezone.utc).isoformat(),
            "renames": renames, "active_compatibility_links": compatibility,
            "preserved": "Sacred run IDs, labels, configs, command manifests, metrics and model contents"}
    INDEX.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Renamed {len(plans)} directories. Mapping: {INDEX}")


if __name__ == "__main__":
    main()
