"""Publish complete checkpoints before pruning older snapshots of the same run."""

import os
from pathlib import Path
import shutil
import tempfile


def save_latest_checkpoint(save_models, directory, timestep, keep_previous=False):
    """Keep one numeric checkpoint, preserving the old one if saving fails.

    ``keep_previous=True`` (``checkpoint_retention=all``) publishes the same way
    but never prunes, so a run keeps its full checkpoint history.

    Staging and publication share a filesystem, so readers never discover a
    partially written numeric checkpoint. Only older numeric directories inside
    this run are pruned; logs, metrics, other runs and symlink targets are spared.
    """
    directory = Path(directory)
    step = int(timestep)
    if step < 0 or step != timestep:
        raise ValueError("Checkpoint timestep must be a nonnegative integer")
    directory.mkdir(parents=True, exist_ok=True)
    numeric = [p for p in directory.iterdir() if p.name.isdigit() and p.is_dir() and not p.is_symlink()]
    target = directory / str(step)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Checkpoint already exists: {target}")
    if any(int(p.name) > step for p in numeric):
        raise ValueError("Refusing to replace a newer checkpoint with an older timestep")
    staging = Path(tempfile.mkdtemp(prefix=f".checkpoint-{step}-", dir=directory))
    try:
        save_models(str(staging))
        if not any(staging.iterdir()):
            raise RuntimeError("Checkpoint saver produced no files")
        os.replace(staging, target)
    except BaseException:
        # Cleanup must not mask the original save failure or remove the old model.
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if not keep_previous:
        for previous in numeric:
            shutil.rmtree(previous)
    return target
