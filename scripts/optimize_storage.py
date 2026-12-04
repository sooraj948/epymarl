#!/usr/bin/env python3
"""
Storage optimization utility for epymarl-maca results.

Safety features:
1. Skips any run/directory modified within `--min-age-hours` (default 24h) to never interfere with active jobs.
2. Verifies final checkpoint integrity (non-empty .th files) before pruning any intermediate step directory.
3. Compresses credit_episodes.jsonl to a .gz.tmp file, verifies decompressed byte size matches original 100%,
   atomically renames to .jsonl.gz, and only then removes the original file.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import os
import shutil
import sys
import time
from pathlib import Path


def is_recently_modified(path: Path, cutoff_time: float) -> bool:
    """Return True if path or any file inside it was modified after cutoff_time."""
    try:
        if path.is_file():
            return path.stat().st_mtime > cutoff_time
        for root, dirs, files in os.walk(path):
            for f in files:
                fp = Path(root) / f
                if fp.stat().st_mtime > cutoff_time:
                    return True
    except OSError:
        return True
    return False


def verify_checkpoint_dir(step_dir: Path) -> bool:
    """Verify that a checkpoint step directory contains valid, non-empty model files."""
    if not step_dir.is_dir():
        return False
    th_files = list(step_dir.glob("*.th")) + list(step_dir.glob("*.th.gz"))
    if not th_files:
        return False
    has_agent = (step_dir / "agent.th").is_file() and (step_dir / "agent.th").stat().st_size > 0
    all_non_empty = all(f.stat().st_size > 0 for f in th_files if f.is_file())
    return has_agent and all_non_empty


def get_checkpoint_runs(results_dir: Path, cutoff_time: float):
    """Find all run model directories and categorize checkpoints into final vs intermediate."""
    runs = []
    skipped_recent = 0
    skipped_invalid_final = 0

    for model_dir in sorted(results_dir.glob("**/models/*")):
        if not model_dir.is_dir():
            continue
        step_dirs = [d for d in model_dir.iterdir() if d.is_dir() and d.name.isdigit()]
        if not step_dirs:
            continue

        if is_recently_modified(model_dir, cutoff_time):
            skipped_recent += 1
            continue

        sorted_steps = sorted(step_dirs, key=lambda d: int(d.name))
        final_step = sorted_steps[-1]

        if not verify_checkpoint_dir(final_step):
            skipped_invalid_final += 1
            continue

        runs.append({
            "run_dir": model_dir,
            "final": final_step,
            "intermediates": sorted_steps[:-1],
        })
    return runs, skipped_recent, skipped_invalid_final


def report_checkpoints(results_dir: Path, cutoff_time: float, apply: bool = False):
    print(f"\n{'='*70}\nCHECKPOINT INSPECTION & PRUNING\n{'='*70}")
    runs, skipped_recent, skipped_invalid = get_checkpoint_runs(results_dir, cutoff_time)
    total_runs = len(runs)
    runs_with_intermediates = [r for r in runs if r["intermediates"]]

    total_inter_bytes = 0
    total_inter_files = 0
    total_final_bytes = 0

    for r in runs:
        for f in r["final"].glob("*"):
            if f.is_file():
                total_final_bytes += f.stat().st_size
        for inter in r["intermediates"]:
            for f in inter.glob("*"):
                if f.is_file():
                    total_inter_bytes += f.stat().st_size
                    total_inter_files += 1

    print(f"Eligible completed runs inspected : {total_runs}")
    print(f"Skipped active/recent runs (<24h) : {skipped_recent}")
    print(f"Skipped runs with incomplete final: {skipped_invalid}")
    print(f"Runs with intermediate checkpoints: {len(runs_with_intermediates)}")
    print(f"Size of final checkpoints (kept)  : {total_final_bytes / 1024**3:.2f} GB")
    print(f"Size of intermediate (prunable)   : {total_inter_bytes / 1024**3:.2f} GB ({total_inter_files} files)")

    if apply and runs_with_intermediates:
        print("\nPruning verified intermediate checkpoint directories...", flush=True)
        deleted_bytes = 0
        deleted_dirs = 0
        for r in runs_with_intermediates:
            if not verify_checkpoint_dir(r["final"]):
                print(f"  [SKIP] Final checkpoint verification failed for {r['run_dir']}")
                continue
            final_step_num = int(r["final"].name)
            for inter in r["intermediates"]:
                inter_step_num = int(inter.name)
                assert inter_step_num < final_step_num, f"Safety assertion failed: {inter_step_num} >= {final_step_num}"
                sz = sum(f.stat().st_size for f in inter.glob("*") if f.is_file())
                shutil.rmtree(inter)
                deleted_bytes += sz
                deleted_dirs += 1
        print(f"Successfully pruned {deleted_dirs} intermediate step folders ({deleted_bytes / 1024**3:.2f} GB freed)!", flush=True)
    elif not apply:
        print("\n[Dry Run] No checkpoints were modified or deleted.")


def verify_gzip_file(gz_path: Path, expected_uncompressed_size: int) -> bool:
    """Read back the gzip file to verify integrity and exact uncompressed byte length."""
    try:
        if not gz_path.is_file() or gz_path.stat().st_size == 0:
            return False
        total_read = 0
        chunk_size = 4 * 1024 * 1024
        with gzip.open(gz_path, "rb") as f_in:
            while True:
                chunk = f_in.read(chunk_size)
                if not chunk:
                    break
                total_read += len(chunk)
        return total_read == expected_uncompressed_size
    except Exception:
        return False


def compress_single_file(f: Path):
    """Compress a single credit_episodes.jsonl file safely and return (success, orig_bytes, comp_bytes, msg)."""
    target = f.with_name(f.name + ".gz")
    tmp_target = f.with_name(f.name + ".gz.tmp")
    try:
        f_sz = f.stat().st_size
        with open(f, "rb") as f_in, gzip.open(tmp_target, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out, length=4 * 1024 * 1024)

        if not verify_gzip_file(tmp_target, f_sz):
            if tmp_target.exists():
                tmp_target.unlink()
            return False, 0, 0, f"Verification mismatch on {f}"

        tmp_target.rename(target)
        f.unlink()
        comp_sz = target.stat().st_size
        return True, f_sz, comp_sz, ""
    except Exception as e:
        if tmp_target.exists():
            try:
                tmp_target.unlink()
            except OSError:
                pass
        return False, 0, 0, f"Error on {f}: {e}"


def report_and_compress_ledgers(results_dir: Path, cutoff_time: float, apply: bool = False, workers: int = 16):
    print(f"\n{'='*70}\nCREDIT EPISODES COMPRESSION (.jsonl -> .jsonl.gz)\n{'='*70}")
    all_files = sorted(results_dir.glob("**/credit_episodes.jsonl"))
    eligible_files = []
    skipped_recent = 0

    for f in all_files:
        if is_recently_modified(f.parent, cutoff_time):
            skipped_recent += 1
        else:
            eligible_files.append(f)

    total_bytes = sum(f.stat().st_size for f in eligible_files)
    print(f"Total credit_episodes.jsonl found : {len(all_files)}")
    print(f"Skipped active/recent files (<24h): {skipped_recent}")
    print(f"Eligible files for compression    : {len(eligible_files)} ({total_bytes / 1024**3:.2f} GB)")

    if not eligible_files:
        print("No eligible uncompressed credit_episodes.jsonl files found.")
        return

    est_saved_gb = (total_bytes * 0.69) / 1024**3
    print(f"Estimated savings from gzip       : ~{est_saved_gb:.2f} GB", flush=True)

    if apply:
        print(f"\nCompressing and verifying {len(eligible_files)} files using {workers} parallel workers...", flush=True)
        orig_bytes = 0
        comp_bytes = 0
        compressed_count = 0
        failed_count = 0

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(compress_single_file, f): f for f in eligible_files}
            for idx, fut in enumerate(as_completed(futures), 1):
                ok, o_sz, c_sz, err = fut.result()
                if ok:
                    orig_bytes += o_sz
                    comp_bytes += c_sz
                    compressed_count += 1
                else:
                    failed_count += 1
                    print(f"  [ABORT FILE] {err}", flush=True)

                if idx % 50 == 0 or idx == len(eligible_files):
                    saved_gb = (orig_bytes - comp_bytes) / 1024**3
                    print(
                        f"  [{idx}/{len(eligible_files)}] Verified & compressed: "
                        f"{orig_bytes / 1024**3:.2f} GB -> {comp_bytes / 1024**3:.2f} GB "
                        f"(Saved {saved_gb:.2f} GB)",
                        flush=True,
                    )

        print(
            f"\nCompression complete! {compressed_count}/{len(eligible_files)} files compressed "
            f"({failed_count} skipped/failed). "
            f"Total space saved: {(orig_bytes - comp_bytes) / 1024**3:.2f} GB.",
            flush=True,
        )
    else:
        print("\n[Dry Run] No files were compressed.")


def main():
    parser = argparse.ArgumentParser(description="Optimize storage in epymarl-maca/results")
    parser.add_argument("--results-dir", type=Path, default=Path("/scratch/cluster/sooraj/epymarl-maca/results"),
                        help="Path to results directory")
    parser.add_argument("--min-age-hours", type=float, default=24.0,
                        help="Skip any run/file modified within this many hours (default: 24.0)")
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel compression workers")
    parser.add_argument("--compress-ledgers", action="store_true", help="Gzip credit_episodes.jsonl files")
    parser.add_argument("--prune-checkpoints", action="store_true", help="Delete intermediate step checkpoints")
    parser.add_argument("--all", action="store_true", help="Run both checkpoint pruning and ledger compression")
    parser.add_argument("--apply", action="store_true", help="Actually perform modifications (default is dry-run)")
    args = parser.parse_args()

    if not (args.compress_ledgers or args.prune_checkpoints or args.all):
        args.all = True

    cutoff_time = time.time() - (args.min_age_hours * 3600.0)

    if args.prune_checkpoints or args.all:
        report_checkpoints(args.results_dir, cutoff_time, apply=args.apply)

    if args.compress_ledgers or args.all:
        report_and_compress_ledgers(args.results_dir, cutoff_time, apply=args.apply, workers=args.workers)


if __name__ == "__main__":
    main()
