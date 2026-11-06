"""Prescribed EPyMARL baselines on native SMAC 3m and 2s3z."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import sys
from types import SimpleNamespace

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path
from run_comparison import Job, resources, run_pool
from run_smac_baselines import ROOT, completed, effective_config, jobs_for, plot_results

DEFAULT_SEEDS = (1587, 2398, 2875, 3370)


def benchmark_jobs(args):
    jobs = jobs_for(SimpleNamespace(envs=['sc2'], maps=args.maps,
                                    algorithms=getattr(args, 'algorithms', ['mappo', 'coma', 'qmix']),
                                    seeds=args.seeds, steps=args.steps, smoke=False))
    for job in jobs:
        command = [arg.replace('use_cuda=False', 'use_cuda=True') if args.device == 'cuda' else arg
                   for arg in job['command']]
        # Keep sc2.yaml's prescribed logging interval; other settings match stocks.
        command = ['log_interval=50000' if arg.startswith('log_interval=') else arg for arg in command]
        command.append("env_args.game_version='4.10'")
        if getattr(args, 'reward_mode', 'dense') == 'sparse':
            command.extend(['env_args.reward_sparse=True', 'env_args.reward_scale=False'])
        job['command'] = command
        job['config'] = effective_config(command)
        identity = dict(config=job['config'], sc2path=os.environ.get('SC2PATH', str(ROOT / '3rdparty/StarCraftII')))
        job['key'] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    return jobs


def pool_limit(snapshot, requested):
    # Stock MAPPO/COMA each spawn 10 SC2 instances plus a trainer. Reserve
    # another CPU and 16 GiB per slot; this is a capacity estimate, not reservation.
    cpu = max(1, int(snapshot['effective_cpu_cores']) // 12)
    memory = max(1, int(snapshot['memory_headroom_bytes']) // (16 * 1024**3))
    return min(requested, cpu, memory)


def preflight(args):
    runtime = Path(os.environ.get('SC2PATH', ROOT / '3rdparty/StarCraftII'))
    if not (runtime / 'Versions/Base75689/SC2_x64').is_file():
        raise RuntimeError(f'StarCraft II 4.10 binary missing under {runtime}')
    for name in args.maps:
        if not (runtime / 'Maps/SMAC_Maps' / (name + '.SC2Map')).is_file():
            raise RuntimeError(f'SMAC map missing: {name}')
    # Fail early instead of leaving parallel runner workers waiting on dead pipes.
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
    from smac.env import StarCraft2Env  # noqa: F401
    if args.device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable; use --device cpu or select a GPU host')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps', nargs='+', choices=['3m', '2s3z'], default=['3m', '2s3z'])
    parser.add_argument('--algorithms', nargs='+', choices=['mappo', 'coma', 'qmix'], default=['mappo', 'coma', 'qmix'])
    parser.add_argument('--reward-mode', choices=['dense', 'sparse'], default='dense',
                        help='Sparse gives +1 win, -1 defeat, 0 otherwise; disables environment reward scaling')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument('--steps', type=int, default=2050000)
    parser.add_argument('--max-parallel', type=int, default=3)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                        help='CUDA is opt-in: SC2 simulation remains on CPU; respect CUDA_VISIBLE_DEVICES')
    parser.add_argument('--output', type=Path, help='Existing suite to resume with the same options')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.max_parallel <= 0:
        parser.error('--steps and --max-parallel must be positive')
    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.maps)) != len(args.maps)
            or len(set(args.algorithms)) != len(args.algorithms)):
        parser.error('Maps, algorithms and seeds must be unique')
    jobs = benchmark_jobs(args)
    snapshot = resources()
    parallel = min(len(jobs), pool_limit(snapshot, args.max_parallel))
    task_name = 'smac-' + ('sparse-' if args.reward_mode == 'sparse' else '') + '+'.join(args.maps)
    description = describe_jobs(jobs, [task_name])
    output = resolve_result_path(args.output) if args.output else create_run_directory(
        ROOT / 'results/smac_baselines', description, dry_run=True)
    print(f'{len(jobs)} runs; {args.steps:,} steps/run; {parallel} concurrent trainers; device={args.device}')
    print(f'At most {parallel * 10} SC2 workers; stock MAPPO/COMA use 10 per trainer, QMIX uses 1.')
    print(f'Output: {output}', flush=True)
    if args.dry_run:
        for job in jobs:
            print(shlex.join(job['command']))
        return 0
    preflight(args)
    if args.output is None:
        output = create_run_directory(ROOT / 'results/smac_baselines', description)
        print(f'Created: {output}', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.launcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / 'commands.json'
        if manifest.exists() and json.loads(manifest.read_text()) != jobs:
            raise ValueError('Resume options/configs differ from commands.json; supply the original settings')
        manifest.write_text(json.dumps(jobs, indent=2) + '\n')
        (output / 'resources.json').write_text(json.dumps(dict(resources=snapshot, parallel=parallel,
                                                             device=args.device), indent=2) + '\n')
        statuses = {}
        pending, lookup = [], {}
        for job in jobs:
            key = job['key']
            existing = completed(job)
            statuses[key] = dict(env='sc2', map=job['map'], method=job['method'], seed=job['seed'],
                                 status='reused' if existing else 'pending',
                                 sacred_path=str(existing) if existing else None)
            if existing:
                continue
            method_id = f"{job['map']}_{job['method']}_{key}"
            command = job['command'] + ['label=smac_baseline_' + key, f'local_results_path={output}']
            pending.append(Job(method_id, job['seed'], command, job['budget_steps']))
            lookup[method_id] = job
        def save_status():
            (output / 'status.json').write_text(json.dumps(list(statuses.values()), indent=2) + '\n')
        def on_complete(pool_job):
            job = lookup[pool_job.method]
            run = completed(job)
            if run is None:
                raise RuntimeError(f'Trainer exited without completed Sacred record: {pool_job.method}')
            statuses[job['key']].update(status='completed', sacred_path=str(run))
            save_status()
            plot_results(jobs, output)
        def cancel(signum, frame):
            raise KeyboardInterrupt
        previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
        save_status()
        try:
            if pending:
                run_pool(pending, output, parallel, on_complete=on_complete)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            for row in statuses.values():
                if row['status'] == 'pending':
                    row['status'] = 'incomplete'
            save_status()
            plot_results(jobs, output)
    print(f'Results: {output}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
