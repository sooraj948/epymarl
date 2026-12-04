"""Stock MAPPO/COMA/QMIX on SMAC and SMAClite, with resumable artifacts."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

import numpy as np
import yaml
from experiment_paths import create_run_directory, describe_jobs

ROOT = Path(__file__).resolve().parents[1]


def effective_config(command):
    config = {}
    def merge(target, update):
        for key, value in update.items():
            if isinstance(value, dict):
                merge(target.setdefault(key, {}), value)
            else:
                target[key] = value
    files = [ROOT / 'src/config/default.yaml']
    for flag, folder in (('--env-config=', 'envs'), ('--config=', 'algs')):
        name = next(arg.split('=', 1)[1] for arg in command if arg.startswith(flag))
        files.append(ROOT / 'src/config' / folder / (name + '.yaml'))
    for path in files:
        merge(config, yaml.safe_load(path.read_text()))
    for arg in command[command.index('with') + 1:]:
        key, value = arg.split('=', 1)
        target = config
        parts = key.split('.')
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = yaml.safe_load(value)
    return config


def jobs_for(args):
    jobs = []
    for env in args.envs:
        for map_name in args.maps:
            for method in args.algorithms:
                for seed in args.seeds:
                    settings = dict(seed=seed, common_reward=True, use_cuda=False,
                                    t_max=args.steps, test_nepisode=4 if args.smoke else 100,
                                    test_interval=100 if args.smoke else 50000,
                                    log_interval=100 if args.smoke else 10000,
                                    runner_log_interval=100 if args.smoke else 10000,
                                    learner_log_interval=100 if args.smoke else 10000,
                                    save_model=not args.smoke)
                    settings['env_args.map_name'] = map_name
                    if args.smoke:
                        settings.update(batch_size=2, buffer_size=4, batch_size_run=1 if method == 'qmix' else 2)
                    if args.smoke and env == 'smaclite':
                        settings['env_args.time_limit'] = 30
                    command = [sys.executable, '-u', str(ROOT / 'src/main.py'),
                               '--config=' + method, '--env-config=' + env, 'with']
                    command += [f'{k}={v}' for k, v in settings.items()]
                    identity = dict(command=command, sc2path=os.environ.get('SC2PATH', str(ROOT / '3rdparty/StarCraftII')))
                    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
                    jobs.append(dict(method=method, seed=seed, env=env, map=map_name,
                                     budget_steps=args.steps, key=key, command=command,
                                     config=effective_config(command)))
    return jobs


def _config_values_match(actual, expected):
    if actual == expected:
        return True
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _config_values_match(actual[k], expected[k]) for k in expected
        )
    if isinstance(actual, str) and isinstance(expected, bool):
        return actual.lower() == ("true" if expected else "false")
    if isinstance(actual, bool) and isinstance(expected, str):
        return expected.lower() == ("true" if actual else "false")
    return False


def completed(job):
    # Limit discovery to the exact algorithm/map; compare deterministic suite identity.
    methods = [job['method']]
    if job['method'].startswith('maca_mappo_smac') and 'maca_mappo_smac' not in methods:
        methods.append('maca_mappo_smac')
    for method in methods:
        for path in (ROOT / 'results/sacred' / method / job['map']).glob('*/config.json'):
            config = json.loads(path.read_text())
            if config.get('label') == 'smac_baseline_' + job['key']:
                if any(not _config_values_match(config.get(key), value)
                       for key, value in job.get('config', {}).items()
                       if key not in ('label', 'local_results_path', 'checkpoint_path')):
                    continue
                if json.loads(path.with_name('run.json').read_text()).get('status') == 'COMPLETED':
                    return path.parent
    return None


def plot_results(jobs, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = []
    curves = {}
    tasks = sorted({(job['env'], job['map']) for job in jobs})
    fig, axes = plt.subplots(len(tasks), 2, figsize=(12, 4 * len(tasks)), squeeze=False)
    for job in jobs:
        run = completed(job)
        if run is None:
            continue
        metrics = json.loads((run / 'metrics.json').read_text())
        for column, metric in enumerate(('test_return_mean', 'test_battle_won_mean')):
            series = metrics.get(metric)
            if not series or len(series['steps']) < 2:
                continue
            x, y = np.array(series['steps']), np.array(series['values'])
            if not np.isfinite(y).all():
                raise ValueError(f'Non-finite evaluation values: {run}')
            curves.setdefault((job['env'], job['map'], metric), []).append((job, x, y))
            axes[tasks.index((job['env'], job['map']))][column].plot(x, y, label=f"{job['method']} seed {job['seed']}")
            area = float(np.trapezoid(y, x)) if hasattr(np, 'trapezoid') else float(np.trapz(y, x))
            rows.append(dict(env=job['env'], map=job['map'], algorithm=job['method'], seed=job['seed'],
                             metric=metric, first_step=int(x[0]), last_step=int(x[-1]),
                             auc=area, mean_over_observed_steps=area / (x[-1] - x[0]),
                             final=float(y[-1]), sacred_path=str(run)))
    for task, pair in zip(tasks, axes):
        for metric, ax in zip(('return', 'win rate'), pair):
            ax.set(title=f'{task[0]} / {task[1]}: {metric}', xlabel='environment steps')
            if ax.lines:
                ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'learning_curves.png')
    plt.close(fig)
    fields = ['env', 'map', 'algorithm', 'seed', 'metric', 'first_step', 'last_step', 'auc',
              'mean_over_observed_steps', 'final', 'sacred_path']
    with (output / 'auc.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    write_auc_summary(curves, output)


def write_auc_summary(curves, output):
    """Aggregate seed AUCs on shared observed support; never extrapolate."""
    seed_rows, summaries = [], []
    for (env, map_name, metric), series in sorted(curves.items()):
        start = max(x[0] for job, x, y in series)
        stop = min(min(x[-1], job['budget_steps']) for job, x, y in series)
        if stop <= start:
            continue
        for method in sorted({job['method'] for job, x, y in series}):
            group = []
            for job, x, y in series:
                if job['method'] != method:
                    continue
                grid = np.unique(np.r_[start, x[(x > start) & (x < stop)], stop])
                values = np.interp(grid, x, y)
                area = float(np.trapezoid(values, grid)) if hasattr(np, 'trapezoid') else float(np.trapz(values, grid))
                row = dict(env=env, map=map_name, algorithm=method, seed=job['seed'], metric=metric,
                           first_step=int(start), last_step=int(stop), auc=area,
                           normalized_auc=area / (stop - start), final=float(y[-1]))
                seed_rows.append(row)
                group.append(row)
            summary = dict(env=env, map=map_name, algorithm=method, metric=metric,
                           n_seeds=len(group), first_step=int(start), last_step=int(stop))
            for field in ('auc', 'normalized_auc', 'final'):
                values = [row[field] for row in group]
                summary[field + '_mean'] = float(np.mean(values))
                summary[field + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            summaries.append(summary)
    seed_fields = ['env', 'map', 'algorithm', 'seed', 'metric', 'first_step', 'last_step', 'auc', 'normalized_auc', 'final']
    summary_fields = ['env', 'map', 'algorithm', 'metric', 'n_seeds', 'first_step', 'last_step',
                      'auc_mean', 'auc_sd', 'normalized_auc_mean', 'normalized_auc_sd', 'final_mean', 'final_sd']
    for name, fields, data in [('auc_common_support.csv', seed_fields, seed_rows),
                               ('auc_summary.csv', summary_fields, summaries)]:
        with (Path(output) / name).open('w') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(data)
    lines = ['Sample SD across completed seeds; AUC uses shared observed support, clipped to budget.',
             'Final = last recorded evaluation. n=1 has no SD estimate. Tables refresh as seeds complete.']
    for row in summaries:
        def estimate(field):
            sd = row[field + '_sd']
            return f"{row[field + '_mean']:.6g} +/- {sd:.6g}" if sd is not None else f"{row[field + '_mean']:.6g} +/- n/a"
        lines.append(f"{row['env']} {row['map']} {row['algorithm']} {row['metric']} n={row['n_seeds']} "
                     f"steps=[{row['first_step']},{row['last_step']}] AUC={estimate('auc')} "
                     f"normalized_AUC={estimate('normalized_auc')} final={estimate('final')}")
    (Path(output) / 'auc_summary.txt').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--envs', nargs='+', choices=['sc2', 'smaclite'], default=['sc2', 'smaclite'])
    parser.add_argument('--maps', nargs='+', default=['2s3z'])
    parser.add_argument('--algorithms', nargs='+', choices=['mappo', 'coma', 'qmix'], default=['mappo', 'coma', 'qmix'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--steps', type=int)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output', type=Path, help='Existing suite to resume, or new destination')
    args = parser.parse_args()
    args.steps = args.steps if args.steps is not None else (240 if args.smoke else 2050000)
    if args.steps <= 0:
        parser.error('--steps must be positive')
    jobs = jobs_for(args)
    tasks = ['+'.join(f'{env}-{name}' for env in args.envs for name in args.maps)]
    output = args.output or create_run_directory(ROOT / 'results/smac_baselines', describe_jobs(jobs, tasks), args.dry_run)
    output = output.resolve()
    if args.dry_run:
        print(output)
        for job in jobs:
            print(shlex.join(job['command']))
        return
    # Catch invalid maps before parallel runner workers start and wait on pipes.
    if 'smaclite' in args.envs:
        import gymnasium as gym
        import smaclite  # noqa: F401
        for name in args.maps:
            gym.spec(f'smaclite/{name}-v0')
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'commands.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        # Older manifests lack the new effective-config snapshot.
        if [{k: v for k, v in j.items() if k != 'config'} for j in previous] != [
                {k: v for k, v in j.items() if k != 'config'} for j in jobs]:
            raise ValueError('Resume settings differ from recorded commands; choose a new output directory')
        if any(old.get('config', new['config']) != new['config'] for old, new in zip(previous, jobs)):
            raise ValueError('Algorithm/environment defaults changed since this suite was recorded')
    manifest.write_text(json.dumps(jobs, indent=2) + '\n')
    status = []
    try:
        for job in jobs:
            existing = completed(job)
            record = dict(key=job['key'], env=job['env'], map=job['map'], method=job['method'], seed=job['seed'])
            if existing:
                record.update(status='reused', sacred_path=str(existing))
            else:
                log = output / (job['env'] + '_' + job['method'] + '_' + job['key'] + '.log')
                print(f"Running {job['env']} {job['map']} {job['method']} seed={job['seed']}: {log}", flush=True)
                command = job['command'] + ['label=smac_baseline_' + job['key'], f'local_results_path={output}']
                with log.open('w') as stream:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                               start_new_session=True,
                                               env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg'))
                    try:
                        returncode = process.wait(timeout=300 if args.smoke else None)
                        record.update(status='completed' if returncode == 0 and completed(job) else 'failed',
                                      returncode=returncode, log=str(log))
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        record.update(status='timed_out', log=str(log))
                    except BaseException:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        raise
            status.append(record)
            (output / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
            plot_results(jobs, output)
    finally:
        plot_results(jobs, output)
    print(output, flush=True)
    if any(row['status'] not in ('completed', 'reused') for row in status):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
