"""Compare completed SMAC methods with mean and sample-SD bands across seeds."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITES = [
    ROOT / 'results/smac_baselines/smac-3m+2s3z__mappo+coma+qmix__reward-norm__2050k__4seeds__20261105T222314Z_dtud8zk5',
    ROOT / 'results/smac_baselines/smac-sparse-3m+2s3z__mappo__reward-norm__4m__4seeds__20261106T001320Z_sv18_6im',
    ROOT / 'results/smac_maca/smac-dense+sparse-3m+2s3z__maca-splice-cumv-b0p1__reward-norm__2050k-4m__4seeds__20261106T003610Z_ji71g1il',
]
METRICS = [('test_return_mean', 'Evaluation return'), ('test_battle_won_mean', 'Evaluation win rate')]
COLORS = {'mappo': '#2563eb', 'coma': '#dc2626', 'qmix': '#16a34a', 'maca_mappo_smac': '#9333ea'}
LABELS = {'mappo': 'MAPPO', 'coma': 'COMA', 'qmix': 'QMIX', 'maca_mappo_smac': 'MACA MAPPO'}


def collect(suites):
    groups = defaultdict(list)
    seen = set()
    jobs = []
    sources = []
    for suite in suites:
        suite = resolve_result_path(suite)
        manifest = json.loads((suite / 'commands.json').read_text())
        rows = json.loads((suite / 'status.json').read_text())
        for row in rows:
            if row['status'] not in ('completed', 'reused') or not row.get('sacred_path'):
                continue
            run = resolve_result_path(row['sacred_path'])
            if json.loads((run / 'run.json').read_text())['status'] != 'COMPLETED':
                raise ValueError(f'Not a completed Sacred run: {run}')
            config = json.loads((run / 'config.json').read_text())
            if config['seed'] != row['seed'] or config['env_args']['map_name'] != row['map']:
                raise ValueError(f'Run identity mismatch: {run}')
            mode = 'sparse' if config['env_args'].get('reward_sparse') else 'dense'
            if row.get('reward_mode', mode) != mode:
                raise ValueError(f'Reward mode mismatch: {run}')
            key = (mode, row['map'], row['method'], row['seed'])
            if key in seen:
                raise ValueError(f'Duplicate completed run for {key}; select one source')
            seen.add(key)
            matched = [j for j in manifest if j['map'] == row['map'] and j['method'] == row['method']
                       and j['seed'] == row['seed'] and j.get('reward_mode', mode) == mode]
            if len(matched) != 1:
                raise ValueError(f'Cannot uniquely match manifest for {key}')
            job = matched[0]
            jobs.append(job)
            metrics = json.loads((run / 'metrics.json').read_text())
            for metric, _ in METRICS:
                series = metrics.get(metric)
                if not series or len(series['steps']) < 2:
                    raise ValueError(f'Missing evaluation metric {metric}: {run}')
                x = np.asarray(series['steps'], dtype=float)
                y = np.asarray(series['values'], dtype=float)
                if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) <= 0):
                    raise ValueError(f'Invalid evaluation series {metric}: {run}')
                groups[(mode, row['map'], metric)].append((job, x, y))
            sources.append(dict(reward_mode=mode, map=row['map'], method=row['method'], seed=row['seed'],
                                suite=str(suite), sacred_path=str(run), label=config['label']))
    if not jobs:
        raise ValueError('No completed runs found')
    return groups, jobs, sources


def aggregate(series):
    """Use the same observed interval for all methods and seeds in one panel."""
    start = max(x[0] for _, x, _ in series)
    stop = min(min(x[-1], job['budget_steps']) for job, x, _ in series)
    if stop <= start:
        raise ValueError('No common observed evaluation interval')
    grid = np.unique(np.concatenate([np.array([start, stop])] + [x[(x > start) & (x < stop)] for _, x, _ in series]))
    result = {}
    for method in sorted({job['method'] for job, _, _ in series}):
        rows = [(job, x, y) for job, x, y in series if job['method'] == method]
        values = np.stack([np.interp(grid, x, y) for _, x, y in rows])
        areas = np.array([np.trapezoid(y, grid) if hasattr(np, 'trapezoid') else np.trapz(y, grid) for y in values])
        finals = np.array([y[-1] for _, _, y in rows])
        n = len(rows)
        result[method] = dict(n=n, mean=values.mean(axis=0), sd=values.std(axis=0, ddof=1) if n > 1 else None,
                              auc_mean=float(areas.mean()), auc_sd=float(areas.std(ddof=1)) if n > 1 else None,
                              final_mean=float(finals.mean()), final_sd=float(finals.std(ddof=1)) if n > 1 else None)
    return grid, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suites', type=Path, nargs='+', default=DEFAULT_SUITES)
    args = parser.parse_args()
    groups, jobs, sources = collect(args.suites)
    description = describe_jobs(jobs, ['smac-dense+sparse-3m+2s3z'])
    output = create_run_directory(ROOT / 'results/smac_comparisons', description)
    (output / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
    summary = []
    for mode, map_name in sorted({(k[0], k[1]) for k in groups}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, (metric, title) in zip(axes, METRICS):
            grid, methods = aggregate(groups[(mode, map_name, metric)])
            for method, values in methods.items():
                mean, sd = values['mean'], values['sd']
                color = COLORS.get(method)
                ax.plot(grid / 1e6, mean, color=color, label=f"{LABELS.get(method, method)} (n={values['n']})")
                if sd is not None:
                    ax.fill_between(grid / 1e6, mean - sd, mean + sd, color=color, alpha=.18)
                span = grid[-1] - grid[0]
                summary.append(dict(reward_mode=mode, map=map_name, method=method, metric=metric,
                                    n_seeds=values['n'], first_step=int(grid[0]), last_step=int(grid[-1]),
                                    auc_mean=values['auc_mean'], auc_sd=values['auc_sd'],
                                    normalized_auc_mean=values['auc_mean']/span,
                                    normalized_auc_sd=values['auc_sd']/span if values['auc_sd'] is not None else None,
                                    final_mean=values['final_mean'], final_sd=values['final_sd']))
            ax.set(title=title, xlabel='Environment steps (millions)', ylabel='Return' if metric == METRICS[0][0] else 'Win rate')
            ax.grid(alpha=.2)
            ax.legend()
        fig.suptitle(f'SMAC {map_name} · {mode} rewards · mean ± sample SD')
        fig.tight_layout()
        for extension in ('png', 'pdf'):
            fig.savefig(output / f'{mode}_{map_name}.{extension}', dpi=180, bbox_inches='tight')
        plt.close(fig)
    with (output / 'auc_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(output)


if __name__ == '__main__':
    main()
