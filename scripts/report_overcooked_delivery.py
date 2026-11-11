"""Add separate delivery-aware evaluation reports without modifying source experiments."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_paths import create_run_directory, resolve_result_path
from run_comparison import ROOT
from run_overcooked_comparison import sacred_run, SEEDS, METHODS

DEFAULT = ROOT / 'results/overcooked_episodic/cramped_room-K2__maca-b0p1+mappo+qmix__reward-norm__5msteps__4seeds__20261110T195110Z_8fopyv95'


def read_series(path, key):
    data = json.loads(path.read_text())[key]
    points = dict(zip(data['steps'], data['values']))
    if not points or not np.isfinite(list(points.values())).all():
        raise ValueError(f'Missing or invalid metric {key} in {path}')
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=DEFAULT)
    args = parser.parse_args()
    suite = resolve_result_path(args.suite)
    jobs = [j for j in json.loads((suite / 'commands.json').read_text()) if j['task'] == 'standard']
    series = {}; rows = []; provenance = []
    for job in jobs:
        run = sacred_run(job['method'], job['label'])
        if run is None:
            raise ValueError(f"No completed run for {job['label']}")
        files = ([Path(job['source_metrics'])] if job.get('source_metrics') else []) + [run / 'metrics.json']
        partial = {}; sparse = {}; old_return = {}
        for file in files:
            partial.update(read_series(file, 'test_episode_shaping_reward_mean'))
            sparse.update(read_series(file, 'test_episode_sparse_reward_mean'))
            old_return.update(read_series(file, 'test_return_mean'))
        if set(partial) != set(sparse) or set(partial) != set(old_return):
            raise ValueError('Evaluation timestamps must agree across reward streams')
        x = np.array(sorted(partial), dtype=float)
        shaped = np.array([partial[t] for t in x]); delivery = np.array([sparse[t] for t in x])
        if not np.allclose(shaped, [old_return[t] for t in x]):
            raise ValueError('Source run is not the expected shaped-only evaluation condition')
        for metric, y in [('delivery', delivery), ('partial', shaped), ('combined', delivery + shaped)]:
            auc = float(np.trapezoid(y, x) / (x[-1] - x[0]))
            series[job['method'], job['seed'], metric] = (x, y)
            rows.append(dict(method=job['method'], seed=job['seed'], metric=metric,
                             first_step=x[0], last_step=x[-1], final_return=y[-1], normalized_auc=auc))
        provenance.append(dict(method=job['method'], seed=job['seed'], label=job['label'],
                               metrics_files=list(map(str, files))))
    out = create_run_directory(ROOT / 'results/overcooked_reports',
        'cramped_room__maca-b0p1+mappo+qmix__reward-norm__5m-delivery-eval__4seeds')
    (out / 'sources.json').write_text(json.dumps(provenance, indent=2))
    with (out / 'per_seed_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = []
    for method in METHODS:
        for metric in ('delivery', 'partial', 'combined'):
            selected = [r for r in rows if r['method'] == method and r['metric'] == metric]
            summary.append(dict(method=method, metric=metric, seeds=len(selected),
                final_mean=np.mean([r['final_return'] for r in selected]),
                final_sd=np.std([r['final_return'] for r in selected], ddof=1),
                auc_mean=np.mean([r['normalized_auc'] for r in selected]),
                auc_sd=np.std([r['normalized_auc'] for r in selected], ddof=1)))
    with (out / 'comparison.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    colors = dict(zip(METHODS, ('#d62728', '#1f77b4', '#2ca02c')))
    fig, axes = plt.subplots(3, 4, figsize=(18, 11), sharex=True, sharey='row')
    combined_fig, combined_axes = plt.subplots(3, 1, figsize=(10, 11))
    for row, metric in enumerate(('delivery', 'partial', 'combined')):
        for method in METHODS:
            group = [series[method, seed, metric] for seed in SEEDS]
            start = max(x[0] for x, _ in group); stop = min(x[-1] for x, _ in group)
            grid = np.linspace(start, stop, 401)
            ys = np.stack([np.interp(grid, x, y) for x, y in group])
            ax = combined_axes[row]
            ax.plot(grid / 1e6, ys.mean(0), label=method, color=colors[method])
            ax.fill_between(grid / 1e6, ys.mean(0)-ys.std(0, ddof=1), ys.mean(0)+ys.std(0, ddof=1), color=colors[method], alpha=.15)
            for col, seed in enumerate(SEEDS):
                x, y = series[method, seed, metric]
                axes[row, col].plot(x / 1e6, y, color=colors[method], label=method,
                    linestyle='--' if method=='maca_mappo' else '-', zorder=4 if method=='maca_mappo' else 2)
        for ax in [combined_axes[row], *axes[row]]:
            ax.set(xlabel='Environment steps (millions)', ylabel=f'{metric} evaluation return'); ax.grid(alpha=.2); ax.legend(fontsize=7)
        for col, seed in enumerate(SEEDS): axes[row, col].set_title(f'Seed {seed}')
    for figure, filename in [(fig, 'per_seed_delivery_comparison.png'), (combined_fig, 'combined_delivery_comparison.png')]:
        figure.suptitle('Standard Cramped Room · existing policies trained with partial reward only')
        figure.tight_layout(); figure.savefig(out / filename, dpi=150); plt.close(figure)
    print(out)
    for row in summary: print(row)


if __name__ == '__main__':
    main()
