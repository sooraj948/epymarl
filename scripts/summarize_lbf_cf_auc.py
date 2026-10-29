"""Per-seed exact trapezoidal AUCs for completed CF campaign groups 1–6 only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment_paths import resolve_result_path
from plot_shared_suite import metric_series, write_csv

METRICS = {'test_return_mean': 'Evaluation', 'return_mean': 'Training'}


def normalized_auc(steps, values, start, stop):
    """Integrate logged piecewise-linear data exactly inside observed support."""
    if stop <= start or start < steps[0] or stop > steps[-1]:
        raise ValueError('AUC window must lie inside observed support')
    interior = (steps > start) & (steps < stop)
    x = np.r_[start, steps[interior], stop]
    y = np.interp(x, steps, values)
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) * .5) / (stop - start))


def summarize(campaign, tolerance=.01, output=None):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Tie tolerance must be finite and nonnegative')
    campaign = resolve_result_path(campaign)
    output = Path(output) if output else campaign / 'auc_summary_completed_exp1_to6'
    plan = json.loads((campaign / 'experiment_plan.json').read_text())
    selected = sorted((s for s in plan if s['number'] in range(1,7)), key=lambda s:s['number'])
    if [s['number'] for s in selected] != list(range(1,7)):
        raise ValueError('Expected all six prescribed completed groups')
    runs, labels, group_numbers, sources = {}, {}, {}, []
    for stage in selected:
        folder = resolve_result_path(stage['output'])
        source = json.loads((folder / 'comparison_sources.json').read_text())
        labels.update(source['stage']['plot_labels'])
        group_numbers[stage['task'], stage['method']] = stage['number']
        for method, paths in source['cohorts'].items():
            if method == 'true_signed_v_b0p08':
                raise ValueError('Group 7 must not enter this summary')
            for seed, path in paths.items():
                path = resolve_result_path(path)
                key = stage['task'], method, int(seed)
                if key in runs:
                    if runs[key]['folder'] != path:
                        raise ValueError(f'Conflicting duplicate run {key}')
                    continue
                c = json.loads((path / 'config.json').read_text())
                r = json.loads((path / 'run.json').read_text())
                if r['status'] != 'COMPLETED' or c['seed'] != int(seed) or c['env_args']['key'] != stage['environment']:
                    raise ValueError(f'Wrong or incomplete source {path}')
                if c['t_max'] < 3_000_000:
                    raise ValueError(f'Insufficient run budget {path}')
                data = (path / 'metrics.json').read_bytes()
                runs[key] = {'folder':path, 'config':c, 'metrics':json.loads(data)}
                sources.append({'task':key[0], 'method':method, 'seed':int(seed), 'folder':str(path),
                                'label':c['label'], 'metrics_sha256':hashlib.sha256(data).hexdigest()})
    summaries, individual, windows = [], [], []
    for task in sorted({k[0] for k in runs}):
        task_runs = {k:v for k,v in runs.items() if k[0] == task}
        seeds = sorted(k[2] for k in task_runs if k[1] == 'mappo')
        methods = sorted({k[1] for k in task_runs}, key=lambda m:(-2 if m=='mappo' else -1 if m=='reference' else group_numbers[task,m]))
        if len(seeds)!=4 or any(sorted(k[2] for k in task_runs if k[1]==m)!=seeds for m in methods):
            raise ValueError(f'Expected four matched seeds for {task}')
        for metric, metric_label in METRICS.items():
            series = {k:metric_series(v['metrics'], metric) for k,v in task_runs.items()}
            start = max(x[0] for x,y in series.values())
            stop = min(3_000_000, min(x[-1] for x,y in series.values()))
            windows.append({'task':task, 'metric':metric, 'start_step':float(start), 'stop_step':float(stop)})
            aucs = {(method,seed): normalized_auc(*series[task,method,seed],start,stop)
                    for method in methods for seed in seeds}
            for method in methods:
                values = np.array([aucs[method,seed] for seed in seeds])
                deltas = np.array([aucs[method,seed]-aucs['mappo',seed] for seed in seeds])
                summaries.append({'task':task,'metric':metric,'metric_label':metric_label,
                    'group': group_numbers.get((task,method), 'baseline' if method=='mappo' else 'historical'),
                    'method':method, 'label':labels[method], 'n_seeds':len(seeds),
                    'start_step':float(start), 'stop_step':float(stop),
                    'mean_auc':float(values.mean()), 'sample_sd':float(values.std(ddof=1)),
                    'cross_seed_variance':float(values.var(ddof=1)),
                    'mean_paired_delta_vs_vanilla':float(deltas.mean()),
                    'maca_below_vanilla':int(np.count_nonzero(deltas < -tolerance)) if method!='mappo' else '',
                    'approximately_tied_seeds':int(np.count_nonzero(np.abs(deltas)<=tolerance)) if method!='mappo' else '',
                    'maca_above_vanilla':int(np.count_nonzero(deltas > tolerance)) if method!='mappo' else ''})
                individual.extend({'task':task, 'metric':metric,'method':method,'seed':seed,
                    'normalized_auc':aucs[method,seed], 'raw_auc_return_steps':aucs[method,seed]*(stop-start),
                    'vanilla_auc':aucs['mappo',seed], 'paired_delta':aucs[method,seed]-aucs['mappo',seed],
                    'comparison':('baseline' if method=='mappo' else 'below' if aucs[method,seed]-aucs['mappo',seed]<-tolerance
                                  else 'above' if aucs[method,seed]-aucs['mappo',seed]>tolerance else 'approximately_tied')}
                    for seed in seeds)
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'auc_summary.csv', summaries)
    write_csv(output/'auc_per_seed.csv', individual)
    metadata = {'included_groups':list(range(1,7)), 'excluded_groups':[7],
                'formula':'trapz(return, steps) / (stop-start), piecewise linear at all logged knots plus interpolated boundaries',
                'windows':windows,'tie_tolerance':tolerance,'below_rule':'paired MACA AUC - same-seed vanilla AUC < -tolerance',
                'std_and_variance':'sample across four per-seed AUCs, ddof=1',
                'smoothing':'none', 'extrapolation':'none', 'sources':sources,'summary':summaries}
    (output/'auc_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    lines = ['# Completed CF campaign groups 1–6: normalized return AUC', '',
             f'Four matched seeds; sample SD and variance (ddof=1). Differences within ±{tolerance:g} are ties.', '',
             'AUC is divided by observed window length, so it is the mean return over training steps. Group 7 is excluded.', '']
    for metric, title in METRICS.items():
        lines += [f'## {title}', '', '| Task | Group | Method | Mean AUC ± SD | Cross-seed variance | Below vanilla |',
                  '| --- | --- | --- | ---: | ---: | ---: |']
        for row in summaries:
            if row['metric']!=metric:continue
            below='—' if row['method']=='mappo' else f"{row['maca_below_vanilla']}/4"
            lines.append(f"| {row['task']} | {row['group']} | {row['label']} | {row['mean_auc']:.4f} ± {row['sample_sd']:.4f} | {row['cross_seed_variance']:.6f} | {below} |")
        lines += ['', 'Common observed windows (environment steps):', '']
        for window in windows:
            if window['metric']==metric:
                lines.append(f"- {window['task']}: {window['start_step']:,.0f}–{window['stop_step']:,.0f}")
        lines.append('')
    (output/'auc_tables.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--tie-tolerance',type=float,default=.01)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    summarize(args.campaign,args.tie_tolerance,args.output)


if __name__=='__main__':
    main()
