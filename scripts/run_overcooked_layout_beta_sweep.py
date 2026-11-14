"""Standard Overcooked: two layouts, four MACA betas and MAPPO, four seeds."""
import argparse
import copy
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiment_paths import create_run_directory
from run_comparison import ROOT, Job, run_pool
from run_overcooked_beta005 import DEFAULT_SUITE

LAYOUTS = ('cramped_room', 'coordination_ring')
BETAS = (.1, .01, .2, .5)
SEEDS = (1587, 2398, 2875, 3370)
STEPS = 5_000_000
IGNORED = {'label', 'local_results_path', 'unique_token'}
METRICS = {'total': 'test_return_mean', 'delivery': 'test_episode_delivery_reward_mean',
           'partial': 'test_episode_shaping_reward_mean'}


def canonical(config):
    result = copy.deepcopy({k:v for k,v in config.items() if k not in IGNORED})
    # Older runs used the same MLP mixer before its default acquired a config key.
    if result.get('maca', {}).get('mixer_type') == 'mlp':
        result['maca'].pop('mixer_type')
    return result


def records(methods=('maca_mappo', 'mappo')):
    """Only inspect the requested algorithms/layouts, never scan result trees."""
    found = []
    for method in methods:
        for layout in LAYOUTS:
            for path in (ROOT/'results/sacred'/method/layout).glob('*/config.json'):
                try:
                    config = json.loads(path.read_text())
                    run = json.loads(path.with_name('run.json').read_text())
                    found.append((path.parent, config, run['status']))
                except (OSError, ValueError, KeyError):
                    continue
    return found


def locate(job):
    if job.get('reuse_path'):
        path = Path(job['reuse_path'])
        return path, json.loads((path/'run.json').read_text())['status']
    paths = (ROOT/'results/sacred'/job['method']/job['layout']).glob('*/config.json')
    for path in sorted(paths, key=lambda p:p.stat().st_mtime, reverse=True):
        try:
            if json.loads(path.read_text()).get('label') == job['label']:
                return path.parent, json.loads(path.with_name('run.json').read_text())['status']
        except (OSError, ValueError, KeyError):
            pass
    return None, 'PENDING'


def plan(suite, out, betas=BETAS, include_mappo=True):
    originals = json.loads((suite/'commands.json').read_text())
    existing = records()
    jobs = []
    for layout in LAYOUTS:
        for beta in (*betas, *((None,) if include_mappo else ())):
            method = 'mappo' if beta is None else 'maca_mappo'
            variant = 'mappo' if beta is None else f'maca_b{str(beta).replace(".", "p")}'
            for seed in SEEDS:
                prior = next(j for j in originals if j['method']==method and j['seed']==seed)
                source = next(c for _,c,status in existing if c.get('label')==prior['label'] and status=='COMPLETED')
                assert prior['budget_steps']==STEPS and prior['fresh_start']
                assert prior['training_reward']=='20_per_delivery_plus_common_partial'
                expected = copy.deepcopy(source)
                expected['env_args']['key'] = layout
                if beta is not None:
                    expected['maca']['beta'] = beta
                command = []
                for arg in prior['command']:
                    if arg.startswith('label='):
                        continue
                    if arg.startswith('env_args.key='):
                        arg = f'env_args.key={layout}'
                    if arg.startswith('maca.beta='):
                        arg = f'maca.beta={beta}'
                    if arg.startswith('local_results_path='):
                        arg = f'local_results_path={out/"artifacts"/layout/variant}'
                    command.append(arg)
                identity = hashlib.sha256(json.dumps(canonical(expected), sort_keys=True).encode()).hexdigest()[:12]
                label = f'overcooked_delivery_{layout}_{variant}_s{seed}_{identity}'
                command.append(f'label={label}')
                job = dict(layout=layout, method=method, variant=variant, beta=beta, seed=seed,
                           label=label, command=command, budget_steps=STEPS,
                           training_reward=prior['training_reward'], fresh_start=True,
                           expected_config=canonical(expected))
                matches = [(p,c,s) for p,c,s in existing if s in ('COMPLETED','RUNNING')
                           and canonical(c)==canonical(expected)]
                matches.sort(key=lambda item:item[2]!='COMPLETED')
                if matches:
                    path, config, status = matches[0]
                    job.update(reuse_path=str(path.resolve()), reuse_status=status,
                               source_label=config['label'])
                jobs.append(job)
    return jobs


def report(out, jobs):
    rows, curves, statuses = [], {}, []
    for job in jobs:
        path, status = locate(job)
        statuses.append(dict(layout=job['layout'], variant=job['variant'], seed=job['seed'],
                             status=status, sacred_path=str(path) if path else None))
        if path is None:
            continue
        config = json.loads((path/'config.json').read_text())
        assert canonical(config)==job['expected_config'], f'Configuration drift: {path}'
        try:
            metrics = json.loads((path/'metrics.json').read_text())
        except (OSError, ValueError):
            continue
        for metric, key in METRICS.items():
            series = metrics.get(key, {})
            points = dict(zip(series.get('steps', []), series.get('values', [])))
            if not points:
                continue
            rawx = np.array(sorted(points), dtype=float)
            rawy = np.array([points[t] for t in rawx])
            # Same integration bounds for all completed runs, ignoring batch overshoot.
            start, end = 5000., min(float(STEPS), rawx[-1])
            if end<=start or rawx[0]>start:
                continue
            x = np.r_[start, rawx[(rawx>start)&(rawx<end)], end]
            y = np.interp(x, rawx, rawy)
            curves[job['layout'],job['variant'],job['seed'],metric] = (x,y)
            area = float(np.trapezoid(y,x))
            rows.append(dict(layout=job['layout'], method=job['variant'], seed=job['seed'],
                             metric=metric, status=status, first_step=start, last_step=end,
                             final_return=y[-1], auc=area, normalized_auc=area/(end-start),
                             sacred_path=str(path)))
        arrays = [curves.get((job['layout'],job['variant'],job['seed'],k)) for k in METRICS]
        if all(a is not None for a in arrays):
            assert all(np.array_equal(arrays[0][0],a[0]) for a in arrays)
            assert np.allclose(arrays[0][1],arrays[1][1]+arrays[2][1])
    (out/'run_status.json').write_text(json.dumps(statuses, indent=2)+'\n')
    headers = ['layout','method','seed','metric','status','first_step','last_step',
               'final_return','auc','normalized_auc','sacred_path']
    with (out/'auc_per_seed.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=headers);writer.writeheader();writer.writerows(rows)
    with (out/'auc_aggregate.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['layout','method','metric','seeds','final_return_mean','final_return_sd',
                         'normalized_auc_mean','normalized_auc_sd','all_completed'])
        for layout in LAYOUTS:
            for variant in dict.fromkeys(j['variant'] for j in jobs):
                for metric in METRICS:
                    group=[r for r in rows if (r['layout'],r['method'],r['metric'])==(layout,variant,metric)]
                    if not group:continue
                    final=np.array([r['final_return'] for r in group]);auc=np.array([r['normalized_auc'] for r in group])
                    writer.writerow([layout,variant,metric,len(group),final.mean(),final.std(ddof=1) if len(group)>1 else 0,
                                     auc.mean(),auc.std(ddof=1) if len(group)>1 else 0,
                                     len(group)==4 and all(r['status']=='COMPLETED' for r in group)])
    for layout in LAYOUTS:
        variants=list(dict.fromkeys(j['variant'] for j in jobs if j['layout']==layout))
        aggregate, panels=plt.subplots(3,1,figsize=(11,12))
        perseed, axes=plt.subplots(3,4,figsize=(20,12),sharex=True,sharey='row')
        for row,metric in enumerate(METRICS):
            for colorm,variant in enumerate(variants):
                color=plt.get_cmap('tab20' if len(variants)>10 else 'tab10')(colorm)
                selected=[]
                for col,seed in enumerate(SEEDS):
                    curve=curves.get((layout,variant,seed,metric))
                    if curve is None:continue
                    x,y=curve;selected.append(curve)
                    axes[row,col].plot(x/1e6,y,label=variant,color=color)
                if selected:
                    grid=np.linspace(max(x[0] for x,_ in selected),min(x[-1] for x,_ in selected),401)
                    values=np.stack([np.interp(grid,x,y) for x,y in selected])
                    mean=values.mean(0);sd=values.std(0,ddof=1) if len(values)>1 else np.zeros_like(mean)
                    panels[row].plot(grid/1e6,mean,label=f'{variant} (n={len(values)})',color=color)
                    panels[row].fill_between(grid/1e6,mean-sd,mean+sd,color=color,alpha=.12)
            for ax in [panels[row],*axes[row]]:
                ax.set(xlabel='Environment steps (millions)',ylabel=f'{metric} evaluation return')
                ax.grid(alpha=.2)
                if ax.lines:ax.legend(fontsize=7)
            for col,seed in enumerate(SEEDS):axes[row,col].set_title(f'Seed {seed}')
        for fig,name in [(aggregate,'combined'),(perseed,'per_seed')]:
            fig.suptitle(f'{layout}: +20 per soup + common partial rewards; mean ± seed SD')
            fig.tight_layout();fig.savefig(out/f'{layout}_{name}.png',dpi=140);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-suite',type=Path,default=DEFAULT_SUITE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    if args.report_only and not args.output:parser.error('--report-only requires --output')
    out=args.output or create_run_directory(ROOT/'results/overcooked_delivery_shaped',
        'cramped_room+coordination_ring__maca-b0p1-0p01-0p2-0p5+mappo__reward-norm__5m__4seeds',args.dry_run)
    out=out.resolve()
    manifest=out/'commands.json'
    jobs=json.loads(manifest.read_text()) if manifest.exists() else plan(args.source_suite.resolve(),out)
    if args.dry_run:
        print(json.dumps(dict(output=str(out), jobs=jobs),indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        report(out,jobs);return
    with (out/'.launcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not manifest.exists():manifest.write_text(json.dumps(jobs,indent=2)+'\n')
        print(f'Output: {out}',flush=True)
        print(f'Planned {len(jobs)} runs; reused {sum(bool(j.get("reuse_path")) for j in jobs)} existing runs',flush=True)
        report(out,jobs)
        for layout in LAYOUTS:
            for variant in dict.fromkeys(j['variant'] for j in jobs):
                selected=[j for j in jobs if j['layout']==layout and j['variant']==variant]
                pending=[j for j in selected if locate(j)[1]!='COMPLETED' and not j.get('reuse_path')]
                if pending:
                    run_pool([Job(j['method'],j['seed'],j['command'],STEPS) for j in pending],
                             out/'logs'/layout/variant,4,on_complete=lambda _:report(out,jobs))
                report(out,jobs)
        while any(locate(j)[1]=='RUNNING' for j in jobs if j.get('reuse_path')):
            print('Waiting for matching externally running experiments; no duplicate runs launched.',flush=True)
            time.sleep(30)
        report(out,jobs)
        failed=[j for j in jobs if locate(j)[1]!='COMPLETED']
        if failed:raise RuntimeError(f'{len(failed)} experiments did not complete; see run_status.json')
        print('All runs complete; per-layout plots and AUC tables updated.',flush=True)


if __name__=='__main__':main()
