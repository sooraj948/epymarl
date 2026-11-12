"""Fresh standard Overcooked experiments with common delivery-plus-partial rewards."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiment_paths import create_run_directory
from run_comparison import ROOT, Job, run_pool
from run_overcooked_comparison import command_for, sacred_run, SEEDS, METHODS


def report(out, jobs):
    curves = {}; rows = []
    methods = list(dict.fromkeys(job.get('report_method', job['method']) for job in jobs))
    for job in jobs:
        report_method = job.get('report_method', job['method'])
        run = sacred_run(job['method'], job['label'])
        if run is None:
            continue
        metrics = json.loads((run / 'metrics.json').read_text())
        if job.get('source_metrics'):
            merged = {}
            for source in [*map(Path,job['source_metrics']), run / 'metrics.json']:
                for key, value in json.loads(source.read_text()).items():
                    merged.setdefault(key, {}).update(zip(value.get('steps',[]),value.get('values',[])))
            metrics = {key:dict(steps=sorted(points),values=[points[t] for t in sorted(points)]) for key,points in merged.items()}
        for name, key in [('delivery','test_episode_delivery_reward_mean'),
                          ('partial','test_episode_shaping_reward_mean'),
                          ('combined','test_return_mean')]:
            series = metrics[key]
            points = dict(zip(series['steps'], series['values']))
            x = np.array(sorted(points), dtype=float)
            y = np.array([points[t] for t in x], dtype=float)
            if not len(x):
                continue
            curves[report_method, job['seed'], name] = (x, y)
            auc = float(np.trapezoid(y,x)/(x[-1]-x[0])) if len(x)>1 else float(y[-1])
            rows.append([report_method,job['seed'],name,x[0],x[-1],y[-1],auc,str(run)])
        d = curves.get((report_method,job['seed'],'delivery'))
        s = curves.get((report_method,job['seed'],'partial'))
        t = curves.get((report_method,job['seed'],'combined'))
        if d and s and t:
            assert np.array_equal(d[0],s[0]) and np.array_equal(d[0],t[0])
            assert np.allclose(d[1]+s[1], t[1]), 'Training/eval return does not equal delivery plus partial reward'
    fig, axes = plt.subplots(3,4,figsize=(18,11),sharex=True,sharey='row')
    aggregate, panels = plt.subplots(3,1,figsize=(10,11))
    colors = dict(zip(methods,('#d62728','#1f77b4','#2ca02c')))
    for row, name in enumerate(('delivery','partial','combined')):
        for method in methods:
            selected = []
            for col, seed in enumerate(SEEDS):
                curve = curves.get((method,seed,name))
                if curve is None:
                    continue
                x,y = curve; selected.append(curve)
                axes[row,col].plot(x/1e6,y,label=method,color=colors[method],
                                  linestyle='--' if method=='maca_mappo' else '-')
            if selected:
                grid = np.linspace(max(x[0] for x,_ in selected),min(x[-1] for x,_ in selected),401)
                values = np.stack([np.interp(grid,x,y) for x,y in selected])
                mean = values.mean(0)
                sd = values.std(0,ddof=1) if len(selected)>1 else np.zeros_like(mean)
                panels[row].plot(grid/1e6,mean,color=colors[method],label=f'{method} (n={len(selected)})')
                panels[row].fill_between(grid/1e6,mean-sd,mean+sd,color=colors[method],alpha=.15)
        for ax in [panels[row],*axes[row]]:
            ax.set(xlabel='Environment steps (millions)',ylabel=f'{name} evaluation return')
            ax.grid(alpha=.2)
            if ax.lines: ax.legend(fontsize=7)
        for col,seed in enumerate(SEEDS):axes[row,col].set_title(f'Seed {seed}')
    for figure, filename in [(fig,'per_seed_comparison.png'),(aggregate,'combined_comparison.png')]:
        figure.suptitle('Standard Cramped Room · training reward = 20 per delivery + common partial rewards')
        figure.tight_layout(); figure.savefig(out/filename,dpi=150); plt.close(figure)
    with (out/'auc_comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['method','seed','metric','first_step','last_step','final_return','normalized_auc','sacred_path']);writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=5_000_000)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--resume-suite',type=Path,help='Continue complete final checkpoints from this corrected-reward suite')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    out=args.output or create_run_directory(ROOT/'results/overcooked_delivery_shaped',
        f'cramped_room__maca-b0p1+mappo+qmix__reward-norm__{args.steps}steps-delivery+partial__4seeds',args.dry_run)
    jobs=[]
    source_jobs = (json.loads((args.resume_suite/'commands.json').read_text()) if args.resume_suite else [])
    for method in METHODS:
        for seed in SEEDS:
            cmd,_=command_for('partial',method,seed,args.steps,500,out)
            cmd=[v.replace('--env-config=overcooked','--env-config=overcooked_delivery_shaped')
                   .replace('env_args.reward_type=shaped','env_args.reward_type=delivery_shaped')
                 for v in cmd if not v.startswith('label=')]
            assert not any(v.startswith('checkpoint_path=') for v in cmd)
            checkpoint = None
            sources = []
            if args.resume_suite:
                prior=next(j for j in source_jobs if j['method']==method and j['seed']==seed)
                assert prior['training_reward']=='20_per_delivery_plus_common_partial'
                previous=sacred_run(method,prior['label'])
                if previous is None:raise ValueError('Source run is not complete')
                log=args.resume_suite/'logs'/method/f'{method}_seed_{seed}.log'
                folders=re.findall(r'Saving latest model at timestep \d+ in (.+)',log.read_text())
                folder=Path(folders[-1].strip())
                checkpoint=max((p for p in folder.iterdir() if p.name.isdigit()),key=lambda p:int(p.name))
                meta=json.loads((checkpoint/'continuation.json').read_text())
                if meta['timestep'] >= args.steps:raise ValueError('Checkpoint already meets budget')
                cmd.extend([f'checkpoint_path={folder}',f'load_step={checkpoint.name}'])
                sources=prior.get('source_metrics',[])+[str(previous/'metrics.json')]
            label=f'overcooked_delivery_shaped_{method}_s{seed}_'+hashlib.sha256('\n'.join(cmd).encode()).hexdigest()[:12]
            cmd.append(f'label={label}')
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--train',*cmd[3:]]
            jobs.append(dict(method=method,seed=seed,label=label,budget_steps=args.steps,
                             fresh_start=checkpoint is None,source_metrics=sources,
                             training_reward='20_per_delivery_plus_common_partial',command=cmd))
    if args.dry_run:
        print(json.dumps(jobs,indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'commands.json'
    if manifest.exists() and json.loads(manifest.read_text())!=jobs:raise ValueError('Resume manifest differs')
    manifest.write_text(json.dumps(jobs,indent=2));print(out,flush=True)
    report(out,jobs)
    for method in METHODS:
        pending=[j for j in jobs if j['method']==method and sacred_run(method,j['label']) is None]
        if pending:
            run_pool([Job(method,j['seed'],j['command'],args.steps) for j in pending],out/'logs'/method,4,on_complete=lambda _:report(out,jobs))
        report(out,jobs)
    print('All corrected-reward runs complete',flush=True)


if __name__=='__main__':
    if '--train' in sys.argv:
        sys.argv.remove('--train')
        sys.path.insert(0,str(ROOT/'src'))
        from overcooked_checkpointing import install
        install()
        sys.argv[0]=str(ROOT/'src/main.py')
        runpy.run_path(sys.argv[0],run_name='__main__')
    else:
        main()
