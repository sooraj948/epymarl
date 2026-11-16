"""Fresh episodic MACA/MAPPO comparison: four seeds, 10M steps, 100 test episodes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiment_paths import create_run_directory
from run_comparison import ROOT, Job, run_pool
from run_overcooked_comparison import command_for, sacred_run, SEEDS

METHODS = ('maca_mappo', 'mappo')
METRICS = (('total_return','test_return_mean'),
           ('delivery_return','test_episode_delivery_reward_mean'),
           ('win_rate','test_battle_won_mean'))


def build_jobs(out, steps, quota):
    jobs=[]
    for method in METHODS:
        for seed in SEEDS:
            command,_=command_for('partial',method,seed,steps,500,out)
            command=[v.replace('--env-config=overcooked','--env-config=overcooked_episodic')
                      .replace('test_nepisode=20','test_nepisode=100')
                      .replace('maca.shape_wins=True','maca.shape_wins=False')
                     for v in command if not v.startswith('label=')]
            command.append(f'env_args.soups_to_win={quota}')
            assert not any(v.startswith(('checkpoint_path=','load_step=')) for v in command)
            label=f'episodic_fresh_eval100_{method}_s{seed}_'+hashlib.sha256('\n'.join(command).encode()).hexdigest()[:12]
            command.append(f'label={label}')
            command=[sys.executable,'-u',str(Path(__file__).resolve()),'--train',*command[3:]]
            jobs.append(dict(method=method,seed=seed,label=label,budget_steps=steps,
                fresh_start=True,evaluation_episodes=100,evaluation_action_selection='stochastic',
                soups_to_win=quota,command=command))
    return jobs


def report(out,jobs,layout='cramped_room'):
    rows=[];curves={}
    for job in jobs:
        folder=sacred_run(job['method'],job['label'],layout)
        if folder is None:continue
        data=json.loads((folder/'metrics.json').read_text())
        for name,key in METRICS:
            series=data[key];points=dict(zip(series['steps'],series['values']))
            if not points:continue
            x=np.array(sorted(points),float);y=np.array([points[t] for t in x],float)
            if name=='win_rate' and ((y<0).any() or (y>1).any()):raise ValueError('Invalid win rates')
            curves[job['method'],job['seed'],name]=(x,y)
            area=float(np.trapezoid(y,x)) if len(x)>1 else 0.0
            normalized=area/(x[-1]-x[0]) if len(x)>1 else float(y[-1])
            rows.append(dict(method=job['method'],seed=job['seed'],metric=name,
                first_step=x[0],last_step=x[-1],final_value=y[-1],auc=area,normalized_auc=normalized,
                sacred_path=str(folder)))
        delivery=data['test_episode_delivery_reward_mean']
        soup=data['test_soups_delivered_mean']
        assert delivery['steps']==soup['steps']
        assert np.allclose(delivery['values'],20*np.array(soup['values']))
        total=data['test_return_mean'];partial=data['test_episode_shaping_reward_mean']
        assert total['steps']==delivery['steps']==partial['steps']
        assert np.allclose(total['values'],np.array(delivery['values'])+np.array(partial['values']))
    fig,axes=plt.subplots(3,4,figsize=(18,11),sharex=True,sharey='row')
    mean_fig,mean_axes=plt.subplots(3,1,figsize=(10,11))
    colors={'maca_mappo':'#d62728','mappo':'#1f77b4'}
    for idx,(name,_) in enumerate(METRICS):
        for method in METHODS:
            selected=[]
            for col,seed in enumerate(SEEDS):
                curve=curves.get((method,seed,name))
                if curve is None:continue
                x,y=curve;selected.append(curve)
                axes[idx,col].plot(x/1e6,y,label=method,color=colors[method],
                    linestyle='--' if method=='maca_mappo' else '-',
                    marker='o' if method=='maca_mappo' else None,markevery=5,markersize=3,
                    zorder=4 if method=='maca_mappo' else 2)
            if selected:
                grid=np.linspace(max(x[0] for x,_ in selected),min(x[-1] for x,_ in selected),401)
                values=np.stack([np.interp(grid,x,y) for x,y in selected])
                mean=values.mean(0);sd=values.std(0,ddof=1) if len(values)>1 else np.zeros_like(mean)
                mean_axes[idx].plot(grid/1e6,mean,color=colors[method],label=f'{method} (n={len(selected)})')
                mean_axes[idx].fill_between(grid/1e6,mean-sd,mean+sd,color=colors[method],alpha=.15)
        for ax in [mean_axes[idx],*axes[idx]]:
            ax.set(xlabel='Environment steps (millions)',ylabel=name.replace('_',' '));ax.grid(alpha=.2)
            if name=='win_rate':ax.set_ylim(-.02,1.02)
            if ax.lines:ax.legend(fontsize=7)
        for col,seed in enumerate(SEEDS):axes[idx,col].set_title(f'Seed {seed}')
    for figure,filename in ((fig,'per_seed_comparison.png'),(mean_fig,'combined_comparison.png')):
        figure.suptitle(f'Episodic {layout.replace("_", " ").title()} · fresh training · 100 stochastic evaluation episodes')
        figure.tight_layout();figure.savefig(out/filename,dpi=150);plt.close(figure)
    with (out/'auc_per_seed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['method','seed','metric','first_step','last_step','final_value','auc','normalized_auc','sacred_path'])
        writer.writeheader();writer.writerows(rows)
    summary=[]
    for method in METHODS:
        for name,_ in METRICS:
            selected=[r for r in rows if r['method']==method and r['metric']==name]
            if not selected:continue
            summary.append(dict(method=method,metric=name,completed_seeds=len(selected),
                final_mean=float(np.mean([r['final_value'] for r in selected])),
                final_sd=float(np.std([r['final_value'] for r in selected],ddof=1)) if len(selected)>1 else 0.0,
                auc_mean=float(np.mean([r['normalized_auc'] for r in selected])),
                auc_sd=float(np.std([r['normalized_auc'] for r in selected],ddof=1)) if len(selected)>1 else 0.0))
    with (out/'auc_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['method','metric','completed_seeds','final_mean','final_sd','auc_mean','auc_sd'])
        writer.writeheader();writer.writerows(summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--steps',type=int,default=10_000_000)
    parser.add_argument('--soups-to-win',type=int,default=2)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if min(args.steps,args.soups_to_win)<1:parser.error('Budget and soup quota must be positive')
    out=args.output or create_run_directory(ROOT/'results/episodic_overcooked_eval100',
        f'cramped_room-K{args.soups_to_win}__maca-b0p1+mappo__reward-norm__{args.steps}steps-eval100-fresh__4seeds',args.dry_run)
    jobs=build_jobs(out,args.steps,args.soups_to_win)
    if args.dry_run:print(json.dumps(jobs,indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'commands.json'
    if manifest.exists() and json.loads(manifest.read_text())!=jobs:raise ValueError('Existing manifest differs')
    manifest.write_text(json.dumps(jobs,indent=2));print(out,flush=True)
    report(out,jobs)
    for method in METHODS:
        pending=[j for j in jobs if j['method']==method and sacred_run(method,j['label']) is None]
        if pending:run_pool([Job(method,j['seed'],j['command'],args.steps) for j in pending],out/'logs'/method,4,on_complete=lambda _:report(out,jobs))
        report(out,jobs)
    print('Fresh episodic comparison complete',flush=True)


if __name__=='__main__':
    if '--train' in sys.argv:
        sys.argv.remove('--train');sys.path.insert(0,str(ROOT/'src'))
        from overcooked_checkpointing import install
        install()
        sys.argv[0]=str(ROOT/'src/main.py');runpy.run_path(sys.argv[0],run_name='__main__')
    else:main()
