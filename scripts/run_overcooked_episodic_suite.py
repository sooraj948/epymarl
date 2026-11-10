"""Episodic 5M comparison, then standard 5M continuation/fresh baselines."""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment_paths import create_run_directory
from run_comparison import ROOT,Job,run_pool
from run_overcooked_comparison import command_for,sacred_run,SEEDS,METHODS
OLD=ROOT/'results/overcooked_comparison/cramped_room__maca-b0p1-all-episodes__reward-norm__3m-partial__4seeds__20261110T163908Z_isuq3jg2'


def report(out,jobs):
    rows=[]
    for task in ('episodic','standard'):
        fig,axs=plt.subplots(2,1,figsize=(10,8))
        seeds_fig,seeds_axes=plt.subplots(2,4,figsize=(18,8),sharex=True)
        for j in jobs:
            if j['task']!=task:continue
            run=sacred_run(j['method'],j['label'])
            if run is None:continue
            metrics=json.loads((run/'metrics.json').read_text())
            for idx,key in enumerate(('test_return_mean','test_battle_won_mean')):
                if key not in metrics:continue
                points=dict(zip(metrics[key]['steps'],metrics[key]['values']))
                if j.get('source_metrics'):
                    source=json.loads(Path(j['source_metrics']).read_text()).get(key,{})
                    points={**dict(zip(source.get('steps',[]),source.get('values',[]))),**points}
                x=np.array(sorted(points));y=np.array([points[t] for t in x]);auc=float(np.trapezoid(y,x)/(x[-1]-x[0])) if len(x)>1 else float(y[-1])
                rows.append([task,j['method'],j['seed'],key,x[-1],y[-1],auc,str(run)])
                label=f"{j['method']} s{j['seed']}"
                color={'maca_mappo':'#d62728','mappo':'#1f77b4','qmix':'#2ca02c'}[j['method']]
                for ax in (axs[idx],seeds_axes[idx,list(SEEDS).index(j['seed'])]):
                    ax.plot(x/1e6,y,label=label,color=color,linestyle='--' if j['method']=='maca_mappo' else '-')
        for idx,name in enumerate(('Return','Win rate (K soups)')):
            for ax in [axs[idx],*seeds_axes[idx]]:
                ax.set(xlabel='Environment steps (millions)',ylabel=name);ax.grid(alpha=.2)
                if ax.lines:ax.legend(fontsize=6)
                elif idx==1 and task=='standard':ax.text(.1,.5,'No terminal win condition in standard Overcooked',transform=ax.transAxes)
            for col,seed in enumerate(SEEDS):seeds_axes[idx,col].set_title(f'Seed {seed}')
        fig.suptitle(task);fig.tight_layout();fig.savefig(out/f'{task}_combined.png',dpi=140);plt.close(fig)
        seeds_fig.suptitle(task);seeds_fig.tight_layout();seeds_fig.savefig(out/f'{task}_per_seed.png',dpi=140);plt.close(seeds_fig)
    with (out/'auc_comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['task','method','seed','metric','last_step','last_value','normalized_auc','sacred_path']);writer.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path);ap.add_argument('--dry-run',action='store_true');ap.add_argument('--steps',type=int,default=5_000_000);ap.add_argument('--soups-to-win',type=int,default=2);a=ap.parse_args()
    out=a.output or create_run_directory(ROOT/'results/overcooked_episodic',f'cramped_room-K{a.soups_to_win}__maca-b0p1+mappo+qmix__reward-norm__{a.steps}steps__4seeds',a.dry_run)
    jobs=[]
    for task in ('episodic','standard'):
        for method in METHODS:
            for seed in SEEDS:
                cmd,_=command_for('partial',method,seed,a.steps,500,out)
                cmd=[v for v in cmd if not v.startswith('label=')]
                source=None
                if task=='episodic':
                    cmd=[v.replace('--env-config=overcooked','--env-config=overcooked_episodic').replace('maca.shape_wins=True','maca.shape_wins=False') for v in cmd]
                    cmd.append(f'env_args.soups_to_win={a.soups_to_win}')
                elif method=='maca_mappo':
                    checkpoints=list((OLD/'artifacts/models').glob(f'maca_mappo_seed{seed}_cramped_room_*'))
                    if len(checkpoints)==1 and any(checkpoints[0].glob('*/maca_state.th')):
                        cmd.append(f'checkpoint_path={checkpoints[0]}')
                        original=next(j for j in json.loads((OLD/'commands.json').read_text()) if j['seed']==seed)
                        previous=sacred_run(method,original['label'])
                        source=str(previous/'metrics.json') if previous else None
                label=f'overcooked_{task}_{method}_{seed}_'+hashlib.sha256('\n'.join(cmd).encode()).hexdigest()[:12]
                cmd.append(f'label={label}');jobs.append(dict(task=task,method=method,seed=seed,label=label,command=cmd,source_metrics=source))
    if a.dry_run:
        print(json.dumps(jobs,indent=2));return
    out.mkdir(parents=True,exist_ok=True);(out/'commands.json').write_text(json.dumps(jobs,indent=2));print(out,flush=True)
    report(out,jobs)
    for task in ('episodic','standard'):
        for method in METHODS:
            pending=[j for j in jobs if j['task']==task and j['method']==method and sacred_run(method,j['label']) is None]
            if pending:run_pool([Job(f'{task}_{method}',j['seed'],j['command'],a.steps) for j in pending],out/'logs'/task/method,4,on_complete=lambda _:report(out,jobs))
            report(out,jobs)
    print('Completed all stages',flush=True)
if __name__=='__main__':main()
