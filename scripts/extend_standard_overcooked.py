"""Continue saved standard Overcooked policies from 5M to 10M steps."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/overcooked_episodic/cramped_room-K2__maca-b0p1+mappo+qmix__reward-norm__5msteps__4seeds__20261110T195110Z_8fopyv95'


def install_resume_hooks():
    """Restore available checkpoint state; scope these hooks to this entry point."""
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    from learners.ppo_learner import PPOLearner
    from learners.q_learner import QLearner
    from learners.teacher_checkpoint import metadata
    ppo_load = PPOLearner.load_models
    q_load = QLearner.load_models

    def load_ppo(self, path):
        ppo_load(self, path)
        self.old_mac.load_state(self.mac)
        # MACA's own loader restores its more complete maca_state.th afterward.
        if self.args.learner == 'ppo_learner' and self.args.standardise_rewards:
            teacher = torch.load(Path(path) / 'teacher.th', map_location='cpu', weights_only=True)
            if teacher['metadata'] != metadata(self.args, self.critic):
                raise ValueError('MAPPO checkpoint metadata does not match continuation')
            moments = teacher['reward_normalization']
            if moments is None:
                raise ValueError('Missing saved MAPPO reward moments')
            for name in ('mean', 'var', 'count'):
                value = moments[name]
                setattr(self.rew_ms, name, value.to(self.rew_ms.mean.device) if torch.is_tensor(value) else value)
        print(f'Restored PPO actor/critic/optimizers and available reward state from {path}', flush=True)

    def load_q(self, path):
        q_load(self, path)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        print('Restored QMIX networks and optimizer; target networks synchronized; '
              'replay and reward moments start fresh (not saved in source checkpoint).', flush=True)

    PPOLearner.load_models = load_ppo
    QLearner.load_models = load_q


def checkpoint_for(suite, job):
    log = suite / 'logs/standard' / job['method'] / f"standard_{job['method']}_seed_{job['seed']}.log"
    paths = re.findall(r'Saving latest model at timestep \d+ in (.+)', log.read_text())
    if not paths:
        raise ValueError(f'No saved model path in {log}')
    folder = Path(paths[-1].strip())
    candidates = [p for p in folder.iterdir() if p.name.isdigit() and p.is_dir()]
    latest = max(candidates, key=lambda p: int(p.name))
    required = ['agent.th'] + (['mixer.th', 'opt.th'] if job['method']=='qmix' else
        ['critic.th', 'agent_opt.th', 'critic_opt.th', 'maca_state.th' if job['method']=='maca_mappo' else 'teacher.th'])
    if any(not (latest / name).is_file() for name in required):
        raise ValueError(f'Incomplete checkpoint: {latest}')
    return latest


def build_jobs(source, out, steps):
    from run_overcooked_comparison import sacred_run
    jobs = []
    for old in json.loads((source / 'commands.json').read_text()):
        if old['task'] != 'standard':
            continue
        previous = sacred_run(old['method'], old['label'])
        if previous is None:
            raise ValueError('Source standard run must be complete')
        checkpoint = checkpoint_for(source, old)
        if int(checkpoint.name) >= steps:
            raise ValueError('Checkpoint already meets the requested budget')
        cmd = [v for v in old['command'][3:] if not v.startswith(('label=', 'checkpoint_path=', 'load_step=', 't_max=', 'local_results_path='))]
        cmd += [f't_max={steps}', f'checkpoint_path={checkpoint.parent}',
                f'load_step={checkpoint.name}', f'local_results_path={out / "artifacts"}']
        label = f"overcooked_10m_{old['method']}_s{old['seed']}_" + hashlib.sha256('\n'.join(cmd).encode()).hexdigest()[:12]
        cmd += [f'label={label}']
        sources = ([old['source_metrics']] if old.get('source_metrics') else []) + [str(previous / 'metrics.json')]
        jobs.append(dict(method=old['method'], seed=old['seed'], label=label, checkpoint=str(checkpoint),
            source_metrics=sources, budget_steps=steps,
            command=[sys.executable, '-u', str(Path(__file__).resolve()), '--train', *cmd]))
    return jobs


def report(out, jobs):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from run_overcooked_comparison import sacred_run, SEEDS
    rows=[];curves={};fig, axes=plt.subplots(3,4,figsize=(18,11),sharex=True,sharey='row')
    colors={'maca_mappo':'#d62728','mappo':'#1f77b4','qmix':'#2ca02c'}
    for job in jobs:
        files=list(map(Path,job['source_metrics']));run=sacred_run(job['method'],job['label'])
        if run: files.append(run/'metrics.json')
        streams={key:{} for key in ('partial','delivery')}
        for file in files:
            data=json.loads(file.read_text())
            for key,metric in [('partial','test_episode_shaping_reward_mean'),('delivery','test_episode_sparse_reward_mean')]:
                value=data[metric];streams[key].update(zip(value['steps'],value['values']))
        if streams['partial'].keys()!=streams['delivery'].keys():raise ValueError('Unaligned reward streams')
        x=np.array(sorted(streams['partial']),float)
        values={k:np.array([v[t] for t in x]) for k,v in streams.items()}
        values['combined']=values['partial']+values['delivery']
        for idx,key in enumerate(('delivery','partial','combined')):
            y=values[key];rows.append([job['method'],job['seed'],key,'COMPLETED' if run else 'source-only',x[-1],y[-1],float(np.trapezoid(y,x)/(x[-1]-x[0]))])
            curves[job['method'],job['seed'],key]=(x,y)
            ax=axes[idx,list(SEEDS).index(job['seed'])];ax.plot(x/1e6,y,label=job['method'],color=colors[job['method']],linestyle='--' if job['method']=='maca_mappo' else '-')
    for idx,key in enumerate(('delivery','partial','combined')):
        for col,seed in enumerate(SEEDS):
            ax=axes[idx,col];ax.set(title=f'Seed {seed}',xlabel='Environment steps (millions)',ylabel=f'{key} evaluation return');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Standard Cramped Room · 5M→10M continuation · partial-only training')
    fig.tight_layout();fig.savefig(out/'per_seed_comparison.png',dpi=150);plt.close(fig)
    fig, axes=plt.subplots(3,1,figsize=(10,11))
    for ax,key in zip(axes,('delivery','partial','combined')):
        for method in colors:
            selected=[curves[method,seed,key] for seed in SEEDS]
            grid=np.linspace(max(x[0] for x,_ in selected),min(x[-1] for x,_ in selected),401)
            ys=np.stack([np.interp(grid,x,y) for x,y in selected])
            mean=ys.mean(0);sd=ys.std(0,ddof=1)
            ax.plot(grid/1e6,mean,label=method,color=colors[method])
            ax.fill_between(grid/1e6,mean-sd,mean+sd,color=colors[method],alpha=.15)
        ax.set(xlabel='Environment steps (millions)',ylabel=f'{key} evaluation return');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Standard Cramped Room · mean ± seed SD · partial-only training')
    fig.tight_layout();fig.savefig(out/'combined_comparison.png',dpi=150);plt.close(fig)
    with (out/'auc_comparison.csv').open('w',newline='') as file:
        writer=csv.writer(file);writer.writerow(['method','seed','metric','continuation_status','last_eval_step','last_eval_return','normalized_auc']);writer.writerows(rows)


def main():
    from experiment_paths import create_run_directory, resolve_result_path
    from run_comparison import Job, run_pool
    from run_overcooked_comparison import sacred_run, METHODS
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=SOURCE);ap.add_argument('--output',type=Path)
    ap.add_argument('--steps',type=int,default=10_000_000);ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args();source=resolve_result_path(args.source)
    out=args.output or create_run_directory(ROOT/'results/overcooked_extensions',
        f'cramped_room__maca-b0p1+mappo+qmix__reward-norm__{args.steps}steps__4seeds',args.dry_run)
    jobs=build_jobs(source,out,args.steps)
    if args.dry_run:print(json.dumps(jobs,indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/'commands.json'
    if manifest.exists() and json.loads(manifest.read_text())!=jobs:raise ValueError('Resume manifest differs')
    manifest.write_text(json.dumps(jobs,indent=2));print(out,flush=True)
    report(out,jobs)
    for method in METHODS:
        pending=[j for j in jobs if j['method']==method and sacred_run(method,j['label']) is None]
        if pending:run_pool([Job(method,j['seed'],j['command'],args.steps-int(Path(j['checkpoint']).name)) for j in pending],out/'logs'/method,4,on_complete=lambda _:report(out,jobs))
        report(out,jobs)
    print('All 10M continuations complete',flush=True)


if __name__=='__main__':
    if '--train' in sys.argv:
        sys.argv.remove('--train');install_resume_hooks()
        sys.argv[0]=str(ROOT/'src/main.py')
        runpy.run_path(sys.argv[0],run_name='__main__')
    else:main()
