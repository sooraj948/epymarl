"""Six unused cumulative-V pairs per task; full sight first, partial sight second."""
import argparse
import copy
import fcntl
import itertools
import json
from pathlib import Path
import random
import signal
import sys

from experiment_paths import create_run_directory, describe_jobs
from run_comparison import ROOT, Job, run_pool
import run_partial_and_baselines as base


def build(output):
    templates=base.stages_for(output,reuse=False)
    order=[templates[i] for i in (4,5,6,0,1)]
    stages=[]
    rng=random.Random(20261104)
    for stage in order:
        used=set(base.previous_pairs())
        for f in (ROOT/'results/sacred/maca_mappo'/stage['environment']).glob('*/config.json'):
            try:
                config=json.loads(f.read_text());m=config.get('maca',{})
                used.add((m.get('beta'),m.get('beta_ramp',.35)))
            except (ValueError,OSError):pass
        available=[p for p in itertools.product(base.BETAS,base.RAMPS) if p not in used]
        if len(available)<6:raise ValueError(f"Fewer than six unused pairs: {stage['task']}")
        pairs=rng.sample(available,6)
        prototype=next(j for j in stage['jobs'] if j['method']=='coma')
        stage['methods']={'mappo':dict(algorithm='mappo')}
        stage['jobs']=[];stage['reused']={};stage['pairs']=pairs
        baseline=base.find_runs(stage,'mappo',minimum_budget=stage['budget_steps'])
        if len(baseline)!=4:raise ValueError(f"Missing compatible vanilla: {stage['task']}")
        stage['reused']['mappo']=baseline
        for beta,ramp in pairs:
            method=f'maca_cumulative_b{beta:g}_r{ramp:g}'.replace('.','p')
            config=dict(beta=beta,beta_ramp=ramp,score_kind='cumulative_value_mean',
                return_sign_switch=False,counterfactual_mode='splice',shape_nonperfect=True)
            stage['methods'][method]=dict(algorithm='maca_mappo',maca=config)
            for seed in base.SEEDS:
                settings=dict(a.split('=',1) for a in prototype['command'] if '=' in a and not a.startswith('--'))
                settings.update(seed=seed,name=f"{stage['task']}_{method}_{Path(output).name}")
                settings.update({f'maca.{k}':v for k,v in config.items()})
                command=[sys.executable,'-u',str(ROOT/'src/main.py'),'--config=maca_mappo',
                    '--env-config='+('gymma_global_state' if stage['global_state'] else 'gymma'),'with']
                command += [f'{k}={v}' for k,v in settings.items()]
                stage['jobs'].append(dict(method=method,seed=seed,command=command,budget_steps=stage['budget_steps']))
        stages.append(stage)
    return stages


def run(stages,output,parallel):
    def status(**values):
        temporary=output/'campaign_status.tmp';temporary.write_text(json.dumps(values,indent=2)+'\n')
        temporary.replace(output/'campaign_status.json')
    try:
        for phase,members in [('full_sight',stages[:3]),('partial_sight',stages[3:])]:
            exported=set()
            def export_ready(job=None):
                for stage in members:
                    for method in stage['methods']:
                        key=(stage['task'],method)
                        if method=='mappo' or key in exported:continue
                        found=base.find_runs(stage,method,planned=True)
                        if len(found)!=4:continue
                        selected=copy.deepcopy(stage)
                        selected['methods']={m:stage['methods'][m] for m in ('mappo',method)}
                        folder=Path(stage['output'])/method;folder.mkdir(parents=True,exist_ok=True)
                        selected['output']=str(folder)
                        cohorts={'mappo':stage['reused']['mappo'],method:found}
                        (folder/'comparison_sources.json').write_text(json.dumps(dict(stage=selected,cohorts=cohorts),indent=2)+'\n')
                        rows,_=base.export_comparison(selected,cohorts)
                        (folder/'auc_comparisons.txt').write_text('\n'.join(
                            f"{r['metric']} {r['method']}: {r['mean_auc']:.6f} +/- {r['sample_sd']:.6f}; delta={r['mean_delta_vs_vanilla']:+.6f}; window={r['start']}..{r['stop']}" for r in rows)+'\n')
                        exported.add(key)
            pending=[]
            for stage in members:
                Path(stage['output']).mkdir(parents=True,exist_ok=True)
                for method in stage['methods']:
                    if method=='mappo':continue
                    done=base.find_runs(stage,method,planned=True)
                    pending += [Job(f"{stage['task']}__{method}",j['seed'],j['command'],j['budget_steps'])
                        for j in stage['jobs'] if j['method']==method and str(j['seed']) not in done]
            export_ready()
            status(status='running',phase=phase,pending_jobs=len(pending),max_parallel=parallel)
            if pending:run_pool(pending,output,parallel,on_complete=export_ready)
            export_ready()
            if len(exported)!=len(members)*6:raise RuntimeError('Missing completed variant analyses')
        status(status='completed',phase='completed')
    except BaseException as error:
        status(status='cancelled' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error));raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--resume',type=Path)
    p.add_argument('--max-parallel',type=int,default=8)
    a=p.parse_args()
    if a.max_parallel<1:p.error('Concurrency must be positive')
    if a.resume:
        output=a.resume.resolve();stages=json.loads((output/'experiment_plan.json').read_text())
    else:
        parent=ROOT/'results/fresh_beta_ramp'
        preview=build(parent/'preview')
        description=describe_jobs([j for s in preview for j in s['jobs']],[s['task'] for s in preview]).replace('multi-method-comparison','maca-six-unused-beta-ramp')
        output=create_run_directory(parent,description,a.dry_run);stages=build(output)
    base.preflight(stages)
    print(f'Output: {output}\n120 MACA jobs, four matched seeds, at most {a.max_parallel} trainers; full sight then partial sight.',flush=True)
    for s in stages:print(s['task'],s['budget_steps'],s['pairs'],flush=True)
    if a.dry_run:return
    with (output/'.campaign.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (output/'experiment_plan.json').write_text(json.dumps(stages,indent=2)+'\n')
        (output/'commands.json').write_text(json.dumps([j for s in stages for j in s['jobs']],indent=2)+'\n')
        def cancel(signum,frame):raise KeyboardInterrupt
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,cancel)
        run(stages,output,a.max_parallel)

if __name__=='__main__':main()
