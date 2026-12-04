"""Sight-4 MAPPO/MACA, three fresh MACA pairs, and stock COMA/QMIX on seven tasks.

On limited-sight tasks every centralized critic/mixer (MAPPO, MACA, COMA, QMIX) receives the
true global state (--env-config=gymma_global_state: full-sight observations of all agents), the
usual CTDE convention; actors keep their limited view. Full-sight tasks are unchanged.
"""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import fcntl
import itertools
import json
import os
from pathlib import Path
import random
import shlex
import signal
import subprocess
import sys
import tempfile

import numpy as np
import yaml

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path, settings_for
from run_comparison import ROOT, Job, run_pool, resources, print_resources
from run_lbf_level_experiments import SEEDS
from run_large_lbf_sweep import BETAS, RAMPS, sample_pairs as previous_pairs
from plot_shared_suite import metric_series, write_csv
from summarize_lbf_cf_auc import normalized_auc

DRAW_SEED = 20261102
TASKS = (
    ("15x15_4p_3f_4s", "4s-15x15-4p-3f", 4_000_000, 15, 4, 3, 4),
    ("10x10_3p_3f_2s", "2s-10x10-3p-3f", 3_000_000, 10, 3, 3, 2),
    ("8x8_2p_2f_coop", "8x8-2p-2f-coop", 2_000_000, 8, 2, 2, 8),
    ("10x10_3p_3f", "10x10-3p-3f", 3_000_000, 10, 3, 3, 10),
    ("15x15_4p_3f", "15x15-4p-3f", 3_000_000, 15, 4, 3, 15),
    ("15x15_3p_5f", "15x15-3p-5f", 4_000_000, 15, 3, 5, 15),
    ("20x20_4p_3f", "20x20-4p-3f", 5_000_000, 20, 4, 3, 20),
)
COLORS = ('#2563eb', '#dc2626', '#15803d', '#7c3aed', '#d97706', '#0891b2')


def random_pairs():
    # Sample without replacement; avoid the six pairs already tested on sight-2 10x10.
    grid = [pair for pair in itertools.product(BETAS, RAMPS) if pair not in previous_pairs()]
    return random.Random(DRAW_SEED).sample(grid, 3)


def algorithm_config(algorithm):
    config = {}
    for name in ('default.yaml', 'envs/gymma.yaml', f'algs/{algorithm}.yaml'):
        config.update(yaml.safe_load((ROOT / 'src/config' / name).read_text()))
    return config


def compatible(config, algorithm, stage):
    expected = algorithm_config(algorithm)
    # Match all algorithm options and scientific defaults; ignore operational logging/names.
    keys = set(yaml.safe_load((ROOT / 'src/config/algs' / f'{algorithm}.yaml').read_text()))
    keys.update(('agent', 'mac', 'gamma', 'lr', 'batch_size', 'batch_size_run', 'hidden_dim',
                 'grad_norm_clip', 'optim_alpha', 'optim_eps', 'add_value_last_step'))
    keys.difference_update(('name', 't_max', 'maca'))
    return (all(config.get(k) == expected.get(k) for k in keys)
        and config.get('common_reward') is True and config.get('reward_scalarisation') == 'sum'
        and config.get('env_args') == env_args(stage))


def env_args(stage):
    args = dict(key=stage['environment'], time_limit=50, pretrained_wrapper=None)
    if stage['global_state']:
        args['global_state'] = True
    return args


def find_runs(stage, method, planned=False, minimum_budget=None):
    algorithm = stage['methods'][method]['algorithm']
    names = {j['seed']: settings_for(j)['name'] for j in stage['jobs'] if j['method'] == method}
    found = {}
    directory = ROOT / 'results/sacred' / algorithm / stage['environment']
    for f in sorted(directory.glob('*/config.json'), key=lambda p: int(p.parent.name) if p.parent.name.isdigit() else -1):
        try:
            config = json.loads(f.read_text())
            record = json.loads(f.with_name('run.json').read_text())
        except (ValueError, OSError):
            continue
        seed = config.get('seed')
        if (seed not in SEEDS or record.get('status') != 'COMPLETED'
                or config.get('t_max', 0) < (minimum_budget or stage['budget_steps'])):
            continue
        if planned and config.get('name') != names.get(seed):
            continue
        if not compatible(config, algorithm, stage):
            continue
        if planned and algorithm == 'maca_mappo':
            if any(config.get('maca', {}).get(k) != v for k, v in stage['methods'][method]['maca'].items()):
                continue
        found[str(seed)] = str(f.parent.resolve())
    return found


def stages_for(output, smoke=False, reuse=True):
    stages = []
    for number, (task, native, budget, size, players, food, sight) in enumerate(TASKS, 1):
        methods = {'mappo': dict(algorithm='mappo'), 'coma': dict(algorithm='coma'), 'qmix': dict(algorithm='qmix')}
        if number in (1, 2):
            pairs = [(.05, .35)] if number == 1 else random_pairs()
            for beta, ramp in pairs:
                method = f'maca_cumulative_b{beta:g}_r{ramp:g}'.replace('.', 'p')
                methods[method] = dict(algorithm='maca_mappo', maca=dict(beta=beta, beta_ramp=ramp,
                    score_kind='cumulative_value_mean', return_sign_switch=False,
                    counterfactual_mode='splice', shape_nonperfect=True))
        folder = Path(output) / task
        stage = dict(number=number, task=task, environment=f'lbforaging:Foraging-{native}-v3',
            budget_steps=6000 if smoke else budget, full_budget_steps=budget, smoke=smoke,
            seeds=list(SEEDS), output=str(folder), methods=methods, native_dimensions=[size,size,players,food,sight],
            global_state=sight < size, reused={}, jobs=[])
        # Limited-sight tasks retrain MAPPO: historical runs used joined partial views as state.
        train_methods = list(methods) if stage['global_state'] else [m for m in methods if m != 'mappo']
        for method in train_methods:
            spec = methods[method]
            for seed in SEEDS:
                settings = dict(seed=seed, t_max=stage['budget_steps'], use_cuda=False,
                    common_reward=True, reward_scalarisation='sum', test_nepisode=10 if smoke else 100,
                    test_interval=1000 if smoke else 50000, log_interval=1000 if smoke else 10000,
                    runner_log_interval=1000 if smoke else 10000, learner_log_interval=1000 if smoke else 10000,
                    save_model=not smoke, save_model_interval=100000, label=Path(output).name,
                    name=f'{task}_{method}_{Path(output).name}', local_results_path=str(folder))
                settings.update({'env_args.key': stage['environment'], 'env_args.time_limit': 50})
                settings.update({f'maca.{k}': v for k,v in spec.get('maca', {}).items()})
                command = [sys.executable, '-u', str(ROOT/'src/main.py'),
                           f"--config={spec['algorithm']}",
                           '--env-config=' + ('gymma_global_state' if stage['global_state'] else 'gymma'), 'with']
                command += [f'{k}={v}' for k,v in settings.items()]
                stage['jobs'].append(asdict(Job(method, seed, command, stage['budget_steps'])))
        if reuse:
            for method in methods:
                if method == 'mappo' and not stage['global_state']:
                    stage['reused'][method] = find_runs(stage, method, minimum_budget=budget)
                    if set(stage['reused'][method]) != {str(s) for s in SEEDS}:
                        raise ValueError(f'Missing four matching historical MAPPO seeds: {task}')
                elif method in ('coma', 'qmix') and not smoke:
                    stage['reused'][method] = find_runs(stage, method)
        stages.append(stage)
    return stages


def preflight(stages):
    sys.path.insert(0, str(ROOT/'src'))
    from envs.gymma import GymmaWrapper
    from maca.config import MACAConfig
    from modules.maca_adapter import state_from_board
    from maca.credit_pipelines import observations_from_state
    for stage in stages:
        for method, paths in stage['reused'].items():
            for seed, path in paths.items():
                source = resolve_result_path(path)
                config = json.loads((source/'config.json').read_text())
                record = json.loads((source/'run.json').read_text())
                minimum = stage['full_budget_steps'] if method == 'mappo' else stage['budget_steps']
                if (record.get('status') != 'COMPLETED' or config.get('seed') != int(seed)
                        or config.get('t_max',0) < minimum
                        or not compatible(config,stage['methods'][method]['algorithm'],stage)):
                    raise ValueError(f'Invalid pinned historical source: {source}')
        env = GymmaWrapper(stage['environment'], 50, None, SEEDS[0], True, 'sum', global_state=stage['global_state'])
        try:
            observations, _ = env.reset(seed=SEEDS[0])
            native = env._env.unwrapped
            import gymnasium as gym
            actual = [native.rows, native.cols, native.n_agents,
                gym.spec(stage['environment'].split(':')[-1]).kwargs['max_num_food'], native.sight]
            if (actual != stage['native_dimensions'] or native._max_episode_steps != 50
                    or native.force_coop != ('-coop-' in stage['environment'])):
                raise ValueError(f'Unexpected task rules for {stage["task"]}: {actual}')
            config = MACAConfig.from_env_name(stage['environment'])
            board_state = state_from_board(env.get_maca_board(), observations, config)
            if stage['global_state'] and not np.array_equal(
                    env.get_state(), np.concatenate(observations_from_state(board_state, config))):
                raise ValueError(f'Global critic state does not match the board for {stage["task"]}')
        finally:
            env.close()


def export_comparison(stage, cohorts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = Path(stage['output'])/'plots'
    folder.mkdir(exist_ok=True)
    data = {(method, int(seed)): json.loads((resolve_result_path(path)/'metrics.json').read_text())
            for method, seeds in cohorts.items() for seed,path in seeds.items()}
    labels = {m: ('Vanilla MAPPO' if m=='mappo' else m.upper() if m in ('coma','qmix') else
        f"Cumulative + mean V · β={v['maca']['beta']:g} · ramp={v['maca']['beta_ramp']:g}")
        for m,v in stage['methods'].items()}
    fig, axes = plt.subplots(1,2,figsize=(15,6))
    seed_fig, seed_axes = plt.subplots(2,4,figsize=(20,9),squeeze=False)
    rows, individual = [], []
    for row, metric in enumerate(('test_return_mean','return_mean')):
        series = {key: metric_series(metrics,metric) for key,metrics in data.items()}
        start = max(x[0] for x,y in series.values())
        stop = min(stage['budget_steps'],min(x[-1] for x,y in series.values()))
        if stop<=start: raise ValueError('No common observed support')
        grid = np.linspace(start,stop,401)
        baseline = np.array([normalized_auc(*series['mappo',s],start,stop) for s in SEEDS])
        for index,method in enumerate(cohorts):
            values = np.stack([np.interp(grid,*series[method,s]) for s in SEEDS])
            mean,sd = values.mean(0),values.std(0,ddof=1)
            color = COLORS[index]
            axes[row].plot(grid/1e6,mean,label=labels[method],color=color)
            axes[row].fill_between(grid/1e6,mean-sd,mean+sd,alpha=.15,color=color)
            auc = np.array([normalized_auc(*series[method,s],start,stop) for s in SEEDS])
            delta = auc-baseline
            rows.append(dict(task=stage['task'],method=method,metric=metric,start=start,stop=stop,
                mean_auc=float(auc.mean()),sample_sd=float(auc.std(ddof=1)),
                mean_delta_vs_vanilla=float(delta.mean()),seeds_below_vanilla=int((delta<0).sum())))
            for col,seed in enumerate(SEEDS):
                x,y=series[method,seed];keep=x<=stage['budget_steps']
                seed_axes[row,col].plot(x[keep]/1e6,y[keep],color=color,label=labels[method])
                seed_axes[row,col].set_title(f'{metric} · seed {seed}')
                individual.append(dict(task=stage['task'],method=method,metric=metric,seed=seed,
                    auc=float(auc[col]),delta_vs_vanilla=float(delta[col])))
            axes[row].set_title(metric)
    for ax in [*axes,*seed_axes.flat]:
        ax.set(xlabel='Environment steps (millions)',ylabel='Raw team return',xlim=(0,stage['budget_steps']/1e6))
        ax.grid(alpha=.2)
    for current in (fig,seed_fig):
        handles, texts = axes[0].get_legend_handles_labels()
        current.suptitle(stage['task']+' · Original logged curves, no smoothing')
        current.legend(handles,texts,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,fontsize=9)
        current.tight_layout(rect=(0,0,1,.82))
    for name,current in (('comparison',fig),('comparison_per_seed',seed_fig)):
        for extension in ('png','pdf'):current.savefig(folder/f'{name}.{extension}',dpi=160)
        plt.close(current)
    write_csv(folder/'auc_summary.csv',rows)
    write_csv(folder/'auc_per_seed.csv',individual)
    return rows,individual


def run_stages(stages, output, parallel=8):
    output=Path(output)
    def status(state,**extra):
        temporary=output/'campaign_status.tmp'
        temporary.write_text(json.dumps(dict(status=state,**extra),indent=2)+'\n')
        temporary.replace(output/'campaign_status.json')
    try:
        pending=[]
        for stage in stages:
            Path(stage['output']).mkdir(parents=True,exist_ok=True)
            for method in stage['methods']:
                done = {**stage['reused'].get(method,{}), **find_runs(stage,method,planned=True)}
                pending.extend(replace(Job(**j),method=f"{stage['task']}__{method}")
                    for j in stage['jobs'] if j['method']==method and str(j['seed']) not in done)
        status('running',phase='training',pending_jobs=len(pending),max_parallel=parallel)
        if pending:run_pool(pending,output,parallel)
        status('running',phase='analysis',pending_jobs=0)
        rows,individual=[],[]
        for stage in stages:
            cohorts={}
            for method in stage['methods']:
                cohorts[method]={**stage['reused'].get(method,{}), **find_runs(stage,method,planned=True)}
                if set(cohorts[method])!={str(s) for s in SEEDS}:raise ValueError(f'Incomplete {stage["task"]}/{method}')
            sources=dict(stage=stage,cohorts=cohorts)
            (Path(stage['output'])/'comparison_sources.json').write_text(json.dumps(sources,indent=2)+'\n')
            a,b=export_comparison(stage,cohorts);rows+=a;individual+=b
        write_csv(output/'auc_summary.csv',rows);write_csv(output/'auc_per_seed.csv',individual)
        text=['Normalized exact AUC on common observed support per task/metric; four seeds; sample SD.',
              'No smoothing/extrapolation. Below vanilla counts strict paired AUC differences < 0.','']
        text += [f"{r['task']} | {r['metric']} | {r['method']}: {r['mean_auc']:.6f} +/- {r['sample_sd']:.6f}; "
                 f"delta={r['mean_delta_vs_vanilla']:+.6f}; below vanilla={r['seeds_below_vanilla']}/4; "
                 f"window={r['start']:g}..{r['stop']:g}" for r in rows]
        (output/'auc_comparisons.txt').write_text('\n'.join(text)+'\n')
        status('completed',phase='completed',pending_jobs=0)
    except BaseException as error:
        status('cancelled' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--tmux',action='store_true')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--max-parallel',type=int,default=8)
    args=parser.parse_args(argv)
    if args.max_parallel<1 or args.dry_run and (args.tmux or args.resume):parser.error('Use positive concurrency; dry-run separately')
    parent=ROOT/'results/partial_and_baselines'
    if args.resume:
        output=resolve_result_path(args.resume)
        stages=json.loads((output/'experiment_plan.json').read_text())
        expected=stages_for(output,stages[0]['smoke'],reuse=False)
        keys=('task','environment','budget_steps','seeds','methods','jobs')
        if [[s[k] for k in keys] for s in stages]!=[[s[k] for k in keys] for s in expected]:parser.error('Resume a matching original campaign plan')
        if args.smoke and not stages[0]['smoke']:parser.error('Cannot resume full budget with --smoke')
    if args.tmux:
        parent.mkdir(parents=True,exist_ok=True)
        session='epymarl-maca'
        if subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode:
            subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT)],check=True)
        fd,log=tempfile.mkstemp(prefix='launch_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',suffix='.log',dir=parent);os.close(fd)
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--max-parallel',str(args.max_parallel)]
        if args.smoke:command.append('--smoke')
        if args.resume:command+=['--resume',str(output)]
        window=subprocess.check_output(['tmux','new-window','-d','-P','-F','#{window_id}','-t',session+':',
            '-n','partial-coma-qmix','-c',str(ROOT),f'exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1'],text=True).strip()
        print(f'Started {session} {window}; log {log}');return 0
    if not args.resume:
        preview=stages_for(parent/'preview')
        description=describe_jobs([j for s in preview for j in s['jobs']],[s['task'] for s in preview]).replace(
            'multi-method-comparison','mappo+maca-b0p05-random3+coma+qmix__globalstate')
        output=create_run_directory(parent,description,args.dry_run)
        stages=stages_for(output,args.smoke)
    preflight(stages)
    jobs=[j for s in stages for j in s['jobs']]
    reused=sum(len(v) for s in stages for m,v in s['reused'].items() if m in ('coma','qmix'))
    print(f'Output: {output}\n{len(jobs)} planned training jobs; {reused} reused COMA/QMIX seeds; '
          f'{len(jobs)-reused} new jobs; one pool of {args.max_parallel}; seeds {SEEDS}\nRandom pairs: {random_pairs()}',flush=True)
    if args.dry_run:
        for stage in stages:
            print(stage['task'],stage['budget_steps'],'reused:',json.dumps(stage['reused']))
            for job in stage['jobs']:
                if str(job['seed']) not in stage['reused'].get(job['method'],{}):print(shlex.join(job['command']))
        return 0
    with (output/'.campaign.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Campaign is already running')
        if not args.resume:
            (output/'experiment_plan.json').write_text(json.dumps(stages,indent=2)+'\n')
            (output/'commands.json').write_text(json.dumps(jobs,indent=2)+'\n')
            (output/'random_pairs.json').write_text(json.dumps(dict(draw_seed=DRAW_SEED,pairs=random_pairs(),excluded_previous_pairs=previous_pairs()),indent=2)+'\n')
        print_resources(resources(),args.max_parallel,10)
        previous={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
        def cancel(signum,frame):raise KeyboardInterrupt
        for sig in previous:signal.signal(sig,cancel)
        try:run_stages(stages,output,args.max_parallel)
        except KeyboardInterrupt:return 130
        finally:
            for sig,handler in previous.items():signal.signal(sig,handler)
    print(f'Completed: {output}/auc_comparisons.txt');return 0


if __name__=='__main__':raise SystemExit(main())
