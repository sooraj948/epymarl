"""New partial task, nonrepeating baseline reuse and global four-seed campaign."""
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_partial_and_baselines as sweep
from experiment_paths import settings_for
from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers import REGISTRY as controllers
from learners import REGISTRY as learners
from utils.logging import Logger


def test_requested_matrix_stock_parameters_and_three_fresh_pairs(tmp_path):
    stages=sweep.stages_for(tmp_path,reuse=False)
    assert len(stages)==7
    assert sum(len(s['jobs']) for s in stages)==80
    assert [s['budget_steps'] for s in stages]==[4000000,3000000,2000000,3000000,3000000,4000000,5000000]
    assert len(set(sweep.random_pairs()))==3
    assert not set(sweep.random_pairs()) & set(sweep.previous_pairs())
    for beta,ramp in sweep.random_pairs():assert beta in sweep.BETAS and ramp in sweep.RAMPS
    assert stages[0]['environment']=='lbforaging:Foraging-4s-15x15-4p-3f-v3'
    for stage in stages:
        assert 'coma' in stage['methods'] and 'qmix' in stage['methods']
        for method in set(j['method'] for j in stage['jobs']):
            assert {j['seed'] for j in stage['jobs'] if j['method']==method}==set(sweep.SEEDS)
        for job in stage['jobs']:
            settings=settings_for(job)
            if job['method'].startswith('maca'):
                assert settings['maca.score_kind']=='cumulative_value_mean'
                assert settings['maca.return_sign_switch']=='False'
                assert settings['maca.counterfactual_mode']=='splice'
                if stage['number']==1:
                    assert settings['maca.beta']=='0.05' and settings['maca.beta_ramp']=='0.35'
            if job['method'] in ('coma','qmix'):
                assert f"--config={job['method']}" in job['command']
                assert 'lr' not in settings and 'use_rnn' not in settings
    # Limited-sight tasks: all critics/mixers get the true global state, so MAPPO is retrained.
    assert [s['global_state'] for s in stages]==[True,True,False,False,False,False,False]
    for stage in stages:
        for job in stage['jobs']:
            assert ('--env-config=gymma_global_state' in job['command'])==stage['global_state']
    assert {j['seed'] for j in stages[1]['jobs'] if j['method']=='mappo'}==set(sweep.SEEDS)
    assert not any(j['method']=='mappo' for s in stages[2:] for j in s['jobs'])


def test_discovery_reuses_only_completed_compatible_sufficient_seeds(tmp_path,monkeypatch):
    stage=sweep.stages_for(tmp_path/'output',reuse=False)[2]
    original_config=sweep.algorithm_config
    monkeypatch.setattr(sweep,'ROOT',tmp_path)
    monkeypatch.setattr(sweep,'algorithm_config',original_config)
    # compatible() also reads algorithm YAML; use an explicit stand-in to isolate discovery.
    monkeypatch.setattr(sweep,'compatible',lambda c,a,s:c.get('stock') is True)
    for rid,seed,budget,status,stock in [(1,1587,2000000,'COMPLETED',True),
        (2,2398,1000000,'COMPLETED',True),(3,2875,2000000,'RUNNING',True),
        (4,3370,2000000,'COMPLETED',False)]:
        folder=tmp_path/'results/sacred/coma'/stage['environment']/str(rid);folder.mkdir(parents=True)
        (folder/'config.json').write_text(json.dumps(dict(seed=seed,t_max=budget,stock=stock)))
        (folder/'run.json').write_text(json.dumps(dict(status=status)))
    found=sweep.find_runs(stage,'coma')
    assert set(found)=={'1587'}


def test_shared_pool_reuse_and_resume(tmp_path,monkeypatch):
    stages=sweep.stages_for(tmp_path,reuse=False)
    done=set();queued=[];events=[]
    for stage in stages:
        if not stage['global_state']:stage['reused']['mappo']={str(s):f'vanilla-{s}' for s in sweep.SEEDS}
        if stage['number'] in (3,4):stage['reused']['coma']={str(s):f'coma-{s}' for s in sweep.SEEDS}
    def find(stage,method,**kw):
        return {str(s):f'done-{s}' for s in sweep.SEEDS if (stage['task'],method,s) in done}
    def pool(jobs,output,parallel):
        assert parallel==8 and len(jobs)==72
        assert len({(j.method,j.seed) for j in jobs})==72
        queued.append(jobs)
        for job in jobs:
            task,method=job.method.split('__',1);done.add((task,method,job.seed))
        events.append('training')
    monkeypatch.setattr(sweep,'find_runs',find)
    monkeypatch.setattr(sweep,'run_pool',pool)
    monkeypatch.setattr(sweep,'export_comparison',lambda *a:(events.append('plot') or [],[]))
    monkeypatch.setattr(sweep,'write_csv',lambda *a:None)
    sweep.run_stages(stages,tmp_path)
    assert len(queued)==1 and events[0]=='training' and events.count('plot')==7
    assert json.loads((tmp_path/'campaign_status.json').read_text())['status']=='completed'
    sweep.run_stages(stages,tmp_path)
    assert len(queued)==1


def test_preflight_native_partial_task(tmp_path):
    stages=sweep.stages_for(tmp_path,reuse=False)
    sweep.preflight(stages)
    import gymnasium as gym
    original=gym.spec('Foraging-15x15-4p-3f-v3')
    partial=gym.spec('Foraging-4s-15x15-4p-3f-v3')
    assert partial.kwargs==dict(original.kwargs,sight=4)


@pytest.mark.parametrize('algorithm',['coma','qmix'])
@pytest.mark.parametrize('task',['4s-15x15-4p-3f','2s-10x10-3p-3f'])
def test_stock_learner_update_on_native_partial_observations(tmp_path,algorithm,task):
    from envs.gymma import GymmaWrapper
    torch.set_num_threads(1)
    torch.manual_seed(1587)
    env=GymmaWrapper(f'lbforaging:Foraging-{task}-v3',4,None,1587,True,'sum',global_state=True)
    try:
        observations,_=env.reset(seed=1587)
        n,obs_dim=np.asarray(observations).shape
        config=sweep.algorithm_config(algorithm)
        config.update(n_agents=n,n_actions=6,state_shape=n*obs_dim,device='cpu',use_cuda=False)
        args=SimpleNamespace(**config)
        scheme={'state':{'vshape':n*obs_dim},'obs':{'vshape':obs_dim,'group':'agents'},
            'actions':{'vshape':(1,),'group':'agents','dtype':torch.long},
            'avail_actions':{'vshape':(6,),'group':'agents','dtype':torch.int},
            'reward':{'vshape':(1,)},'terminated':{'vshape':(1,),'dtype':torch.uint8}}
        batch=EpisodeBatch(scheme,{'agents':n},2,5,preprocess={'actions':('actions_onehot',[OneHot(6)])})
        for b in range(2):
            obs,_=env.reset(seed=1587+b)
            for t in range(5):
                assert not np.array_equal(env.get_state(),np.concatenate(obs))
                batch.update({'state':[env.get_state()],'obs':[obs],
                    'avail_actions':[np.ones((n,6),dtype=int)]},bs=b,ts=t)
                if t==4:break
                act=[0]*n
                obs,reward,_,_,_=env.step(act)
                batch.update({'actions':torch.tensor(act).reshape(1,n,1),
                    'reward':[(float(np.asarray(reward).sum()),)],'terminated':[(int(t==3),)]},bs=b,ts=t)
        mac=controllers[args.mac](batch.scheme,batch.groups,args)
        model=learners[args.learner](mac,batch.scheme,Logger(logging.getLogger('partial-baseline-test')),args)
        before=[p.detach().clone() for p in mac.parameters()]
        model.train(batch,100,4)
        assert any(not torch.equal(a,b) for a,b in zip(before,mac.parameters()))
        assert all(torch.isfinite(p).all() for p in mac.parameters())
    finally:env.close()


def test_actual_exports_on_partial_comparison(tmp_path):
    stage=sweep.stages_for(tmp_path,reuse=False)[0]
    stage['methods']={k:v for k,v in stage['methods'].items() if k in ('mappo','coma','qmix')}
    stage['budget_steps']=100
    Path(stage['output']).mkdir(parents=True)
    cohorts={m:{} for m in stage['methods']}
    for i,method in enumerate(cohorts):
        for seed in sweep.SEEDS:
            folder=tmp_path/f'{method}-{seed}';folder.mkdir()
            metrics={m:dict(steps=[0,1,99,100],values=[i*.1+x/200 for x in [0,1,99,100]])
                     for m in ('test_return_mean','return_mean')}
            (folder/'metrics.json').write_text(json.dumps(metrics));cohorts[method][str(seed)]=str(folder)
    rows,individual=sweep.export_comparison(stage,cohorts)
    assert len(rows)==6 and len(individual)==24
    assert next(r for r in rows if r['method']=='qmix')['mean_delta_vs_vanilla']==pytest.approx(.2)
    assert (Path(stage['output'])/'plots/comparison_per_seed.png').exists()


def test_dry_run_does_not_create_output(tmp_path,monkeypatch,capsys):
    original=sweep.stages_for
    monkeypatch.setattr(sweep,'stages_for',lambda output,smoke=False:original(output,smoke,reuse=False))
    monkeypatch.setattr(sweep,'preflight',lambda stages:None)
    monkeypatch.setattr(sweep,'ROOT',tmp_path)
    assert sweep.main(['--dry-run'])==0
    assert 'one pool of 8' in capsys.readouterr().out
    assert not (tmp_path/'results').exists()
