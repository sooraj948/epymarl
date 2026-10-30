"""Scientific semantics and operational coverage for the CF/score campaign."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lbf_cf_experiments as campaign
from experiment_paths import settings_for
from modules.maca_adapter import EPyMARLScorer
from maca.config import MACAConfig
from maca.credit_pipelines import mean_gae_advantage_score, observations_from_state
from maca.true_counterfactual import true_counterfactual_scores
from test_maca_integration import arguments, rollout_batch, learner, rng_snapshot, assert_rng_equal


def test_campaign_matrix_and_budgets(tmp_path):
    stages = campaign.stages_for(tmp_path)
    assert len(stages) == 7
    assert [s['number'] for s in stages] == [1,2,3,5,6,4,7]
    assert sum(len(s['jobs']) for s in stages) == 28
    assert sum(j['budget_steps'] for s in stages for j in s['jobs']) == 84_000_000
    assert [s['task'] for s in stages[:3]] == ['15x15_3p_5f','15x15_4p_3f','10x10_3p_3f']
    for stage, spec in zip(stages, campaign.SPECS):
        assert {j['seed'] for j in stage['jobs']} == set(campaign.SEEDS)
        for job in stage['jobs']:
            settings = settings_for(job)
            assert settings['t_max'] == '3000000'
            assert float(settings['maca.beta']) == spec[3]
            assert settings['maca.counterfactual_mode'] == spec[4]
            assert settings['maca.score_kind'] == spec[5]
            assert settings['maca.shape_nonperfect'] == settings['maca.return_sign_switch'] == str(spec[6])
            assert settings['save_model'] == 'True'
    assert [s['number'] for s in campaign.stages_for(tmp_path,[4,7])] == [4,7]


@pytest.mark.parametrize('kind', ['negative_mean_gae', 'mean_value'])
def test_score_sign_uses_each_trajectory_raw_return(kind):
    c = MACAConfig(gamma=.5, ppo_gae_lambda=.8, negate_mean_advantage_score=True,
                   gae_advantage_score=True, score_kind=kind, return_sign_switch=True)
    scorer = EPyMARLScorer(None,c)
    scorer.values = lambda states: np.array([2.,4.])
    scorer.set_reward_normalization(10., .5)
    for rewards, sign in [([0.,0.],-1),([0.,.3],1),([0.,1.],1)]:
        base = (3. if kind=='mean_value' else mean_gae_advantage_score(
            [2.,4.], (np.asarray(rewards)-10.)/.5, .5,.8))
        assert scorer.trajectory_score([{},{}], rewards) == pytest.approx(sign*base)
    c.return_sign_switch=False
    if kind == 'negative_mean_gae':
        assert scorer.trajectory_score([{},{}],[0.,.3]) == scorer.advantage_score([{},{}],[0.,.3])
    else:
        assert scorer.trajectory_score([{},{}],[0.,0.]) == 3.


def test_true_cf_reconstructs_board_runs_full_horizon_and_leaves_policy_untouched(tmp_path):
    args=arguments(tmp_path,shared=True)
    batch=rollout_batch(args)
    model=learner(args,batch)
    c=model.adapter.config
    from modules.maca_adapter import state_from_observations
    initial=state_from_observations(batch['obs'][0,0].numpy(),c)
    model.mac.init_hidden(2)
    hidden=model.mac.hidden_states
    params=[p.clone() for p in model.mac.parameters()]
    seen=[]
    def score(states,rewards):
        np.testing.assert_array_equal(observations_from_state(states[0],c), batch['obs'][0,0].numpy())
        assert len(states)==len(rewards)==4
        assert [s['step'] for s in states] == [0,1,2,3]
        seen.append(states)
        return float(np.mean(model.adapter.pipeline.frozen.values(states)))
    before=rng_snapshot()
    a=true_counterfactual_scores(c,initial,model.mac,np.random.default_rng(51),score)
    assert_rng_equal(before,rng_snapshot())
    b=true_counterfactual_scores(c,initial,model.mac,np.random.default_rng(51),score)
    np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])
    assert np.asarray(a[0]).shape==(2,3) and a[2]==24
    assert model.mac.hidden_states is hidden
    for old,new in zip(params,model.mac.parameters()):
        torch.testing.assert_close(old,new);assert new.grad is None
    # Native trajectories actually change after random ego interventions.
    assert any(s['players'] != seen[0][1]['players'] for group in seen for s in group[1:])


@pytest.mark.parametrize('kind,switch', [('negative_mean_gae',False),('negative_mean_gae',True),('mean_value',True),('initial_td_mean',False),('cumulative_value_mean',False)])
def test_true_cf_train_checkpoint_and_rng_roundtrip(tmp_path,kind,switch):
    args=arguments(tmp_path,shared=True,token='true')
    args.maca.update(counterfactual_mode='true',score_kind=kind,return_sign_switch=switch,
                     shape_nonperfect=switch)
    batch=rollout_batch(args)
    before=rng_snapshot()
    model=learner(args,batch)
    # Construction includes model initialization, so isolate preparation itself.
    before=rng_snapshot()
    result=model.adapter.prepare(batch,8)
    assert_rng_equal(before,rng_snapshot())
    assert torch.isfinite(result).all()
    assert model.adapter.pipeline.reducer is None and model.adapter.pipeline.random_bank is None
    assert not list(model.adapter.output.glob('random_donors.json'))
    for row in model.adapter.last_ledgers:
        assert row['scored'] and row['actual_samples']==3 and not row['mixer_used']
        assert np.asarray(row['cf_scores']).shape==(2,3)
        np.testing.assert_allclose(row['raw_credit'], row['target']-np.mean(row['cf_scores'],axis=1))
    model.train(batch,8,0)  # No interference with the live actor's backward graph.
    checkpoint=tmp_path/'checkpoint';checkpoint.mkdir();model.save_models(checkpoint)
    restored=learner(args,batch);restored.load_models(checkpoint)
    expected=model.adapter.prepare(batch,16);actual=restored.adapter.prepare(batch,16)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    assert restored.adapter.last_ledgers==model.adapter.last_ledgers
    manifest=json.loads((model.adapter.output/'manifest.json').read_text())
    assert manifest['true_cf']['rollouts_per_agent']==3 and not manifest['true_cf']['mixer']


def test_campaign_resume_and_plots_include_prior_same_task_variants(tmp_path,monkeypatch):
    stages=campaign.stages_for(tmp_path,[2,4,5],smoke=True)
    finished=set();plotted=[];trained=[]
    def discover(stage,maca,required=True):
        if stage['number'] in finished:return {s:f"{stage['number']}-{s}" for s in campaign.SEEDS}
        assert not required;return {}
    def pool(jobs,folder,parallel):
        assert len(jobs)==4
        number=next(s['number'] for s in stages if Path(s['output'])==folder)
        trained.append(number);finished.add(number)
    monkeypatch.setattr(campaign,'new_runs',discover)
    monkeypatch.setattr(campaign,'run_pool',pool)
    monkeypatch.setattr(campaign,'existing_baseline',lambda stage:{s:f'vanilla-{s}' for s in campaign.SEEDS})
    monkeypatch.setattr(campaign,'plot_experiment',lambda stage,cohorts,folder:plotted.append(list(cohorts)))
    campaign.run_stages(stages,tmp_path,4)
    assert trained==[2,5,4]
    assert plotted[-1]==['mappo','splice_b0p075','splice_signed_gae_b0p1','true_gae_b0p1']
    trained.clear();campaign.run_stages(stages,tmp_path,4);assert not trained
    assert json.loads((tmp_path/'campaign_status.json').read_text())['status']=='completed'


def test_true_cf_teammates_follow_reactive_policy_not_recorded_actions(tmp_path, monkeypatch):
    import gymnasium as gym
    import maca.true_counterfactual as native
    args=arguments(tmp_path,shared=True)
    batch=rollout_batch(args)
    model=learner(args,batch)
    c=model.adapter.config
    from modules.maca_adapter import state_from_observations
    initial=state_from_observations(batch['obs'][0,0].numpy(),c)
    observed=[]
    class ReactiveActor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor=torch.nn.Parameter(torch.zeros(1))
        def init_hidden(self):return torch.zeros(1,3)
        def forward(self,inputs,hidden):
            # Move north/south based on current observer position, not t or a recording.
            actions=torch.where(inputs[:,3*c.n_food].long()%2==0,1,2)
            logits=torch.full((c.n_agents,6),-1e9)
            logits[torch.arange(c.n_agents),actions]=0
            observed.append(actions.tolist())
            return logits,hidden+1
    model.mac.agent=ReactiveActor()
    real_make=gym.make
    chosen=[]
    def make(*a,**kw):
        env=real_make(*a,**kw)
        step=env.step
        def record(actions):
            chosen.append(list(actions))
            return step(actions)
        env.step=record
        return env
    monkeypatch.setattr(native.gym,'make',make)
    native.true_counterfactual_scores(c,initial,model.mac,np.random.default_rng(2),lambda s,r:0.)
    assert len(chosen)==24
    for i,(expected,actual) in enumerate(zip(observed,chosen)):
        ego=i//12
        teammate=1-ego
        assert actual[teammate]==expected[teammate]
    assert any(actual[i//12]!=expected[i//12] for i,(expected,actual) in enumerate(zip(observed,chosen)))
    assert len({tuple(x) for x in observed})>1
