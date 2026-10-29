"""Prevent accidental vanilla retraining in the signed-V follow-up."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_10x10_signed_v as launch
from experiment_paths import settings_for


def test_no_vanilla_jobs_and_correct_comparison_budget(tmp_path):
    stage=launch.make_stage(tmp_path)
    assert len(stage['jobs'])==4
    assert {j['seed'] for j in stage['jobs']}=={1587,2398,2875,3370}
    for job in stage['jobs']:
        s=settings_for(job)
        assert '--config=maca_mappo' in job['command']
        assert s['t_max']=='2000000' and s['maca.beta']=='0.07'
        assert s['maca.score_kind']=='mean_value'
        assert s['maca.return_sign_switch']==s['maca.shape_nonperfect']=='True'
        assert s['maca.counterfactual_mode']=='splice'
    assert stage['budget_steps']==2_000_000


def test_resume_reuses_done_maca_and_all_vanilla(tmp_path,monkeypatch):
    stage=launch.make_stage(tmp_path)
    seeds=[1587,2398,2875,3370]
    vanilla={s:f'vanilla-{s}' for s in seeds};maca={s:f'maca-{s}' for s in seeds}
    plotted=[]
    monkeypatch.setattr(launch,'existing_baseline',lambda s:vanilla)
    monkeypatch.setattr(launch,'new_runs',lambda *a,**k:maca)
    monkeypatch.setattr(launch,'run_pool',lambda *a,**k:(_ for _ in ()).throw(AssertionError('No reruns allowed')))
    monkeypatch.setattr(launch,'plot_experiment',lambda s,c,o:plotted.append(c))
    launch.run(stage,tmp_path,4)
    assert plotted==[{'mappo':vanilla,stage['method']:maca}]
    source=json.loads((tmp_path/'comparison_sources.json').read_text())
    assert source['limit']==2_000_000
    assert json.loads((tmp_path/'campaign_status.json').read_text())['status']=='completed'
