"""Regression checks for Gymnasium reset and time-limit bootstrapping."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_smaclite_reset_masks_and_truncation():
    pytest.importorskip('smaclite')
    from envs.smaclite_wrapper import SMACliteWrapper
    env = SMACliteWrapper(map_name='2s3z', seed=1, time_limit=1, use_cpp_rvo2=False)
    try:
        obs, info = env.reset(seed=1)
        assert len(obs) == env.n_agents == 5
        assert isinstance(info, dict)
        assert np.shape(env.get_state()) == (env.get_state_size(),)
        masks = np.array(env.get_avail_actions())
        assert masks.shape == (5, env.get_total_actions())
        actions = [np.flatnonzero(mask)[0] for mask in masks]
        _, reward, terminated, truncated, info = env.step(actions)
        assert np.isfinite(reward)
        assert truncated and not terminated
        assert info['episode_limit'] is True
    finally:
        env.close()


def test_completed_reuse_requires_completed_status(tmp_path, monkeypatch):
    import json
    import run_smac_baselines as suite
    monkeypatch.setattr(suite, 'ROOT', tmp_path)
    run = tmp_path / 'results/sacred/qmix/2s3z/1'
    run.mkdir(parents=True)
    (run / 'config.json').write_text(json.dumps({'label': 'smac_baseline_abc'}))
    job = dict(method='qmix', map='2s3z', key='abc')
    for status, expected in [('FAILED', None), ('COMPLETED', run)]:
        (run / 'run.json').write_text(json.dumps({'status': status}))
        assert suite.completed(job) == expected
    job['config'] = {'seed': 2}
    assert suite.completed(job) is None
