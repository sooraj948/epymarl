import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("calibrate", ROOT / "scripts/calibrate_intrinsic_score.py")
calibrate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibrate)


def record(**kw):
    base = {"episode": 0, "scored": True, "effective_weight": 0.04, "episode_length": 4,
            "reward_std": 0.5, "running_scale": 2.0, "normalized_credit": [0.25, -0.5], "factual_score": 3.0}
    return {**base, **kw}


def test_increments_apply_ramp_length_std_scale_and_clip():
    cf, direct, length = calibrate.episode_increments(record(), beta=0.08, clip_limit=1.0, standardised=True)
    factor = 0.5 / (4 * 0.5)
    assert length == 4
    assert np.allclose(cf, factor * np.array([0.25, -0.5]))
    assert np.allclose(direct, factor * np.ones(2))  # 3/2 clipped to 1, broadcast to every agent
    _, direct, _ = calibrate.episode_increments(record(), beta=0.08, clip_limit=None, standardised=True)
    assert np.allclose(direct, factor * 1.5 * np.ones(2))  # training convention: CF path never clips
    _, direct, _ = calibrate.episode_increments(record(factual_score=-1.0), 0.08, 1.0, standardised=False)
    assert np.allclose(direct, 0.5 / 4 * -0.5)  # sigma=1 without reward normalization


def test_invalid_records_fail():
    with pytest.raises(ValueError):
        calibrate.episode_increments(record(reward_std=0.0), 0.08, 1.0, True)
