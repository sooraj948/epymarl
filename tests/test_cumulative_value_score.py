"""Reward-prefix timing, critic units, real teacher dispatch and run settings."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_paths import settings_for
from maca.credit_pipelines import cumulative_value_mean_score
from modules.maca_adapter import EPyMARLScorer
import run_15x15_cumulative_v as launch
from test_maca_integration import arguments, rollout_batch, learner


def test_collected_progress_persists_after_remaining_value_falls():
    assert cumulative_value_mean_score([1., .5, .5, 0.], [.5, 0., .5, 0.]) == 1.
    # The reward on the current transition is still future at a pre-action state.
    assert cumulative_value_mean_score([2.], [100.]) == 2.
    assert cumulative_value_mean_score([0., 0., 0.], [1., 0., 0.]) == pytest.approx(2 / 3)
    assert cumulative_value_mean_score([0., 0., 0.], [0., 1., 0.]) == pytest.approx(1 / 3)


@pytest.mark.parametrize("values,rewards", [([], []), ([1.], [1., 2.]), ([[1.]], [1.]),
    ([np.nan], [1.]), ([1.], [np.inf])])
def test_bad_input_is_rejected(values, rewards):
    with pytest.raises(ValueError, match="Cumulative value mean"):
        cumulative_value_mean_score(values, rewards)


def test_prefix_rewards_are_in_critic_units_without_extra_discount():
    scorer = EPyMARLScorer(None, SimpleNamespace(score_kind="cumulative_value_mean", return_sign_switch=False))
    scorer.values = lambda states: np.array([5., 2.5, 2.5, 0.])
    scorer.set_reward_normalization(.1, .2)
    assert scorer.trajectory_score([{}] * 4, [.5, 0., .5, 0.]) == pytest.approx(4.25)


def test_actual_episode_targets_match_live_values_and_reward_prefix(tmp_path):
    args = arguments(tmp_path, shared=True)
    args.maca.update(score_kind="cumulative_value_mean", shape_nonperfect=True)
    batch = rollout_batch(args)
    batch["reward"][0, 0, 0] = .25
    batch["reward"][1, 1, 0] = .5
    model = learner(args, batch)
    with torch.no_grad():
        values = model.critic(batch)[:, :, :, 0].mean(-1).numpy()
    model.adapter.pipeline.frozen.set_reward_normalization(.1, .2)
    model.adapter.prepare(batch, 8)
    for b, length in enumerate((2, 4)):
        rewards = (batch["reward"][b, :length, 0].numpy() - .1) / .2
        expected = sum(values[b, t] + sum(rewards[:t]) for t in range(length)) / length
        row = model.adapter.last_ledgers[b]
        assert row["target"] == pytest.approx(expected, abs=1e-6)
        assert row["score_type"] == "cumulative_value_mean" and row["eligible"]


def test_launcher_matches_requested_parameters_and_existing_seed_set(tmp_path):
    stage = launch.make_stage(tmp_path)
    assert stage["environment"] == "lbforaging:Foraging-15x15-4p-3f-v3"
    assert stage["budget_steps"] == 3_000_000
    assert len(stage["jobs"]) == 4 and {j["seed"] for j in stage["jobs"]} == {1587, 2398, 2875, 3370}
    for job in stage["jobs"]:
        cfg = settings_for(job)
        assert "--config=maca_mappo" in job["command"]
        assert cfg["maca.score_kind"] == "cumulative_value_mean"
        assert cfg["maca.beta"] == "0.05" and cfg["maca.beta_ramp"] == "0.35"
        assert cfg["t_max"] == "3000000"
        assert cfg["maca.shape_nonperfect"] == "True" and cfg["maca.return_sign_switch"] == "False"
        assert cfg["maca.counterfactual_mode"] == "splice"
