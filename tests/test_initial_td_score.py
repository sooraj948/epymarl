"""Initial-state inclusion, terminal masking and launch settings for TD scoring."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_paths import settings_for
import run_15x15_initial_td as launch
from maca.credit_pipelines import initial_td_mean_score
from modules.maca_adapter import EPyMARLScorer
from test_maca_integration import arguments, rollout_batch, learner


def test_initial_value_current_reward_and_zero_terminal_are_all_included():
    # Initial 8, first transition target 1 + .5*2, final transition target 3.
    assert initial_td_mean_score([8., 2.], [1., 3.], .5) == pytest.approx(13 / 3)
    # A one-transition episode includes its terminal reward and initial value.
    assert initial_td_mean_score([8.], [4.], .99) == 6.
    # Explicit recording-cutoff bootstrap is supported by the numerical helper.
    assert initial_td_mean_score([8., 2.], [1., 3.], .5, final_value=4.) == 5.


@pytest.mark.parametrize("values,rewards,gamma", [([], [], .99), ([1.], [1., 2.], .99),
    ([[1.]], [1.], .99), ([np.nan], [1.], .99), ([1.], [np.inf], .99), ([1.], [1.], 1.1)])
def test_invalid_episode_score_inputs_are_rejected(values, rewards, gamma):
    with pytest.raises(ValueError, match="Initial TD mean"):
        initial_td_mean_score(values, rewards, gamma)


def test_scorer_normalizes_rewards_and_never_queries_a_terminal_value():
    config = SimpleNamespace(score_kind="initial_td_mean", return_sign_switch=False, gamma=.5)
    scorer = EPyMARLScorer(None, config)
    seen = []
    def values(states):
        seen.append(states)
        return np.array([8., 2.])
    scorer.values = values
    scorer.set_reward_normalization(1., 2.)
    states = ["initial", "next_pre_action"]
    # Scaled rewards are 0 and 2: (8 + (0 + .5*2) + 2)/3.
    assert scorer.trajectory_score(states, [1., 5.]) == pytest.approx(11 / 3)
    assert seen == [states]


def test_actual_episode_ledger_matches_live_critic_equation_and_reward_units(tmp_path):
    args = arguments(tmp_path, shared=True)
    args.maca.update(score_kind="initial_td_mean", shape_nonperfect=True)
    batch = rollout_batch(args)
    batch["reward"][0, 1, 0] = .25
    batch["reward"][1, 3, 0] = .75
    model = learner(args, batch)
    with torch.no_grad():
        values = model.critic(batch)[:, :, :, 0].mean(-1).numpy()
    model.adapter.pipeline.frozen.set_reward_normalization(.1, .2)
    model.adapter.prepare(batch, 8)
    for b, length in enumerate((2, 4)):
        rewards = (batch["reward"][b, :length, 0].numpy() - .1) / .2
        expected = (values[b, 0] + rewards.sum()
                    + args.gamma * values[b, 1:length].sum()) / (length + 1)
        row = model.adapter.last_ledgers[b]
        assert row["target"] == pytest.approx(expected, abs=1e-6)
        assert row["score_type"] == "initial_td_mean" and row["eligible"]


def test_launcher_has_requested_task_budget_score_and_no_vanilla_jobs(tmp_path):
    stage = launch.make_stage(tmp_path)
    assert stage["environment"] == "lbforaging:Foraging-15x15-4p-3f-v3"
    assert stage["budget_steps"] == 3_000_000
    assert {j["seed"] for j in stage["jobs"]} == {1587, 2398, 2875, 3370}
    assert len(stage["jobs"]) == 4 and stage["baseline_suite"]
    for job in stage["jobs"]:
        settings = settings_for(job)
        assert "--config=maca_mappo" in job["command"]
        assert settings["t_max"] == "3000000" and job["budget_steps"] == 3_000_000
        assert settings["maca.beta"] == "0.075"
        assert settings["maca.score_kind"] == "initial_td_mean"
        assert settings["maca.counterfactual_mode"] == "splice"
        assert settings["maca.shape_nonperfect"] == "True"
        assert settings["maca.return_sign_switch"] == "False"


def test_completed_resume_only_plots_and_reuses_vanilla(tmp_path, monkeypatch):
    stage = launch.make_stage(tmp_path)
    vanilla = {seed: f"vanilla-{seed}" for seed in stage["seeds"]}
    fitted = {seed: f"maca-{seed}" for seed in stage["seeds"]}
    plotted = []
    monkeypatch.setattr(launch.campaign, "existing_baseline", lambda s: vanilla)
    monkeypatch.setattr(launch.campaign, "new_runs", lambda *a, **k: fitted)
    monkeypatch.setattr(launch.campaign, "reference_runs", lambda s: {})
    def unexpected_training(*a, **k):
        raise AssertionError("Completed jobs must not be retrained")
    monkeypatch.setattr(launch.campaign, "run_pool", unexpected_training)
    monkeypatch.setattr(launch.campaign, "plot_experiment", lambda s, c, o: plotted.append(c))
    launch.campaign.run_stages([stage], tmp_path, 4)
    assert plotted == [{"mappo": vanilla, stage["method"]: fitted}]
    source = json.loads((tmp_path / "comparison_sources.json").read_text())
    assert source["limit"] == 3_000_000
