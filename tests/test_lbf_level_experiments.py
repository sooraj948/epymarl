import json
from pathlib import Path
import sys
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_lbf_level_experiments as campaign
from plot_lbf_experiment import plot_experiment
from maca.credit_pipelines import shaping_eligible
from maca.lbf_registration import ensure_lbf_task


def test_full_matrix_budgets_seeds_and_nonperfect_flag(tmp_path):
    stages = campaign.stages_for(tmp_path)
    assert [len(s["jobs"]) for s in stages] == [8, 4, 4, 8, 4, 4]
    assert [s["budget_steps"] for s in stages] == [4_000_000, 4_000_000, 3_000_000, 3_000_000, 3_000_000, 4_000_000]
    assert sum(j["budget_steps"] for s in stages for j in s["jobs"]) == 112_000_000
    assert stages[0]["environment"] == "lbforaging:Foraging-15x15-3p-5f-v3"
    assert stages[3]["environment"] == "lbforaging:Foraging-8x8-3p-2f-coop-v3"
    assert [bool(s["baseline_suite"]) for s in stages] == [False, True, True, False, True, True]
    assert stages[5]["environment"] == "lbforaging:Foraging-15x15-4p-3f-v3"
    for stage in stages:
        for method in {j["method"] for j in stage["jobs"]}:
            assert {j["seed"] for j in stage["jobs"] if j["method"] == method} == set(campaign.SEEDS)
        for job in stage["jobs"]:
            assert "env_args.time_limit=50" in job["command"]
            assert "test_nepisode=100" in job["command"]
            assert "test_interval=50000" in job["command"]
            if job["method"] != "mappo":
                assert "maca.beta=0.1" in job["command"]
                assert f"maca.shape_nonperfect={stage['number'] in (5, 6)}" in job["command"]
                assert "--config=maca_mappo" in job["command"]
            else:
                assert "--config=mappo" in job["command"]
    subset = campaign.stages_for(tmp_path, [4, 5])
    assert [s["number"] for s in subset] == [4, 5]


@pytest.mark.parametrize("zero,nonperfect", [(3, 5), (2, 6)])
def test_nonperfect_groups_overlay_matching_zero_return_experiment(tmp_path, monkeypatch, zero, nonperfect):
    stages = campaign.stages_for(tmp_path, [zero, nonperfect], smoke=True)
    plotted, finished = {}, set()
    def discover(stage, maca, required=True):
        if maca and stage["number"] in finished:
            return {seed: f"maca-{stage['number']}-{seed}" for seed in campaign.SEEDS}
        assert not required
        return {}
    def pool(jobs, folder, parallel):
        assert len(jobs) == 4
        finished.add(next(s["number"] for s in stages if Path(s["output"]) == folder))
    monkeypatch.setattr(campaign, "new_runs", discover)
    monkeypatch.setattr(campaign, "run_pool", pool)
    monkeypatch.setattr(campaign, "existing_baseline", lambda stage: {seed: f"baseline-{seed}" for seed in campaign.SEEDS})
    monkeypatch.setattr(campaign, "plot_experiment", lambda stage, cohorts, folder: plotted.update({stage["number"]: cohorts}))
    campaign.run_stages(stages, tmp_path, 4)
    assert set(plotted[nonperfect]) == {"mappo", "maca_zero", "maca_nonperfect"}
    assert plotted[nonperfect]["maca_zero"][1587] == f"maca-{zero}-1587"
    assert plotted[nonperfect]["maca_nonperfect"][1587] == f"maca-{nonperfect}-1587"


def test_five_food_registration_preserves_native_rules_and_gymma_support():
    import lbforaging  # noqa: F401
    key = "lbforaging:Foraging-15x15-3p-5f-v3"
    ensure_lbf_task(key)
    original = gym.spec("Foraging-15x15-3p-4f-v3")
    extended = gym.spec("Foraging-15x15-3p-5f-v3")
    expected = dict(original.kwargs, max_num_food=5)
    assert extended.kwargs == expected
    ensure_lbf_task(key)
    assert gym.spec("Foraging-15x15-3p-5f-v3") is extended
    from envs.gymma import GymmaWrapper
    wrapper = GymmaWrapper(key, 50, None, 1587, True, "sum")
    try:
        obs, _ = wrapper.reset()
        assert wrapper.n_agents == 3
        assert np.asarray(obs).shape == (3, 24)
        assert np.count_nonzero(wrapper._env.unwrapped.field) == 5
        assert wrapper.get_env_info()["state_shape"] == 72
    finally:
        wrapper.close()


@pytest.mark.parametrize("reward,remaining,expected", [
    (0., True, True), (.25, True, True), (.9999999, True, True),
    (1., False, False), (.9999999, False, False), (1.0000001, False, False),
    (1., True, False),
])
def test_nonperfect_shaping_uses_raw_return_and_excludes_cleared_boards(reward, remaining, expected):
    c = SimpleNamespace(shape_nonperfect=True, shape_wins=False)
    state = {"food_grid": np.array([[int(remaining)]])}
    assert shaping_eligible(c, reward, state) == expected


def test_default_and_legacy_all_episode_shaping_are_unchanged():
    c = SimpleNamespace(shape_wins=False)
    state = {"food_grid": np.ones((2, 2))}
    assert shaping_eligible(c, 0, state)
    assert not shaping_eligible(c, .5, state)
    c.shape_wins = True
    assert shaping_eligible(c, 1, {"food_grid": np.zeros((2, 2))})


def test_plots_cap_existing_baseline_and_write_all_seeds(tmp_path):
    stage = {"number": 5, "task": "10x10_3p_3f", "environment": "test-env", "budget_steps": 3_000_000}
    cohorts = {}
    for method in ("mappo", "maca_zero", "maca_nonperfect"):
        cohorts[method] = {}
        for seed in campaign.SEEDS:
            folder = tmp_path / method / str(seed)
            folder.mkdir(parents=True)
            config = {"seed": seed, "env_args": {"key": "test-env"}, "label": method,
                      "t_max": 4_000_000 if method == "mappo" else 3_000_000}
            series = {"steps": [100, 1_000_000, 3_000_000, 4_000_000], "values": [.1, .6, .9, 1.]}
            (folder / "config.json").write_text(json.dumps(config))
            (folder / "run.json").write_text(json.dumps({"status": "COMPLETED"}))
            (folder / "metrics.json").write_text(json.dumps({"return_mean": series, "test_return_mean": series}))
            cohorts[method][seed] = str(folder)
    path = plot_experiment(stage, cohorts, tmp_path)
    assert path.is_file()
    assert path.with_name("comparison_per_seed.png").is_file()
    metadata = json.loads(path.with_name("comparison_metadata.json").read_text())
    assert len(metadata["sources"]) == 12
    assert metadata["display_limit_steps"] == 3_000_000
    import csv
    for suffix in ("raw", "mean_std"):
        with path.with_name(f"comparison_{suffix}.csv").open() as stream:
            assert max(float(r["step"]) for r in csv.DictReader(stream)) <= 3_000_000


def test_campaign_runs_then_plots_each_group_and_skips_completed_jobs_on_resume(tmp_path, monkeypatch):
    stages = campaign.stages_for(tmp_path, [1, 4], smoke=True)
    events, finished = [], set()
    def discover(stage, maca, required=True):
        key = stage["number"], maca
        if key in finished:
            return {seed: f"{key}-{seed}" for seed in campaign.SEEDS}
        if required:
            raise ValueError("not finished")
        return {}
    def pool(jobs, output, parallel):
        number = 1 if "experiment_1_" in str(output) else 4
        assert parallel == 8 and len(jobs) == 8
        events.append(("train", number))
        finished.update({(number, False), (number, True)})
    def plot(stage, cohorts, output):
        assert (stage["number"], True) in finished
        events.append(("plot", stage["number"]))
    monkeypatch.setattr(campaign, "new_runs", discover)
    monkeypatch.setattr(campaign, "run_pool", pool)
    monkeypatch.setattr(campaign, "plot_experiment", plot)
    campaign.run_stages(stages, tmp_path, 8)
    assert events == [("train", 1), ("plot", 1), ("train", 4), ("plot", 4)]
    assert json.loads((tmp_path / "campaign_status.json").read_text())["status"] == "completed"
    events.clear()
    campaign.run_stages(stages, tmp_path, 8)
    assert events == [("plot", 1), ("plot", 4)]
    def fail(*args):
        raise RuntimeError("test failure")
    finished.clear()
    monkeypatch.setattr(campaign, "run_pool", fail)
    events.clear()
    with pytest.raises(RuntimeError, match="test failure"):
        campaign.run_stages(stages, tmp_path, 8)
    assert not events
    assert json.loads((tmp_path / "campaign_status.json").read_text())["status"] == "failed"
