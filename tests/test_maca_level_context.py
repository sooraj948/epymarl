import copy
from pathlib import Path
import sys

import numpy as np
import pytest

from maca.config import MACAConfig
from maca.credit_pipelines import occupancy_goal_context, occupancy_goal_context_dim
from maca.encoders import StateActionOccupancyEncoder
from modules.maca_adapter import state_from_observations

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_maca_levels_suite as suite


def board():
    grid = np.zeros((8, 8), dtype=np.int32)
    grid[1, 5], grid[5, 2] = 3, 4
    return {"food_grid": grid, "players": [
        {"position": [2, 3], "level": 2},
        {"position": [3, 2], "level": 1},
        {"position": [4, 3], "level": 1},
    ]}


def test_levels_disambiguate_capabilities_and_keep_collected_food_alignment():
    c = MACAConfig(n_agents=3, n_food=2, grid_size=8, occupancy_level_input=True)
    initial = board()
    final = copy.deepcopy(initial)
    final["food_grid"][1, 5] = 0
    context = occupancy_goal_context([initial], final, c)
    assert context.shape == (occupancy_goal_context_dim(c),) == (13,)
    np.testing.assert_array_equal(context[-5:], [2, 1, 1, 3, 4])
    changed = copy.deepcopy(initial)
    changed["players"][0]["level"], changed["players"][1]["level"] = 1, 2
    swapped = occupancy_goal_context([changed], final, c)
    np.testing.assert_array_equal(swapped[:8], context[:8])
    assert not np.array_equal(swapped, context)
    changed["food_grid"][1, 5] = 2
    food_changed = occupancy_goal_context([changed], final, c)
    assert food_changed[-2] == 2  # Initial slot survives collection and terminal compaction.
    c.occupancy_level_input = False
    np.testing.assert_array_equal(occupancy_goal_context([initial], final, c), context[:8])
    assert occupancy_goal_context_dim(c) == 8


def test_level_context_pads_absent_food_with_zero():
    c = MACAConfig(n_agents=3, n_food=2, grid_size=8, occupancy_level_input=True)
    initial = board()
    initial["food_grid"][1, 5] = 0
    np.testing.assert_array_equal(occupancy_goal_context([initial], initial, c)[-2:], [4, 0])


@pytest.mark.parametrize("task,key,budget", suite.TASKS)
def test_native_three_player_tasks_and_level_aware_dimensions(task, key, budget):
    import gymnasium as gym
    c = MACAConfig.from_env_name(key)
    c.occupancy_level_input = True
    env = gym.make(key)
    try:
        obs, _ = env.reset(seed=1587)
        state = state_from_observations(obs, c)
        context = occupancy_goal_context([state], state, c)
        np.testing.assert_array_equal(context[-5:-2], [p.level for p in env.unwrapped.players])
        np.testing.assert_array_equal(context[-2:], env.unwrapped.field[env.unwrapped.field > 0])
        encoder = StateActionOccupancyEncoder(c.grid_size, 6)
        assert encoder.joint_dim(3) + len(context) == (1165 if c.grid_size == 8 else 1813)
    finally:
        env.close()


def test_requested_suite_is_eight_jobs_with_both_tasks_in_one_pool(tmp_path):
    jobs = suite.jobs_for(tmp_path)
    assert len(jobs) == 8
    assert len({(job.method, job.seed) for job in jobs}) == 8
    assert {job.seed for job in jobs} == {1587, 2398, 2875, 3370}
    assert sum(job.budget_steps for job in jobs) == 24_000_000
    for job in jobs:
        assert "--config=maca_mappo" in job.command
        assert "maca.beta=0.1" in job.command
        assert "env_args.time_limit=50" in job.command
        assert any(f"env_args.key={key}" in job.command for _, key, _ in suite.TASKS)
    smoke = suite.jobs_for(tmp_path, smoke=True)
    assert len(smoke) == 2 and all(job.budget_steps == 6000 for job in smoke)
