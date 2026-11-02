"""Bookkeeping checks for the mixer counterfactual occupancy visualization."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from visualize_mixer_counterfactuals import (  # noqa: E402
    action_names, blocked_moves, collection_steps, food_slots, trajectories_from_states)
from maca.encoders import StateActionOccupancyEncoder  # noqa: E402


def state(food, players):
    return {"food_grid": food, "players": [{"position": list(p), "level": 1} for p in players]}


def test_food_slots_are_row_major_context_order():
    s = state([[0, 3, 0], [2, 0, 0], [0, 0, 4]], [(0, 0)])
    assert food_slots(s) == [(0, 1, 3), (1, 0, 2), (2, 2, 4)]


def test_collection_step_counts_the_removing_transition():
    food = [[2, 0], [0, 3]]
    states = [state(food, [(0, 1)]), state(food, [(0, 1)]), state([[0, 0], [0, 3]], [(0, 1)])]
    final = state([[0, 0], [0, 3]], [(0, 1)])
    assert collection_steps(states, final, food_slots(states[0])) == [2, None]
    # A food removed by the last transition is visible only in the final state.
    assert collection_steps(states[:1], final, food_slots(states[0])) == [1, None]


def test_blocked_moves_distinguish_requested_and_realized_motion():
    food = [[0, 0], [0, 1]]
    states = [state(food, [(0, 0), (1, 0)]), state(food, [(0, 1), (1, 0)])]
    final = state(food, [(0, 1), (1, 0)])
    actions = [[4, 1], [4, 0]]  # Agent 0 moves east, then is blocked by the wall.
    np.testing.assert_array_equal(blocked_moves(states, final, actions), [[False, True], [True, False]])


def test_state_rebuild_reproduces_encoder_occupancy():
    config = SimpleNamespace(n_food=1, n_agents=2, grid_size=3, action_dim=6)
    food = [[0, 0, 0], [0, 0, 0], [0, 0, 2]]
    states = [state(food, [(0, 0), (1, 1)]), state(food, [(0, 1), (1, 1)])]
    trajectories = trajectories_from_states(states, [[4, 5], [0, 5]], config)
    blocks = StateActionOccupancyEncoder(3, 6).encode_per_agent(trajectories, 2, config)
    occ = blocks[0].reshape(3, 3, 6)
    assert occ[0, 0, 4] == .5 and occ[0, 1, 0] == .5
    assert blocks[1].reshape(3, 3, 6)[1, 1, 5] == 1.
    for block in blocks:
        np.testing.assert_allclose(block.sum(), 1.)


def test_action_names_follow_native_enum():
    assert action_names() == ["NONE", "NORTH", "SOUTH", "WEST", "EAST", "LOAD"]
