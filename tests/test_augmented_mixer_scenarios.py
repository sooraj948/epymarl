"""Accounting checks for the offline augmented-score experiment."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refit_augmented_mixer_scenarios import augmented_score, reconstructed_rewards


def test_collecting_food_preserves_total_progress_when_remaining_value_falls():
    # Two collections: value decreases as already-collected reward increases.
    assert augmented_score([1., .5, .5, 0.], [.5, 0., .5, 0.], 0., 1.) == 1.


def test_prefix_reward_uses_critic_units_and_excludes_current_reward():
    score = augmented_score([5., 2.5, 2.5, 0.], [.5, 0., .5, 0.], .1, .2)
    np.testing.assert_allclose(score, 4.25)
    # A last-transition reward is still future at its pre-action state.
    assert augmented_score([1.], [1.], 0., 1.) == 1.


def test_food_history_recovers_graded_team_rewards():
    record = SimpleNamespace(states=[{"food_grid": [[2, 3]]}, {"food_grid": [[0, 3]]}],
                             final_state={"food_grid": [[0, 0]]}, env_reward=1.)
    np.testing.assert_allclose(reconstructed_rewards(record), [.4, .6])
