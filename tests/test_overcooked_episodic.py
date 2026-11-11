from unittest.mock import patch
import numpy as np
import pytest
from envs.overcooked_episodic import OvercookedEpisodic


def test_horizon_and_reset():
    env = OvercookedEpisodic(key='cramped_room', time_limit=1)
    try:
        env.reset()
        _, reward, term, trunc, info = env.step([4, 4])
        assert not term and trunc and info['episode_limit']
        assert info['battle_won'] == 0
        with pytest.raises(RuntimeError): env.step([4, 4])
        env.reset()
        assert env.delivered == 0
    finally: env.close()


def test_remaining_soups_observation_and_state():
    env = OvercookedEpisodic(key='cramped_room', time_limit=5)
    try:
        obs, _ = env.reset()
        assert env.get_obs_size() == 97
        assert env.get_state_size() == 194
        assert all(o.shape == (97,) and o.dtype == np.float32 and o[-1] == 2 for o in obs)
        np.testing.assert_array_equal(env.get_state(), np.concatenate(obs))
        original = env._env.step
        def deliver(actions):
            result = original(actions)
            env._env.base_env.game_stats['soup_delivery'][0].append(0)
            return result
        with patch.object(env._env, 'step', side_effect=deliver):
            for remaining in (1, 0):
                obs, _, terminated, truncated, _ = env.step([4, 4])
                assert all(o[-1] == remaining for o in obs)
                assert terminated == (remaining == 0) and not truncated
                np.testing.assert_array_equal(env.get_obs_agent(0), obs[0])
                np.testing.assert_array_equal(env.get_state(), np.concatenate(obs))
        obs, _ = env.reset()
        assert all(o[-1] == 2 for o in obs)
    finally:
        env.close()


def test_quota_delivery_reward_and_success_at_horizon():
    env = OvercookedEpisodic(key='cramped_room', time_limit=1)
    try:
        env.reset()
        original = env._env.step
        def deliver(actions):
            result = original(actions)
            env._env.base_env.game_stats['soup_delivery'][0].extend([0, 0])
            return result
        with patch.object(env._env, 'step', side_effect=deliver):
            _, reward, term, trunc, info = env.step([4, 4])
        assert term and not trunc and not info['episode_limit']
        assert info['battle_won'] == 1 and info['soups_delivered'] == 2
        assert info['episode_delivery_reward'] == 40
        assert reward == 40 + info['shaping_reward']
    finally: env.close()
