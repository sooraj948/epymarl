import numpy as np
import pytest
from envs import REGISTRY
from envs.overcooked_ai_py.mdp.overcooked_mdp import SoupState, ObjectState


@pytest.mark.parametrize('mode,expected', [('sparse',20.0),('shaped',3.0),('delivery_shaped',23.0)])
def test_real_delivery_and_potting_same_step(mode, expected):
    env = REGISTRY['overcooked'](key='cramped_room', time_limit=2, seed=3,
        reward_type=mode, common_reward=True, reward_scalarisation='sum')
    try:
        env.reset()
        env._policy_idx = env._env.agent_idx = 0
        state = env._env.base_env.state
        state.players[0].update_pos_and_or((3,2), (0,1))
        state.players[0].set_object(SoupState.get_soup((3,2), num_onions=3, finished=True))
        state.players[1].update_pos_and_or((2,1), (0,-1))
        state.players[1].set_object(ObjectState('onion',(2,1)))
        _, reward, terminated, truncated, info = env.step([5,5])
        assert np.isscalar(reward) and reward == expected
        assert info['sparse_reward'] == 20 and info['shaping_reward'] == 3
        assert not terminated and not truncated
        if mode == 'delivery_shaped':
            assert info['delivery_reward'] == 20 and info['soups_delivered'] == 1
        _, reward, terminated, truncated, info = env.step([4,4])
        assert reward == 0 and truncated and not terminated
        if mode == 'delivery_shaped':
            assert info['episode_delivery_reward'] == 20
            assert info['episode_training_reward'] == 23
        env.reset()
        assert env.step([4,4])[1] == 0
    finally:
        env.close()
