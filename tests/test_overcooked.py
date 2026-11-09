import numpy as np
import pytest

from envs import REGISTRY


LAYOUTS = (
    "cramped_room", "coordination_ring", "forced_coordination",
    "asymmetric_advantages", "counter_circuit",
)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("reward_type", ("sparse", "shaped"))
def test_overcooked_smoke(layout, reward_type):
    env = REGISTRY["overcooked"](key=layout, time_limit=2,
                                  reward_type=reward_type, seed=7,
                                  common_reward=True, reward_scalarisation="sum")
    try:
        obs, _ = env.reset()
        spec = env.get_env_info()
        assert len(obs) == spec["n_agents"] == 2
        assert all(x.shape == (spec["obs_shape"],) for x in obs)
        assert env.get_state().shape == (spec["state_shape"],)
        assert np.array_equal(env.get_obs_agent(0), obs[0])
        assert np.asarray(env.get_avail_actions()).shape == (2, spec["n_actions"])
        for step in range(2):
            _, reward, terminated, truncated, info = env.step([4, 4])
            assert reward == info["sparse_reward" if reward_type == "sparse" else "shaping_reward"]
            assert sum(info[f"shaping_agent_{i}"] for i in range(2)) == info["shaping_reward"]
            assert sum(info[f"shaping_{component}_agent_{i}"]
                       for component in ("placement_in_pot_rew", "dish_pickup_reward", "soup_pickup_reward")
                       for i in range(2)) == info["shaping_reward"]
            assert not terminated
            assert truncated == (step == 1)
            assert info.get("episode_limit", False) == truncated
        env.reset()
        assert env._env.base_env.state.timestep == 0
    finally:
        env.close()
