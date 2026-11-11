from types import SimpleNamespace
import numpy as np
import pytest

from envs.overcooked_wrapper import OvercookedWrapper
from envs.overcooked_episodic import OvercookedEpisodic
from maca.encoders import SMACBehaviourEncoder
from maca.env_adapters import OvercookedEnvAdapter


@pytest.mark.parametrize("reward_type", ("sparse", "shaped", "delivery_shaped"))
@pytest.mark.parametrize("episodic", (False, True))
def test_maca_overcooked_vector_path(reward_type, episodic):
    wrapper = OvercookedEpisodic if episodic else OvercookedWrapper
    env = wrapper(key="cramped_room", time_limit=2, reward_type=reward_type, seed=3)
    try:
        info = env.get_env_info()
        args = SimpleNamespace(
            env="Overcooked-episodic" if episodic else "overcooked",
            env_args={"key": "cramped_room", "time_limit": 2,
                      "reward_type": reward_type, "seed": 3, "render": False},
            maca={"occupancy_level_input": None}, n_agents=2, n_actions=6,
            seed=3, gamma=.99, batch_size=2,
        )
        adapter = OvercookedEnvAdapter(args, {"obs": {"vshape": info["obs_shape"]},
                                               "state": {"vshape": info["state_shape"]}})
        adapter.config.counterfactual_mode = "splice"
        adapter.config.shape_nonperfect = False
        adapter.config.return_sign_switch = False
        adapter.validate_post_config()
        assert adapter.config.env_family == "overcooked"
        assert adapter.probe_and_make_encoder().joint_dim(2) > 0
        env.reset()
        observation = env.get_obs_agent(0)
        signature = SMACBehaviourEncoder(len(observation), 6).encode_per_agent(
            [[(observation, 0)], [(env.get_obs_agent(1), 0)]], 2, adapter.config)
        assert all(part[-2] == 1 for part in signature)  # Action 0 is north, not death.
    finally:
        env.close()
