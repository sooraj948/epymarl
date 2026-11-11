"""EPyMARL adapter for the PyMARLZoo+ Overcooked-AI environment."""

import numpy as np

from .multiagentenv import MultiAgentEnv
from .overcooked_ai_py.mdp.actions import Action
from .overcooked_ai_py.mdp.overcooked_env import OvercookedEnv, Overcooked
from .overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from .overcooked_ai_py.static import LAYOUTS_DIR
from pathlib import Path


class OvercookedWrapper(MultiAgentEnv):
    def __init__(self, key, time_limit=500, reward_type="sparse", seed=1, render=False):
        if key not in {p.stem for p in Path(LAYOUTS_DIR).glob("*.layout")}:
            raise ValueError("Unknown Overcooked layout: {}".format(key))
        if reward_type not in ("sparse", "shaped", "delivery_shaped"):
            raise ValueError("reward_type must be sparse, shaped, or delivery_shaped")
        if not isinstance(time_limit, int) or time_limit < 1:
            raise ValueError("time_limit must be a positive integer")
        self.episode_limit = time_limit
        self.n_agents = 2
        self.reward_type = reward_type
        self.render_enabled = render
        self._rng = np.random.RandomState(seed)
        mdp = OvercookedGridworld.from_layout_name(key)
        base = OvercookedEnv.from_mdp(mdp, horizon=time_limit)
        self._env = Overcooked(base, base.featurize_state_mdp)
        self._obs = None
        self._policy_idx = 0
        self._episode_stats = {}
        self._obs_size = self._env.observation_space.shape[0]

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng.seed(seed)
        obs, info = self._env.reset(options=options)
        self._policy_idx = int(self._rng.randint(2))
        self._obs = tuple(np.asarray(x, dtype=np.float32) for x in obs["both_agent_obs"])
        # The source Gym wrapper already orders observations by policy index.
        if self._env.agent_idx != self._policy_idx:
            self._obs = self._obs[::-1]
        self._episode_stats = {"sparse_reward": 0.0, "shaping_reward": 0.0}
        return self.get_obs(), info

    def step(self, actions):
        actions = [int(np.asarray(a).item()) for a in actions]
        if len(actions) != self.n_agents:
            raise ValueError("Expected two actions")
        # Overcooked's Gym wrapper expects policy agent first, regardless of MDP index.
        if self._env.agent_idx != self._policy_idx:
            actions = actions[::-1]
        deliveries_before = sum(map(len, self._env.base_env.game_stats['soup_delivery'])) if self.reward_type == "delivery_shaped" else 0
        obs, sparse, done, _, raw = self._env.step(actions)
        self._obs = tuple(np.asarray(x, dtype=np.float32) for x in obs["both_agent_obs"])
        if self._env.agent_idx != self._policy_idx:
            self._obs = self._obs[::-1]
        sparse = float(sparse)
        shaped_by_agent = list(map(float, raw["shaped_r_by_agent"]))
        if self._policy_idx == 1:
            shaped_by_agent.reverse()
        shaping = sum(shaped_by_agent)
        self._episode_stats["sparse_reward"] += sparse
        self._episode_stats["shaping_reward"] += shaping
        info = {
            "sparse_reward": sparse,
            "shaping_reward": shaping,
            "shaping_agent_0": shaped_by_agent[0],
            "shaping_agent_1": shaped_by_agent[1],
            "episode_sparse_reward": self._episode_stats["sparse_reward"] if done else 0.0,
            "episode_shaping_reward": self._episode_stats["shaping_reward"] if done else 0.0,
        }
        sparse_by_agent = raw["sparse_r_by_agent"]
        if self._policy_idx == 1:
            sparse_by_agent = sparse_by_agent[::-1]
        for agent_id, value in enumerate(sparse_by_agent):
            component = "sparse_agent_{}".format(agent_id)
            info[component] = float(value)
            self._episode_stats[component] = self._episode_stats.get(component, 0.0) + float(value)
            info["episode_" + component] = self._episode_stats[component] if done else 0.0
        for name, values in raw["shaping_components"].items():
            ordered = values if self._policy_idx == 0 else values[::-1]
            for agent_id, value in enumerate(ordered):
                component = "shaping_{}_agent_{}".format(name.lower(), agent_id)
                info[component] = float(value)
                self._episode_stats[component] = self._episode_stats.get(component, 0.0) + float(value)
                info["episode_" + component] = self._episode_stats[component] if done else 0.0
        truncated = bool(done and self._env.base_env.state.timestep >= self.episode_limit)
        if truncated:
            info["episode_limit"] = True
        reward = sparse if self.reward_type == "sparse" else shaping
        if self.reward_type == "delivery_shaped":
            deliveries = sum(map(len, self._env.base_env.game_stats['soup_delivery']))
            delivery_reward = 20.0 * (deliveries - deliveries_before)
            self._episode_stats['delivery_reward'] = self._episode_stats.get('delivery_reward', 0.0) + delivery_reward
            info['delivery_reward'] = delivery_reward
            info['soups_delivered'] = deliveries
            info['episode_delivery_reward'] = self._episode_stats['delivery_reward'] if done else 0.0
            info['episode_training_reward'] = (self._episode_stats['delivery_reward'] + self._episode_stats['shaping_reward']) if done else 0.0
            reward = delivery_reward + shaping
        return self.get_obs(), reward, bool(done and not truncated), truncated, info

    def get_obs(self):
        return self._obs

    def get_obs_agent(self, agent_id):
        return self._obs[agent_id]

    def get_obs_size(self):
        return self._obs_size

    def get_state(self):
        return np.concatenate(self._obs).astype(np.float32)

    def get_state_size(self):
        return 2 * self._obs_size

    def get_avail_actions(self):
        return [self.get_avail_agent_actions(i) for i in range(2)]

    def get_avail_agent_actions(self, agent_id):
        return [1] * len(Action.ALL_ACTIONS)

    def get_total_actions(self):
        return len(Action.ALL_ACTIONS)

    def render(self):
        return self._env.render()

    def close(self):
        self._env.close()

    def seed(self, seed=None):
        if seed is not None:
            self._rng.seed(seed)

    def save_replay(self):
        pass
