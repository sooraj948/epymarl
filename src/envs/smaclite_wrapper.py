import gymnasium as gym
from gymnasium.spaces import flatdim
from gymnasium.wrappers import TimeLimit
import smaclite  # noqa
from smaclite.env.smaclite import REWARD_KILL, REWARD_WIN

from .multiagentenv import MultiAgentEnv


class SMACliteWrapper(MultiAgentEnv):
    def __init__(self, map_name, seed, time_limit, reward_kill_only=False, **kwargs):
        # reward_kill_only ("pseudo-sparse"): replace SMAClite's dense reward with
        # REWARD_KILL (10) per enemy killed + REWARD_WIN (200) on victory.
        # HP/shield damage earns nothing. Scaled so a flawless win sums to 20.
        self.reward_kill_only = bool(reward_kill_only)
        self.env = gym.make(f"smaclite/{map_name}-v0", seed=seed, **kwargs)
        self.env = TimeLimit(self.env, max_episode_steps=time_limit)

        self.n_agents = self.env.unwrapped.n_agents
        self.episode_limit = time_limit
        self._prev_dead_enemies = 0

        self.longest_action_space = max(self.env.action_space, key=lambda x: x.n)

    def _kill_only_reward(self, info):
        unwrapped = self.env.unwrapped
        default_dead = unwrapped.n_enemies - len(unwrapped.enemies)
        dead_enemies = int(info.get("dead_enemies", default_dead))
        reward = (dead_enemies - self._prev_dead_enemies) * REWARD_KILL
        self._prev_dead_enemies = dead_enemies
        if info.get("battle_won", False):
            reward += REWARD_WIN
        max_reward = unwrapped.n_enemies * REWARD_KILL + REWARD_WIN
        reward /= max_reward / 20.0
        return float(reward)

    def step(self, actions):
        """Returns obss, reward, terminated, truncated, info"""
        actions = [int(act) for act in actions]
        obs, reward, terminated, truncated, info = self.env.step(actions)
        if self.reward_kill_only:
            reward = self._kill_only_reward(info)
        if truncated and not terminated:
            info = dict(info, episode_limit=True)
        return obs, reward, terminated, truncated, info

    def get_obs(self):
        """Returns all agent observations in a list"""
        return self.env.unwrapped.get_obs()

    def get_obs_agent(self, agent_id):
        """Returns observation for agent_id"""
        return self.env.unwrapped.get_obs()[agent_id]

    def get_obs_size(self):
        """Returns the shape of the observation"""
        return self.env.unwrapped.obs_size

    def get_state(self):
        return self.env.unwrapped.get_state()

    def get_state_size(self):
        """Returns the shape of the state"""
        return self.env.unwrapped.state_size

    def get_avail_actions(self):
        return self.env.unwrapped.get_avail_actions()

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id"""
        return self.env.unwrapped.get_avail_actions()[agent_id]

    def get_total_actions(self):
        """Returns the total number of actions an agent could ever take"""
        return flatdim(self.longest_action_space)

    def reset(self, seed=None, options=None):
        """Returns initial observations and info"""
        self._prev_dead_enemies = 0
        return self.env.reset(seed=seed, options=options)

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()

    def seed(self, seed=None):
        self._prev_dead_enemies = 0
        self.env.reset(seed=seed)
