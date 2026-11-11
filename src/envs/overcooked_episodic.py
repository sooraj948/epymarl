"""Soup-quota episodic task over the unchanged Overcooked adapter."""
import numpy as np

from .overcooked_wrapper import OvercookedWrapper


class OvercookedEpisodic(OvercookedWrapper):
    def __init__(self, soups_to_win=2, **kwargs):
        if isinstance(soups_to_win, bool) or not isinstance(soups_to_win, int) or soups_to_win < 1:
            raise ValueError("soups_to_win must be a positive integer")
        self.soups_to_win = soups_to_win
        self.delivered = 0
        self._finished = False
        super().__init__(**kwargs)
        self._obs_size += 1

    def get_obs(self):
        remaining = max(0, self.soups_to_win - self.delivered)
        return tuple(np.concatenate((obs, np.asarray([remaining], dtype=np.float32)))
                     for obs in self._obs)

    def get_obs_agent(self, agent_id):
        return self.get_obs()[agent_id]

    def get_state(self):
        return np.concatenate(self.get_obs()).astype(np.float32)

    def reset(self, seed=None, options=None):
        self.delivered = 0
        self._finished = False
        return super().reset(seed=seed, options=options)

    def step(self, actions):
        if self._finished:
            raise RuntimeError("Reset the episode before stepping again")
        before = sum(map(len, self._env.base_env.game_stats['soup_delivery']))
        obs, _, terminated, truncated, info = super().step(actions)
        after = sum(map(len, self._env.base_env.game_stats['soup_delivery']))
        delivered_now = after - before
        self.delivered += delivered_now
        won = self.delivered >= self.soups_to_win
        terminated = bool(terminated or won)
        truncated = bool(truncated and not terminated)
        info['episode_limit'] = truncated
        info['battle_won'] = int(won)
        info['soups_delivered'] = self.delivered
        info['delivery_reward'] = 20.0 * delivered_now
        self._finished = terminated or truncated
        if self._finished:
            for key, value in self._episode_stats.items():
                info['episode_' + key] = value
        # Delivery-only evaluation score uses the same explicit +20 as training.
        info['episode_delivery_reward'] = 20.0 * self.delivered if self._finished else 0.0
        # Rebuild after updating the delivery counter: the parent observed the old quota.
        return self.get_obs(), 20.0 * delivered_now + info['shaping_reward'], terminated, truncated, info
