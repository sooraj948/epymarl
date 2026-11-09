from smac.env import StarCraft2Env

from .multiagentenv import MultiAgentEnv


class SMACWrapper(MultiAgentEnv):
    def __init__(self, map_name, seed, reward_kill_only=False, **kwargs):
        # reward_kill_only ("pseudo-sparse"): replace SMAC's dense reward with
        # reward_death_value per enemy killed + reward_win on victory
        # (+ reward_defeat on defeat). HP/shield damage earns nothing.
        # StarCraft2Env has no such option, so it is consumed here.
        self.reward_kill_only = bool(reward_kill_only)
        if self.reward_kill_only and kwargs.get("reward_sparse", False):
            raise ValueError("reward_kill_only and reward_sparse are mutually exclusive")
        self.env = StarCraft2Env(map_name=map_name, seed=seed, **kwargs)
        self.episode_limit = self.env.episode_limit
        self._prev_dead_enemies = 0
        self._defeat_rewarded = False

    def _kill_only_reward(self, info):
        env = self.env
        dead_enemies = int(info.get("dead_enemies", self._prev_dead_enemies))
        reward = (dead_enemies - self._prev_dead_enemies) * env.reward_death_value
        self._prev_dead_enemies = dead_enemies
        if info.get("battle_won", False):
            reward += env.reward_win
        elif env.defeat_counted and not self._defeat_rewarded:
            reward += env.reward_defeat
            self._defeat_rewarded = True
        if env.reward_scale:
            # Same convention as SMAC dense: a flawless win sums to reward_scale_rate.
            max_reward = env.n_enemies * env.reward_death_value + env.reward_win
            reward /= max_reward / env.reward_scale_rate
        return float(reward)

    def step(self, actions):
        """Returns obss, reward, terminated, truncated, info"""
        rews, terminated, info = self.env.step(actions)
        if self.reward_kill_only:
            rews = self._kill_only_reward(info)
        obss = self.get_obs()
        truncated = False
        return obss, rews, terminated, truncated, info

    def get_obs(self):
        """Returns all agent observations in a list"""
        return self.env.get_obs()

    def get_obs_agent(self, agent_id):
        """Returns observation for agent_id"""
        return self.env.get_obs_agent(agent_id)

    def get_obs_size(self):
        """Returns the shape of the observation"""
        return self.env.get_obs_size()

    def get_state(self):
        return self.env.get_state()

    def get_state_size(self):
        """Returns the shape of the state"""
        return self.env.get_state_size()

    def get_avail_actions(self):
        return self.env.get_avail_actions()

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id"""
        return self.env.get_avail_agent_actions(agent_id)

    def get_total_actions(self):
        """Returns the total number of actions an agent could ever take"""
        return self.env.get_total_actions()

    def reset(self, seed=None, options=None):
        """Returns initial observations and info"""
        if seed is not None:
            self.env._seed = seed
        self._prev_dead_enemies = 0
        self._defeat_rewarded = False
        obss, _ = self.env.reset()
        return obss, {}

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()

    def seed(self, seed=None):
        if seed is None:
            return self.env.seed()
        self.env._seed = seed
        return seed

    def save_replay(self):
        self.env.save_replay()

    def get_env_info(self):
        return self.env.get_env_info()

    def get_stats(self):
        return self.env.get_stats()
