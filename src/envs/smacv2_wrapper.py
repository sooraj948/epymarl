from pathlib import Path
import numpy as np
import yaml

from smacv2.env.starcraft2.distributions import Distribution
from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper

from .multiagentenv import MultiAgentEnv


SMACv2_CONFIG_DIR = Path(__file__).parent.parent / "config" / "envs" / "smacv2_configs"


def get_scenario_names():
    return [p.name for p in SMACv2_CONFIG_DIR.iterdir()]


def _seed_distributions(wrapper_env, seed):
    if seed is None or not hasattr(wrapper_env, "env_key_to_distribution_map"):
        return
    ss = np.random.SeedSequence(int(seed))

    def _seed_obj(obj):
        if hasattr(obj, "rng"):
            obj.rng = np.random.default_rng(ss.spawn(1)[0])
        for attr in (
            "surrounded_distribution",
            "reflect_distribution",
            "pos_generator",
            "enemy_pos_generator",
        ):
            child = getattr(obj, attr, None)
            if isinstance(child, Distribution):
                _seed_obj(child)

    for key in sorted(wrapper_env.env_key_to_distribution_map):
        _seed_obj(wrapper_env.env_key_to_distribution_map[key])


def load_scenario(map_name, **kwargs):
    scenario_name = map_name[:-5] if str(map_name).endswith(".yaml") else map_name
    scenario_path = SMACv2_CONFIG_DIR / f"{scenario_name}.yaml"
    with open(scenario_path, "r") as f:
        scenario_args = yaml.load(f, Loader=yaml.FullLoader)
    env_args = dict(scenario_args["env_args"])
    overrides = dict(kwargs)
    overrides.pop("time_limit", None)
    env_args.update(overrides)
    env = StarCraftCapabilityEnvWrapper(**env_args)
    _seed_distributions(env, env_args.get("seed"))
    return env


class SMACv2Wrapper(MultiAgentEnv):
    def __init__(self, map_name, seed, reward_kill_only=False, **kwargs):
        # reward_kill_only ("pseudo-sparse"): replace SMACv2's dense reward with
        # reward_death_value per enemy killed + reward_win on victory
        # (+ reward_defeat on defeat). HP/shield damage earns nothing.
        self.reward_kill_only = bool(reward_kill_only)
        if self.reward_kill_only and kwargs.get("reward_sparse", False):
            raise ValueError("reward_kill_only and reward_sparse are mutually exclusive")
        self.env = load_scenario(map_name, seed=seed, **kwargs)
        self.episode_limit = self.env.episode_limit
        self._prev_dead_enemies = 0
        self._defeat_rewarded = False

    def _kill_only_reward(self, info):
        env = getattr(self.env, "env", self.env)
        dead_enemies = int(info.get("dead_enemies", self._prev_dead_enemies))
        reward = (dead_enemies - self._prev_dead_enemies) * env.reward_death_value
        self._prev_dead_enemies = dead_enemies
        if info.get("battle_won", False):
            reward += env.reward_win
        elif env.defeat_counted and not self._defeat_rewarded:
            reward += env.reward_defeat
            self._defeat_rewarded = True
        if env.reward_scale:
            # Same convention as SMAC/SMACv2 dense: a flawless win sums to reward_scale_rate.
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
            self.seed(seed)
        self._prev_dead_enemies = 0
        self._defeat_rewarded = False
        while True:
            res = self.env.reset()
            if res is not None:
                obss, _ = res
                break
        return obss, {}

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()

    def seed(self, seed=None):
        base_env = getattr(self.env, "env", self.env)
        if seed is None:
            return base_env.seed()
        base_env._seed = seed
        _seed_distributions(self.env, seed)
        return seed

    def save_replay(self):
        self.env.save_replay()

    def get_env_info(self):
        return self.env.get_env_info()

    def get_stats(self):
        return self.env.get_stats()


if __name__ == "__main__":
    for scenario in get_scenario_names():
        env = load_scenario(scenario)
        env_info = env.get_env_info()
        # print name of config, number of agents, state shape, observation shape, action shape
        print(
            scenario,
            env_info["n_agents"],
            env_info["state_shape"],
            env_info["obs_shape"],
            env_info["n_actions"],
        )
        print()
