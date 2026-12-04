"""Unit and integration tests for SMACv2 + MACA + kill-only reward."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from learners.maca_ppo_learner import MACAPPOLearner
from maca.env_adapters import SMACEnvAdapter

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def test_smacv2_load_scenario_Forwards_kwargs_and_seeds_distributions(monkeypatch):
    """load_scenario merges kwargs into env_args (without clobbering 10gen_* map_name or failing on time_limit)."""
    import envs.smacv2_wrapper as smacv2_mod

    captured = {}

    class DummyCapWrapper:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.episode_limit = 200
            self.env = SimpleNamespace(_seed=kwargs.get("seed"))
            # Use real distributions parsed from capability_config
            self.distribution_config = kwargs["capability_config"]
            self.env_key_to_distribution_map = {}
            from smacv2.env.starcraft2.wrapper import StarCraftCapabilityEnvWrapper
            StarCraftCapabilityEnvWrapper._parse_distribution_config(self)

    monkeypatch.setattr(smacv2_mod, "StarCraftCapabilityEnvWrapper", DummyCapWrapper)

    env1 = smacv2_mod.load_scenario("protoss_5_vs_5", seed=1587, game_version="4.10", time_limit=150)
    assert captured["map_name"] == "10gen_protoss"
    assert captured["seed"] == 1587
    assert captured["game_version"] == "4.10"
    assert "time_limit" not in captured

    env2 = smacv2_mod.load_scenario("protoss_5_vs_5", seed=1587, game_version="4.10", time_limit=150)
    draw1 = env1.env_key_to_distribution_map["start_positions"].generate()
    draw2 = env2.env_key_to_distribution_map["start_positions"].generate()
    assert np.allclose(
        draw1["ally_start_positions"]["item"],
        draw2["ally_start_positions"]["item"],
    )


def test_smacv2_wrapper_seed_and_reset_compatibility():
    """SMACv2Wrapper.reset(seed=...) sets underlying _seed and handles None retry from upstream wrapper."""
    from envs.smacv2_wrapper import SMACv2Wrapper

    class DummyBaseSC2Env:
        def __init__(self):
            self._seed = 42

        def seed(self):
            return self._seed

    class DummyCapEnv:
        def __init__(self):
            self.env = DummyBaseSC2Env()
            self.env_key_to_distribution_map = {}
            self.attempts = 0

        def reset(self):
            self.attempts += 1
            if self.attempts == 1:
                # Simulate upstream StarCraftCapabilityEnvWrapper.reset() bug returning None on CannotResetException
                return None
            return [np.zeros(5)], np.zeros(10)

    wrapper = object.__new__(SMACv2Wrapper)
    wrapper.env = DummyCapEnv()
    wrapper.reward_kill_only = False
    assert wrapper.seed() == 42
    assert wrapper.seed(99) == 99
    assert wrapper.env.env._seed == 99
    obs, info = wrapper.reset(seed=123)
    assert wrapper.env.env._seed == 123
    assert len(obs) == 1
    assert info == {}


def test_smacv2_wrapper_kill_only_reward():
    """SMACv2Wrapper reward_kill_only pays death_value per enemy kill + win bonus, summing to 20.0 on win."""
    from envs.smacv2_wrapper import SMACv2Wrapper

    class DummyBaseEnv:
        n_enemies, reward_death_value, reward_win, reward_defeat = 5, 10, 200, 0
        reward_scale, reward_scale_rate, defeat_counted = True, 20, False

    class DummyCapEnv:
        def __init__(self):
            self.env = DummyBaseEnv()
            self.env_key_to_distribution_map = {}
            self.script = []

        def step(self, actions):
            return self.script.pop(0)

        def get_obs(self):
            return []

        def reset(self):
            return [], None

    wrapper = object.__new__(SMACv2Wrapper)
    wrapper.env = DummyCapEnv()
    wrapper.reward_kill_only = True
    wrapper.reset()

    # 5 enemies in protoss_5_vs_5 / terran_5_vs_5 / zerg_5_vs_5:
    # Step 1: dense damage 4.5, 0 kills -> 0.0
    # Step 2: 2 kills -> 20 / scale
    # Step 3: 3 kills + victory -> (30 + 200) / scale
    wrapper.env.script = [
        (4.5, False, {"dead_enemies": 0, "battle_won": False}),
        (8.2, False, {"dead_enemies": 2, "battle_won": False}),
        (11.0, True, {"dead_enemies": 5, "battle_won": True}),
    ]
    scale = (5 * 10 + 200) / 20.0
    rewards = [wrapper.step([0] * 5)[1] for _ in range(3)]
    assert rewards == pytest.approx([0.0, 20.0 / scale, 230.0 / scale])
    assert sum(rewards) == pytest.approx(20.0)

    # Reset clears kill counter
    wrapper.reset()
    wrapper.env.script = [(1.0, False, {"dead_enemies": 1, "battle_won": False})]
    assert wrapper.step([0] * 5)[1] == pytest.approx(10.0 / scale)


def test_maca_scheme_and_adapter_support_sc2v2():
    """MACAPPOLearner.extend_scheme and SMACEnvAdapter accept env='sc2v2'."""
    args = SimpleNamespace(
        env="sc2v2",
        maca={"beta": 0.1},
        env_args={"map_name": "protoss_5_vs_5", "reward_kill_only": True},
        episode_limit=200,
        n_agents=5,
        n_actions=11,
        seed=1587,
        gamma=0.99,
        batch_size=10,
    )
    scheme = {"state": {"vshape": 130}, "obs": {"vshape": 92}}
    MACAPPOLearner.extend_scheme(args, scheme)
    assert "battle_won" in scheme
    assert scheme["battle_won"]["episode_const"] is True

    adapter = SMACEnvAdapter(args, scheme)
    assert adapter.is_smac is True
    assert adapter.config.env_family == "smac"
    assert adapter.config.smac_env == "sc2v2"
    assert adapter.config.env_name == "sc2v2:protoss_5_vs_5"
    assert adapter.config.max_ep_len == 200


def test_smacv2_killreward_launcher_jobs():
    """SMACv2 kill-only launcher defaults to protoss_5_vs_5, terran_5_vs_5, zerg_5_vs_5 and queues algorithm-major."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_smacv2_killreward as launcher

    assert launcher.DEFAULT_MAPS == ["protoss_5_vs_5", "terran_5_vs_5", "zerg_5_vs_5"]
    args = SimpleNamespace(
        algorithms=["mappo", "qmix", "maca", "coma"],
        maps=list(launcher.DEFAULT_MAPS),
        seeds=[1587, 2398, 2875, 3370],
        steps=5000000,
        smoke=False,
        device="cpu",
        beta=0.1,
        beta_threshold=-0.01,
        beta_ramp=0.35,
        score_kind="cumulative_value_mean",
    )
    jobs = launcher.killreward_jobs(args)
    assert len(jobs) == 48 and len({j["key"] for j in jobs}) == 48
    order = [j["method"] for j in jobs]
    assert order == ["mappo"] * 12 + ["qmix"] * 12 + ["maca_mappo_smac"] * 12 + ["coma"] * 12
    for j in jobs:
        cfg = j["config"]
        assert cfg["env"] == "sc2v2"
        assert cfg["env_args"]["reward_kill_only"] is True
        assert cfg["t_max"] == 5000000
        if j["method"] == "maca_mappo_smac":
            assert cfg["maca"]["beta"] == 0.1 and cfg["maca"]["beta_ramp"] == 0.35
            assert cfg["maca"]["beta_threshold"] == -0.01
            assert cfg["maca"]["counterfactual_mode"] == "splice"
            assert cfg["maca"]["score_kind"] == "cumulative_value_mean"

