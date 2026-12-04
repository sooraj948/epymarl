"""Unit and integration tests for MACA on SMAC/SMAClite."""

import copy
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers import REGISTRY as controllers
from learners.maca_ppo_learner import MACAPPOLearner
from maca.config import MACAConfig
from maca.encoders import SMACBehaviourEncoder
from maca.env_adapters import SMACEnvAdapter
from runners.episode_runner import EpisodeRunner
from runners.parallel_runner import ParallelRunner
from utils.logging import Logger

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def test_config_parity():
    """maca_mappo_smac.yaml matches stock mappo.yaml on all shared algorithm settings."""
    mappo_cfg = yaml.safe_load((ROOT / "src/config/algs/mappo.yaml").read_text())
    smac_maca_cfg = yaml.safe_load((ROOT / "src/config/algs/maca_mappo_smac.yaml").read_text())

    for key, value in mappo_cfg.items():
        if key in {"learner", "name"}:
            continue
        assert smac_maca_cfg.get(key) == value, f"Mismatch on key '{key}': {smac_maca_cfg.get(key)} != {value}"

    assert smac_maca_cfg["learner"] == "maca_ppo_learner"
    assert smac_maca_cfg["name"] == "maca_mappo_smac"
    assert "maca" in smac_maca_cfg
    maca = smac_maca_cfg["maca"]
    assert maca["counterfactual_mode"] == "splice"
    assert maca["score_kind"] == "negative_mean_gae"
    assert maca["return_sign_switch"] is False
    assert maca["shape_wins"] is False
    assert maca["shape_nonperfect"] is False


def test_smac_behaviour_encoder_dead_agent():
    """Dead agent (action 0, all-zero obs) produces zeros for mean/final obs and alive stats, action_hist[0]=1.0."""
    obs_dim = 10
    action_dim = 6
    encoder = SMACBehaviourEncoder(obs_dim, action_dim)
    assert encoder.per_agent_dim == action_dim + 2 * obs_dim + 2

    # Trajectory of 5 dead steps: (all zeros obs, action 0)
    dead_traj = [(np.zeros(obs_dim, dtype=np.float32), 0) for _ in range(5)]
    sig = encoder._create_behavioral_signature(dead_traj, agent_id=0, config=None)
    assert sig.shape == (encoder.per_agent_dim,)

    # Action histogram
    action_hist = sig[:action_dim]
    assert action_hist[0] == 1.0
    assert np.allclose(action_hist[1:], 0.0)

    # Alive-masked mean observation (since never alive, all zeros)
    mean_obs = sig[action_dim:action_dim + obs_dim]
    assert np.allclose(mean_obs, 0.0)

    # Final observation
    final_obs = sig[action_dim + obs_dim:action_dim + 2 * obs_dim]
    assert np.allclose(final_obs, 0.0)

    # Alive fraction and final alive
    alive_stats = sig[action_dim + 2 * obs_dim:]
    assert alive_stats[0] == 0.0  # alive_fraction
    assert alive_stats[1] == 0.0  # final_alive


def test_smac_behaviour_encoder_alive_and_variable_lengths():
    """Normalizes action histogram and alive stats across variable episode lengths."""
    obs_dim = 4
    action_dim = 5
    encoder = SMACBehaviourEncoder(obs_dim, action_dim)

    # Agent alive for 3 steps (actions 1, 2, 1), dies for 2 steps (action 0)
    traj = [
        (np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), 1),
        (np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32), 2),
        (np.array([3.0, 4.0, 5.0, 6.0], dtype=np.float32), 1),
        (np.zeros(obs_dim, dtype=np.float32), 0),
        (np.zeros(obs_dim, dtype=np.float32), 0),
    ]
    sig = encoder._create_behavioral_signature(traj, agent_id=0, config=None)
    assert sig.shape == (encoder.per_agent_dim,)

    # Action histogram over 5 steps: action 0 count=2, action 1 count=2, action 2 count=1
    action_hist = sig[:action_dim]
    assert np.isclose(action_hist[0], 2.0 / 5.0)
    assert np.isclose(action_hist[1], 2.0 / 5.0)
    assert np.isclose(action_hist[2], 1.0 / 5.0)
    assert np.isclose(action_hist[3], 0.0)
    assert np.isclose(action_hist[4], 0.0)

    # Alive-masked mean observation over the 3 alive steps:
    # ( [1,2,3,4] + [2,3,4,5] + [3,4,5,6] ) / 3 = [2, 3, 4, 5]
    mean_obs = sig[action_dim:action_dim + obs_dim]
    assert np.allclose(mean_obs, [2.0, 3.0, 4.0, 5.0])

    # Final observation: step 4 is zeros
    final_obs = sig[action_dim + obs_dim:action_dim + 2 * obs_dim]
    assert np.allclose(final_obs, np.zeros(obs_dim))

    # Alive fraction and final alive
    alive_stats = sig[action_dim + 2 * obs_dim:]
    assert np.isclose(alive_stats[0], 3.0 / 5.0)
    assert np.isclose(alive_stats[1], 0.0)

    # Multi-agent encode
    ep_trajs = [traj, traj]
    joint_sig = encoder.encode(ep_trajs, n_agents=2, config=None)
    assert joint_sig.shape == (2 * encoder.per_agent_dim,)

    # Empty trajectory
    empty_sig = encoder._create_behavioral_signature([], agent_id=0, config=None)
    assert empty_sig.shape == (encoder.per_agent_dim,)
    assert np.allclose(empty_sig, 0.0)


def test_extend_scheme_adds_battle_won_for_smac_and_leaves_lbf_intact():
    """extend_scheme adds battle_won for SMAC/SMAClite and leaves full-sight LBF scheme untouched."""
    # SMAC / SMAClite case
    args_smac = SimpleNamespace(env="smaclite", maca={"beta": 0.1}, env_args={})
    scheme_smac = {"state": {"vshape": 120}, "obs": {"vshape": 80}}
    MACAPPOLearner.extend_scheme(args_smac, scheme_smac)
    assert "battle_won" in scheme_smac
    assert scheme_smac["battle_won"]["vshape"] == (1,)
    assert scheme_smac["battle_won"]["episode_const"] is True
    assert scheme_smac["battle_won"]["dtype"] == torch.uint8

    # LBF full-sight case (Hard Invariant 1)
    args_lbf = SimpleNamespace(
        env="gymma",
        maca={"beta": 0.1},
        env_args={"key": "lbforaging:Foraging-8x8-2p-2f-v3", "time_limit": 50},
    )
    scheme_lbf = {"state": {"vshape": 24}, "obs": {"vshape": 12}}
    MACAPPOLearner.extend_scheme(args_lbf, scheme_lbf)
    assert "battle_won" not in scheme_lbf
    assert "maca_board" not in scheme_lbf


def _make_smac_args(tmp_path, token="test_smac", batch_size_run=1, n_samples=2, fit_freq=10):
    config = {}
    for name in ("default.yaml", "envs/smaclite.yaml", "algs/maca_mappo_smac.yaml"):
        p = ROOT / "src/config" / name
        if p.exists():
            config.update(yaml.safe_load(p.read_text()))
    config.update(
        env="smaclite",
        device="cpu",
        seed=1587,
        batch_size_run=batch_size_run,
        batch_size=batch_size_run,
        buffer_size=batch_size_run,
        unique_token=token,
        local_results_path=str(tmp_path),
        common_reward=True,
        reward_scalarisation="sum",
        n_agents=5,
        n_actions=11,
        state_shape=120,
        episode_limit=5,
    )
    config["env_args"]["map_name"] = "2s3z"
    config["env_args"]["time_limit"] = 5
    config["env_args"]["seed"] = 1587
    config["env_args"]["use_cpp_rvo2"] = False
    config["maca"]["n_samples"] = n_samples
    config["maca"]["fit_freq"] = fit_freq
    config["maca"]["mixer_epochs"] = 1
    config["maca"]["warmup_episodes"] = 0
    return SimpleNamespace(**config)


def test_episode_runner_and_parallel_runner_populate_battle_won(tmp_path):
    """EpisodeRunner and ParallelRunner record battle_won in batch transition_data."""
    # Test EpisodeRunner
    args_ep = _make_smac_args(tmp_path, token="test_ep_runner", batch_size_run=1)
    logger = Logger(logging.getLogger("test_ep"))
    ep_runner = EpisodeRunner(args_ep, logger)
    try:
        env_info = ep_runner.get_env_info()
        args_ep.n_agents = env_info["n_agents"]
        args_ep.n_actions = env_info["n_actions"]
        args_ep.state_shape = env_info["state_shape"]
        args_ep.episode_limit = env_info["episode_limit"]

        scheme = {
            "state": {"vshape": env_info["state_shape"]},
            "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
            "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": torch.int},
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": torch.uint8},
        }
        groups = {"agents": args_ep.n_agents}
        preprocess = {"actions": ("actions_onehot", [OneHot(args_ep.n_actions)])}
        MACAPPOLearner.extend_scheme(args_ep, scheme)
        mac = controllers[args_ep.mac](scheme, groups, args_ep)
        ep_runner.setup(scheme, groups, preprocess, mac)

        batch = ep_runner.run(test_mode=False)
        assert "battle_won" in batch.scheme
        assert batch["battle_won"].shape == (1, 1)
        assert batch["battle_won"][0, 0].item() in (0, 1)
    finally:
        ep_runner.close_env()

    # Test ParallelRunner
    args_par = _make_smac_args(tmp_path, token="test_par_runner", batch_size_run=2)
    logger_par = Logger(logging.getLogger("test_par"))
    par_runner = ParallelRunner(args_par, logger_par)
    try:
        env_info = par_runner.get_env_info()
        args_par.n_agents = env_info["n_agents"]
        args_par.n_actions = env_info["n_actions"]
        args_par.state_shape = env_info["state_shape"]
        args_par.episode_limit = env_info["episode_limit"]

        scheme = {
            "state": {"vshape": env_info["state_shape"]},
            "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
            "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": torch.int},
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": torch.uint8},
        }
        groups = {"agents": args_par.n_agents}
        preprocess = {"actions": ("actions_onehot", [OneHot(args_par.n_actions)])}
        MACAPPOLearner.extend_scheme(args_par, scheme)
        mac = controllers[args_par.mac](scheme, groups, args_par)
        par_runner.setup(scheme, groups, preprocess, mac)

        batch_par = par_runner.run(test_mode=False)
        assert "battle_won" in batch_par.scheme
        assert batch_par["battle_won"].shape == (2, 1)
        assert batch_par["battle_won"][0, 0].item() in (0, 1)
        assert batch_par["battle_won"][1, 0].item() in (0, 1)
    finally:
        par_runner.close_env()


def test_random_donors_generation_and_padding(tmp_path):
    """MACAAdapter caches random_donors.json and pads wiped-out episodes to max_ep_len with dead steps."""
    args = _make_smac_args(tmp_path, token="test_donors", batch_size_run=2, n_samples=3)
    scheme = {
        "state": {"vshape": 120},
        "obs": {"vshape": 80, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (11,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    groups = {"agents": 5}
    MACAPPOLearner.extend_scheme(args, scheme)
    mac = controllers[args.mac](scheme, groups, args)
    logger = Logger(logging.getLogger("test_donors"))
    model = MACAPPOLearner(mac, scheme, logger, args)

    donor_path = Path(model.adapter.config.random_donor_bank)
    assert donor_path.exists()
    data = json.loads(donor_path.read_text())
    assert data["metadata"]["schema"] == "smac-uniform-avail-pre-action-v1"
    assert len(data["episodes"]) == 3

    # In-memory trajectories are padded to max_ep_len = 5
    assert len(model.adapter.pipeline.random_donor_trajectories) == 3
    for donor_traj in model.adapter.pipeline.random_donor_trajectories:
        assert len(donor_traj) == 5  # 5 agents
        for agent_steps in donor_traj:
            assert len(agent_steps) == args.episode_limit == 5


def test_battle_won_buffer_routing_and_eligibility(tmp_path):
    """battle_won=1 routes to win_buffer (ineligible), battle_won=0 routes to loss_buffer (eligible)."""
    args = _make_smac_args(tmp_path, token="test_routing", batch_size_run=2, n_samples=2)
    scheme = {
        "state": {"vshape": 120},
        "obs": {"vshape": 80, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (11,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    groups = {"agents": 5}
    preprocess = {"actions": ("actions_onehot", [OneHot(args.n_actions)])}
    MACAPPOLearner.extend_scheme(args, scheme)
    mac = controllers[args.mac](scheme, groups, args)
    logger = Logger(logging.getLogger("test_routing"))
    model = MACAPPOLearner(mac, scheme, logger, args)

    max_t = 4
    batch = EpisodeBatch(scheme, groups, 2, max_t, preprocess=preprocess)

    obs_data = torch.ones((2, max_t, 5, 80), dtype=torch.float32)
    state_data = torch.ones((2, max_t, 120), dtype=torch.float32)
    actions_data = torch.ones((2, max_t - 1, 5, 1), dtype=torch.int64)
    avail_data = torch.ones((2, max_t, 5, 11), dtype=torch.int32)
    reward_data = torch.tensor([[[1.0], [1.0], [1.0]], [[0.5], [0.5], [0.5]]], dtype=torch.float32)
    term_data = torch.zeros((2, max_t - 1, 1), dtype=torch.uint8)
    term_data[:, -1, 0] = 1
    filled_data = torch.ones((2, max_t, 1), dtype=torch.uint8)
    battle_won_data = torch.tensor([[1], [0]], dtype=torch.uint8)

    batch.update({"obs": obs_data, "state": state_data, "avail_actions": avail_data, "filled": filled_data}, ts=slice(None))
    batch.update({"actions": actions_data, "reward": reward_data, "terminated": term_data}, ts=slice(0, 3))
    batch.update({"battle_won": battle_won_data}, mark_filled=False)

    shaped = model.adapter.prepare(batch, t_env=0)
    assert shaped.shape == (2, 3, 5)

    # Win buffer has episode 0, loss buffer has episode 1
    assert len(model.adapter.pipeline.buffer.win_buffer) == 1
    assert len(model.adapter.pipeline.buffer.loss_buffer) == 1
    assert list(model.adapter.wins) == [1.0, 0.0]

    # Ledgers
    assert len(model.adapter.last_ledgers) == 2
    win_ledger = model.adapter.last_ledgers[0]
    loss_ledger = model.adapter.last_ledgers[1]
    assert win_ledger["battle_won"] is True
    assert win_ledger["scored"] is False  # Wins are ineligible when shape_wins=False
    assert loss_ledger["battle_won"] is False


def test_smac_maca_training_cycle_and_checkpoint_roundtrip(tmp_path):
    """Full SMAC MACA training cycle: regressor fits after 50 episodes, loss episodes scored, checkpoint round-trips."""
    args = _make_smac_args(tmp_path, token="test_full_cycle", batch_size_run=2, n_samples=4, fit_freq=10)
    args.maca["buffer_capacity"] = 60
    scheme = {
        "state": {"vshape": 120},
        "obs": {"vshape": 80, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (11,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    groups = {"agents": 5}
    preprocess = {"actions": ("actions_onehot", [OneHot(args.n_actions)])}
    MACAPPOLearner.extend_scheme(args, scheme)
    mac = controllers[args.mac](scheme, groups, args)
    logger = Logger(logging.getLogger("test_full_cycle"))
    model = MACAPPOLearner(mac, scheme, logger, args)

    max_t = 4
    # Run 26 batches of 2 episodes = 52 episodes (ep = 0..51, crossing fit threshold 50)
    for i in range(26):
        batch = EpisodeBatch(scheme, groups, 2, max_t, preprocess=preprocess)
        obs_data = torch.randn((2, max_t, 5, 80), dtype=torch.float32)
        state_data = torch.randn((2, max_t, 120), dtype=torch.float32)
        actions_data = torch.randint(0, 11, (2, max_t - 1, 5, 1), dtype=torch.int64)
        avail_data = torch.ones((2, max_t, 5, 11), dtype=torch.int32)
        reward_data = torch.tensor([[[1.0], [0.5], [0.2]], [[0.1], [0.1], [0.0]]], dtype=torch.float32)
        term_data = torch.zeros((2, max_t - 1, 1), dtype=torch.uint8)
        term_data[:, -1, 0] = 1
        filled_data = torch.ones((2, max_t, 1), dtype=torch.uint8)
        battle_won_data = torch.tensor([[1], [0]], dtype=torch.uint8)

        batch.update({"obs": obs_data, "state": state_data, "avail_actions": avail_data, "filled": filled_data}, ts=slice(None))
        batch.update({"actions": actions_data, "reward": reward_data, "terminated": term_data}, ts=slice(0, 3))
        batch.update({"battle_won": battle_won_data}, mark_filled=False)
        model.adapter.prepare(batch, t_env=i * 10)

    assert model.adapter.episodes == 52
    assert model.adapter.pipeline.fit_version > 0

    loss_ledger = model.adapter.last_ledgers[1]
    assert loss_ledger["battle_won"] is False
    assert loss_ledger["scored"] is True
    assert loss_ledger["donor_source"] == "uniform_random_bank"
    assert len(loss_ledger["applied_credit"]) == 5
    assert all(np.isfinite(loss_ledger["applied_credit"]))

    # Test save_models and load_models
    model_save_dir = tmp_path / "models"
    model_save_dir.mkdir(parents=True, exist_ok=True)
    model.save_models(str(model_save_dir))

    # Verify state_dict contains wins
    state = model.adapter.state_dict()
    assert "wins" in state
    assert len(state["wins"]) == 52

    # Instantiate fresh model and load
    model_loaded = MACAPPOLearner(mac, scheme, logger, args)
    model_loaded.load_models(str(model_save_dir))
    assert model_loaded.adapter.episodes == 52
    assert list(model_loaded.adapter.wins) == list(model.adapter.wins)
    assert model_loaded.adapter.pipeline.fit_version == model.adapter.pipeline.fit_version


def test_smac_maca_launcher_jobs_and_schedule(tmp_path):
    """run_smac_maca.py builds dense+sparse splice cumulative_value_mean jobs and parses schedules."""
    from datetime import datetime
    import subprocess
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_smac_maca as launcher

    assert launcher.parse_duration_seconds("90m") == 5400.0
    assert launcher.parse_duration_seconds("2h30m") == 9000.0
    now = datetime(2026, 11, 5, 18, 30, 0)
    assert launcher.parse_start_at("23:15", now=now) == datetime(2026, 11, 5, 23, 15, 0)
    assert launcher.parse_start_at("02:00", now=now) == datetime(2026, 11, 6, 2, 0, 0)

    args = SimpleNamespace(
        maps=["3m", "2s3z"],
        reward_modes=["dense", "sparse"],
        seeds=list(launcher.DEFAULT_SEEDS),
        dense_steps=2050000,
        sparse_steps=4000000,
        steps=None,
        smoke=False,
        device="cpu",
        beta=0.1,
        beta_threshold=-0.01,
        beta_ramp=0.35,
        score_kind="cumulative_value_mean",
        counterfactual_mode="splice",
        return_sign_switch=False,
        reward_standardization="environment",
    )
    jobs = launcher.maca_jobs(args)
    assert len(jobs) == 16
    assert len({j["key"] for j in jobs}) == 16
    dense = [j for j in jobs if j["reward_mode"] == "dense"]
    sparse = [j for j in jobs if j["reward_mode"] == "sparse"]
    assert len(dense) == 8 and all(j["budget_steps"] == 2050000 for j in dense)
    assert len(sparse) == 8 and all(j["budget_steps"] == 4000000 for j in sparse)
    for j in jobs:
        cfg = j["config"]
        assert cfg["learner"] == "maca_ppo_learner"
        assert cfg["maca"]["counterfactual_mode"] == "splice"
        assert cfg["maca"]["score_kind"] == "cumulative_value_mean"
        assert cfg["maca"]["return_sign_switch"] is False
        assert cfg["env_args"]["game_version"] == "4.10"
        if j["reward_mode"] == "sparse":
            assert cfg["env_args"]["reward_sparse"] is True
            assert cfg["env_args"]["reward_scale"] is False

    result = subprocess.run(
        [str(ROOT / "scripts/run_smac_maca.sh"), "--dry-run", "--delay", "2h"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    assert "16 MACA runs" in result.stdout
    assert "# Scheduled delay: 7200s" in result.stdout
    assert result.stdout.count("--config=maca_mappo_smac") == 16


def test_smac_wrapper_seed_and_reset_compatibility():
    """SMACWrapper.reset(seed=...) does not fail on StarCraft2Env.seed(self) zero-arg getter."""
    from envs.smac_wrapper import SMACWrapper

    class DummySC2Env:
        def __init__(self):
            self._seed = 42

        def seed(self):
            # StarCraft2Env.seed takes 0 arguments beyond self!
            return self._seed

        def reset(self):
            return [np.zeros(4)], np.zeros(8)

    wrapper = object.__new__(SMACWrapper)
    wrapper.env = DummySC2Env()
    assert wrapper.seed() == 42
    assert wrapper.seed(99) == 99
    assert wrapper.env._seed == 99
    obs, state = wrapper.reset(seed=123)
    assert wrapper.env._seed == 123
    assert len(obs) == 1


def test_smac_wrapper_kill_only_reward():
    """reward_kill_only pays death_value per new enemy kill + win bonus, scaled so a flawless win sums to 20."""
    from envs.smac_wrapper import SMACWrapper

    class DummyEnv:
        n_enemies, reward_death_value, reward_win, reward_defeat = 3, 10, 200, 0
        reward_scale, reward_scale_rate, defeat_counted = True, 20, False

        def __init__(self):
            self.script = []

        def step(self, actions):
            return self.script.pop(0)

        def get_obs(self):
            return []

        def reset(self):
            return [], None

    wrapper = object.__new__(SMACWrapper)
    wrapper.env = DummyEnv()
    wrapper.reward_kill_only = True
    wrapper.reset()
    # Dense reward 5.0 (damage only) -> 0; one kill -> 10; two kills + win -> 20 + 200.
    wrapper.env.script = [
        (5.0, False, {"dead_enemies": 0, "battle_won": False}),
        (7.0, False, {"dead_enemies": 1, "battle_won": False}),
        (9.0, True, {"dead_enemies": 3, "battle_won": True}),
    ]
    scale = (3 * 10 + 200) / 20
    rewards = [wrapper.step([0])[1] for _ in range(3)]
    assert rewards == pytest.approx([0.0, 10 / scale, 220 / scale])
    assert sum(rewards) == pytest.approx(20.0)
    # Counter resets between episodes.
    wrapper.reset()
    wrapper.env.script = [(1.0, False, {"dead_enemies": 1, "battle_won": False})]
    assert wrapper.step([0])[1] == pytest.approx(10 / scale)


def test_smac_killreward_launcher_jobs():
    """Kill-only launcher queues mappo, qmix, maca, coma (algorithm-major) with kill-only reward and MACA overrides."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_smac_killreward as launcher

    args = SimpleNamespace(algorithms=["mappo", "qmix", "maca", "coma"], maps=["3m", "2s3z"],
                           seeds=[1587, 2398, 2875, 3370], steps=5000000, smoke=False, device="cpu",
                           beta=0.1, beta_threshold=-0.01, beta_ramp=0.35, score_kind="cumulative_value_mean")
    jobs = launcher.killreward_jobs(args)
    assert len(jobs) == 32 and len({j["key"] for j in jobs}) == 32
    order = [j["method"] for j in jobs]
    assert order == ["mappo"] * 8 + ["qmix"] * 8 + ["maca_mappo_smac"] * 8 + ["coma"] * 8
    for j in jobs:
        cfg = j["config"]
        assert cfg["env_args"]["reward_kill_only"] is True
        assert cfg["env_args"]["reward_sparse"] is False
        assert cfg["t_max"] == 5000000
        if j["method"] == "maca_mappo_smac":
            assert cfg["maca"]["beta"] == 0.1 and cfg["maca"]["beta_ramp"] == 0.35
            assert cfg["maca"]["beta_threshold"] == -0.01
            assert cfg["maca"]["counterfactual_mode"] == "splice"
            assert cfg["maca"]["score_kind"] == "cumulative_value_mean"

    # Also verify 8m and 3s5z with the three primary algorithms.
    args_8m_3s5z = SimpleNamespace(algorithms=["mappo", "qmix", "maca"], maps=["8m", "3s5z"],
                                   seeds=[1587, 2398, 2875, 3370], steps=5000000, smoke=False, device="cpu",
                                   beta=0.1, beta_threshold=-0.01, beta_ramp=0.35, score_kind="cumulative_value_mean")
    jobs_8m_3s5z = launcher.killreward_jobs(args_8m_3s5z)
    assert len(jobs_8m_3s5z) == 24 and len({j["key"] for j in jobs_8m_3s5z}) == 24
    assert [j["map"] for j in jobs_8m_3s5z[:8]] == ["8m"] * 4 + ["3s5z"] * 4


def test_smaclite_wrapper_kill_only_reward():
    """SMACliteWrapper reward_kill_only pays REWARD_KILL per new enemy kill + REWARD_WIN, summing to 20 on win."""
    from envs.smaclite_wrapper import SMACliteWrapper

    class DummyUnwrapped:
        n_enemies = 5
        enemies = {0: object(), 1: object(), 2: object(), 3: object(), 4: object()}

    class DummyGymEnv:
        def __init__(self):
            self.unwrapped = DummyUnwrapped()
            self.script = []

        def step(self, actions):
            alive_enemies, dense_reward, terminated, truncated, info = self.script.pop(0)
            self.unwrapped.enemies = {i: object() for i in range(alive_enemies)}
            return [], dense_reward, terminated, truncated, info

        def reset(self, seed=None, options=None):
            self.unwrapped.enemies = {i: object() for i in range(self.unwrapped.n_enemies)}
            return [], {"battle_won": False}

    wrapper = object.__new__(SMACliteWrapper)
    wrapper.env = DummyGymEnv()
    wrapper.reward_kill_only = True
    wrapper.reset()
    # 5 enemies: 0 kills (damage only) -> 0; 2 kills -> 20; 3 kills + win -> 30 + 200.
    wrapper.env.script = [
        (5, 3.5, False, False, {"battle_won": False}),
        (3, 8.0, False, False, {"battle_won": False}),
        (0, 12.0, True, False, {"battle_won": True}),
    ]
    scale = (5 * 10 + 200) / 20.0
    rewards = [wrapper.step([1, 1, 1, 1, 1])[1] for _ in range(3)]
    assert rewards == pytest.approx([0.0, 20.0 / scale, 230.0 / scale])
    assert sum(rewards) == pytest.approx(20.0)
    # Counter resets between episodes.
    wrapper.reset()
    wrapper.env.script = [(4, 2.0, False, False, {"battle_won": False})]
    assert wrapper.step([1, 1, 1, 1, 1])[1] == pytest.approx(10.0 / scale)


def test_smaclite_killreward_launcher_jobs():
    """SMAClite kill-only launcher queues mappo, qmix, maca across 2s3z and 3s5z with C++ RVO2 and kill-only reward."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_smaclite_killreward as launcher

    args = SimpleNamespace(algorithms=["mappo", "qmix", "maca"], maps=["2s3z", "3s5z"],
                           seeds=[1587, 2398, 2875, 3370], steps=5000000, smoke=False, device="cpu",
                           beta=0.1, beta_threshold=-0.01, beta_ramp=0.35, score_kind="cumulative_value_mean")
    jobs = launcher.killreward_jobs(args)
    assert len(jobs) == 24 and len({j["key"] for j in jobs}) == 24
    order = [j["method"] for j in jobs]
    assert order == ["mappo"] * 8 + ["qmix"] * 8 + ["maca_mappo_smac"] * 8
    for j in jobs:
        cfg = j["config"]
        assert cfg["env"] == "smaclite"
        assert cfg["env_args"]["use_cpp_rvo2"] is True
        assert cfg["env_args"]["reward_kill_only"] is True
        assert cfg["t_max"] == 5000000
        if j["method"] == "maca_mappo_smac":
            assert cfg["maca"]["beta"] == 0.1 and cfg["maca"]["beta_ramp"] == 0.35
            assert cfg["maca"]["beta_threshold"] == -0.01
            assert cfg["maca"]["counterfactual_mode"] == "splice"
            assert cfg["maca"]["score_kind"] == "cumulative_value_mean"




