"""Partial-sight transport, global representations, online scoring and legacy parity."""

import copy
import logging

import numpy as np
import pytest
import torch

from components.transforms import OneHot
from controllers import REGISTRY as controllers
from envs.gymma import GymmaWrapper
from learners.maca_ppo_learner import MACAPPOLearner
from maca.config import MACAConfig
from maca.credit_pipelines import observations_from_state
from modules.maca_adapter import state_from_board, state_from_observations
from runners.parallel_runner import ParallelRunner
from test_maca_integration import arguments, learner, rollout_batch
from utils.logging import Logger


@pytest.mark.parametrize("global_state", [False, True])
@pytest.mark.parametrize("task", ["2s-8x8-2p-2f-coop", "2s-10x10-3p-3f"])
def test_partial_runner_mixer_update_and_checkpoint(tmp_path, task, global_state):
    args = arguments(tmp_path, shared=True, token=f"{task}-{global_state}")
    args.env_args["key"] = f"lbforaging:Foraging-{task}-v3"
    if global_state:
        args.env_args["global_state"] = True
    c = MACAConfig.from_env_name(args.env_args["key"])
    args.n_agents, args.state_shape = c.n_agents, c.n_agents * c.obs_dim_flat
    args.learner, args.use_cuda = "maca_ppo_learner", False
    args.batch_size_run = args.batch_size = args.buffer_size = 2
    args.test_nepisode = 2
    args.maca.update(shape_wins=True, beta_threshold=-1., beta_ramp=0.)
    scheme = {
        "state": {"vshape": args.state_shape},
        "obs": {"vshape": c.obs_dim_flat, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (6,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    MACAPPOLearner.extend_scheme(args, scheme)
    logger = Logger(logging.getLogger("partial-test"))
    runner = ParallelRunner(args, logger)
    try:
        groups = {"agents": c.n_agents}
        preprocess = {"actions": ("actions_onehot", [OneHot(6)])}
        mac = controllers[args.mac](scheme, groups, args)
        runner.setup(scheme, groups, preprocess, mac)
        with torch.no_grad():
            batch = runner.run()
        # Includes pre-action boards and the final observation, in both train/test.
        assert batch["filled"].sum() == 10
        with torch.no_grad():
            evaluation = runner.run(test_mode=True)
        assert evaluation["maca_board"].shape == batch["maca_board"].shape
    finally:
        runner.close_env()
        for process in runner.ps:
            process.join(timeout=5)
            assert not process.is_alive()
    model = MACAPPOLearner(mac, scheme, logger, args)
    model.adapter.prepare(batch, 0)
    records = list(model.adapter.pipeline.buffer.loss_buffer) + list(model.adapter.pipeline.buffer.win_buffer)
    with torch.no_grad():
        direct = model.critic(batch)[:, :-1, :, 0].mean(-1).numpy()
    for b, record in enumerate(sorted(records, key=lambda r: r.episode)):
        np.testing.assert_allclose(model.adapter.pipeline.frozen.values(record.states), direct[b], atol=1e-7)
        for t, state in enumerate(record.states):
            global_obs = observations_from_state(state, c)
            if global_state:
                # Critic input is the true global state; scoring reconstructs it from the board.
                assert "critic_obs" not in state
                np.testing.assert_array_equal(batch["state"][b, t].numpy(), np.concatenate(global_obs))
                assert not np.array_equal(batch["state"][b, t].numpy(), batch["obs"][b, t].numpy().ravel())
            else:
                np.testing.assert_array_equal(state["critic_obs"], batch["obs"][b, t].numpy())
            for agent in range(c.n_agents):
                np.testing.assert_array_equal(record.raw_trajectories[agent][t][0], global_obs[agent])
        signature = model.adapter.pipeline.encoder.encode_per_agent(record.raw_trajectories, c.n_agents, c)
        for agent, sig in enumerate(signature):
            expected = np.zeros((c.grid_size, c.grid_size, 6), dtype=np.float32)
            for t, state in enumerate(record.states):
                y, x = state["players"][agent]["position"]
                expected[y, x, int(batch["actions"][b, t, agent, 0])] += .25
            np.testing.assert_array_equal(sig, expected.ravel())
    # Reach the real fit threshold; use actual mixer predictions for splice credit.
    for step in range(25):
        model.adapter.prepare(batch, step + 1)
    assert model.adapter.pipeline.fit_version > 0
    assert all(row["scored"] for row in model.adapter.last_ledgers)
    assert any(abs(x) > 0 for row in model.adapter.last_ledgers for x in row["raw_credit"])
    before = [p.detach().clone() for p in model.mac.parameters()]
    model.train(batch, 110, 52)
    assert any(not torch.equal(a, b) for a, b in zip(before, model.mac.parameters()))
    assert all(torch.isfinite(p).all() for p in model.critic.parameters())
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    model.save_models(checkpoint)
    restored_args = copy.deepcopy(args)
    restored_args.unique_token += "-restored"
    restored = learner(restored_args, batch)
    restored.load_models(checkpoint)
    torch.testing.assert_close(model.adapter.prepare(batch, 120), restored.adapter.prepare(batch, 120), rtol=0, atol=0)
    if global_state:
        return
    incomplete = dict(records[0].states[0])
    del incomplete["critic_obs"]
    with pytest.raises(ValueError, match="recorded observations"):
        model.adapter.pipeline.frozen.values([incomplete])


def test_global_board_roundtrip_and_hidden_food(tmp_path):
    for prefix in ("", "2s-"):
        env = GymmaWrapper(key=f"lbforaging:Foraging-{prefix}8x8-2p-2f-coop-v3",
                          time_limit=4, pretrained_wrapper=None, seed=1587,
                          common_reward=True, reward_scalarisation="sum")
        try:
            obs, _ = env.reset(seed=1587)
            c = MACAConfig.from_env_name(env._env.spec.id)
            state = state_from_board(env.get_maca_board(), obs, c)
            np.testing.assert_array_equal(state["food_grid"], env._env.unwrapped.field)
            np.testing.assert_array_equal(env.get_state(), np.concatenate(obs))
            if not prefix:
                legacy = state_from_observations(obs, c)
                np.testing.assert_array_equal(state["food_grid"], legacy["food_grid"])
                assert state["players"] == legacy["players"]
                np.testing.assert_array_equal(observations_from_state(state, c), obs)
            else:
                assert not np.array_equal(observations_from_state(state, c), obs)
                # Unseen food remains present in the central representation.
                assert np.count_nonzero(state["food_grid"]) == 2
                assert any(np.count_nonzero(np.asarray(o)[:6].reshape(2, 3)[:, 2]) < 2 for o in obs)
        finally:
            env.close()


def test_full_sight_scheme_and_existing_batches_unchanged(tmp_path):
    args = arguments(tmp_path, shared=True)
    scheme = copy.deepcopy(rollout_batch(args).scheme)
    expected = copy.deepcopy(scheme)
    MACAPPOLearner.extend_scheme(args, scheme)
    assert scheme == expected
    batch = rollout_batch(args)
    model = learner(args, batch)
    assert not model.adapter.limited_sight
    assert "maca_board" not in batch.scheme
    assert torch.isfinite(model.adapter.prepare(batch, 0)).all()
