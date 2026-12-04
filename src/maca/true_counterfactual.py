"""Native joint rollouts with random ego actions and reactive MAPPO teammates."""

import atexit
import json
import gymnasium as gym
import numpy as np
import torch

from .action_replay import reconstruct_initial_board
from .credit_pipelines import observations_from_state
from .trajectory_logging import capture_lbf_state

_SMAC_ENVS = {}


def _close_smac_envs():
    while _SMAC_ENVS:
        _, env = _SMAC_ENVS.popitem()
        try:
            env.close()
        except Exception:
            pass


atexit.register(_close_smac_envs)


def _get_smac_env(config):
    key = (config.smac_env, json.dumps(config.smac_env_args, sort_keys=True), int(config.seed))
    env = _SMAC_ENVS.get(key)
    if env is None:
        from envs import REGISTRY as env_REGISTRY, register_smac, register_smacv2
        if config.smac_env == "sc2":
            register_smac()
        elif config.smac_env == "sc2v2":
            register_smacv2()
        env_kwargs = dict(config.smac_env_args)
        env_kwargs["seed"] = int(config.seed) + 5_000_003
        env_kwargs["common_reward"] = True
        env_kwargs["reward_scalarisation"] = "sum"
        env = env_REGISTRY[config.smac_env](**env_kwargs)
        _SMAC_ENVS[key] = env
    return env


@torch.no_grad()
def _smac_true_counterfactual_scores(config, mac, rng, scorer, samples=3):
    device = next(iter(mac.parameters())).device
    np_state, torch_state = np.random.get_state(), torch.random.get_rng_state()
    scores, returns, simulator_steps = [], [], 0
    try:
        env = _get_smac_env(config)
        eye = torch.eye(config.n_agents, device=device) if mac.args.obs_agent_id else None
        for ego in range(config.n_agents):
            agent_scores, agent_returns = [], []
            for _ in range(samples):
                if config.smac_env in {"sc2", "sc2v2"}:
                    env.reset()
                    base_env = getattr(env.env, "env", env.env)
                    if getattr(base_env, "_episode_count", 0) == 0:
                        base_env._episode_count = 1
                else:
                    env.reset(seed=int(rng.integers(2**31 - 1)))
                hidden = mac.agent.init_hidden().expand(config.n_agents, -1).clone()
                states, rewards = [], []
                for _ in range(config.max_ep_len):
                    obs = env.get_obs()
                    critic_state = np.asarray(env.get_state(), dtype=np.float32).copy()
                    avail = np.asarray(env.get_avail_actions())
                    states.append({"critic_state": critic_state})
                    inputs = torch.as_tensor(np.asarray(obs, dtype=np.float32), dtype=torch.float32, device=device)
                    if eye is not None:
                        inputs = torch.cat((inputs, eye), dim=1)
                    logits, hidden = mac.agent(inputs, hidden)
                    if getattr(mac.args, "mask_before_softmax", True):
                        avail_t = torch.as_tensor(avail, device=device)
                        logits = logits.clone()
                        logits[avail_t == 0] = -1e10
                    probabilities = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
                    actions = []
                    for j, p in enumerate(probabilities):
                        legal = np.flatnonzero(avail[j])
                        if len(legal) == 0:
                            raise ValueError(f"SMAC agent {j} has no legal actions")
                        if j == ego:
                            actions.append(int(rng.choice(legal)))
                        else:
                            masked_p = p * (avail[j] > 0)
                            total_p = masked_p.sum()
                            if total_p > 0 and np.isfinite(total_p):
                                actions.append(int(rng.choice(config.action_dim, p=masked_p / total_p)))
                            else:
                                actions.append(int(rng.choice(legal)))
                    _, reward, terminated, truncated, _ = env.step(actions)
                    rewards.append(float(np.sum(reward)))
                    simulator_steps += 1
                    if bool(np.all(terminated)) or bool(np.all(truncated)):
                        break
                agent_scores.append(float(scorer(states, rewards)))
                agent_returns.append(float(sum(rewards)))
            scores.append(agent_scores)
            returns.append(agent_returns)
    finally:
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
    if not np.isfinite(scores).all():
        raise ValueError("True CF produced nonfinite trajectory scores")
    return scores, returns, simulator_steps


@torch.no_grad()
def true_counterfactual_scores(config, initial_state, mac, rng, scorer, samples=3):
    """Score `samples` independent full joint trajectories per replaced agent.

    Actor hidden state is local to each rollout. The training controller's hidden
    tensor and its autograd graph are never touched. All sampling uses the
    checkpointed oracle RNG, inside the adapter's isolated training RNG context.
    """
    if mac is None or samples < 1 or mac.args.obs_last_action:
        raise ValueError("True CF needs a current policy, positive samples, and observation-only actors")
    if getattr(config, "env_family", "lbf") == "smac":
        return _smac_true_counterfactual_scores(config, mac, rng, scorer, samples=samples)
    device = next(iter(mac.parameters())).device
    expected_obs = np.asarray(observations_from_state(initial_state, config))
    env = gym.make(config.env_name)
    scores, returns, simulator_steps = [], [], 0
    try:
        for ego in range(config.n_agents):
            agent_scores, agent_returns = [], []
            for _ in range(samples):
                obs = reconstruct_initial_board(
                    env, {**initial_state, "step": 0}, seed=int(rng.integers(2**32)))
                if not np.array_equal(np.asarray(obs), expected_obs):
                    raise ValueError("True CF initial observations differ from factual observations")
                hidden = mac.agent.init_hidden().expand(config.n_agents, -1).clone()
                states, rewards = [], []
                for _ in range(config.max_ep_len):
                    states.append(capture_lbf_state(env))
                    inputs = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device)
                    if mac.args.obs_agent_id:
                        inputs = torch.cat((inputs, torch.eye(config.n_agents, device=device)), dim=1)
                    logits, hidden = mac.agent(inputs, hidden)
                    probabilities = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
                    # Gymma exposes all six requested actions, including native
                    # invalid actions that LBF turns into NONE; match that policy.
                    actions = [int(rng.integers(config.action_dim)) if j == ego else
                               int(rng.choice(config.action_dim, p=p / p.sum()))
                               for j, p in enumerate(probabilities)]
                    obs, reward, terminated, truncated, _ = env.step(actions)
                    rewards.append(float(sum(reward)))
                    simulator_steps += 1
                    if bool(np.all(terminated)) or bool(np.all(truncated)):
                        break
                agent_scores.append(float(scorer(states, rewards)))
                agent_returns.append(float(sum(rewards)))
            scores.append(agent_scores)
            returns.append(agent_returns)
    finally:
        env.close()
    if not np.isfinite(scores).all():
        raise ValueError("True CF produced nonfinite trajectory scores")
    return scores, returns, simulator_steps
