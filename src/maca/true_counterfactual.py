"""Native joint rollouts with random ego actions and reactive MAPPO teammates."""

import gymnasium as gym
import numpy as np
import torch

from .action_replay import reconstruct_initial_board
from .credit_pipelines import observations_from_state
from .trajectory_logging import capture_lbf_state


@torch.no_grad()
def true_counterfactual_scores(config, initial_state, mac, rng, scorer, samples=3):
    """Score `samples` independent full joint trajectories per replaced agent.

    Actor hidden state is local to each rollout. The training controller's hidden
    tensor and its autograd graph are never touched. All sampling uses the
    checkpointed oracle RNG, inside the adapter's isolated training RNG context.
    """
    if mac is None or samples < 1 or mac.args.obs_last_action:
        raise ValueError("True CF needs a current policy, positive samples, and observation-only actors")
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
