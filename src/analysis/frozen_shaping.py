"""Read-only MACA credit inference at a fixed checkpoint state.

Mirrors ``MACAAdapter.prepare`` + ``CreditPipeline.process`` for the online
random-donor splice-mixer controls (Pipeline 5 with occupancy goals) without
storing episodes, fitting the mixer, updating the running credit scale, the
return window or score statistics. Donor sampling uses a local generator.
Other pipeline modes raise instead of being approximated.
"""

import numpy as np
import torch as th

from maca.credit_pipelines import (
    StdScaledScorer, occupancy_goal_context, shaping_eligible,
)
from maca.config import has_limited_sight
from modules.maca_adapter import state_from_observations

def _mixer_min_episodes():
    from maca import credit_pipelines
    return credit_pipelines.MIXER_MIN_EPISODES


def check_supported(adapter):
    p, c = adapter.pipeline, adapter.config
    if adapter.limited_sight or has_limited_sight(c.env_name):
        raise NotImplementedError("Frozen inference currently supports full-sight LBF controls")
    if not (p.mixer and c.occupancy_goal_input) or c.terminal_goal_input:
        raise NotImplementedError("Frozen inference supports the splice-mixer occupancy-goal pipeline only")
    if p.action_replay_mixer_cf or p.reset_oracle_mixer_cf:
        raise NotImplementedError("Action-replay / reset-oracle mixer CF is not supported")
    if getattr(p, "intrinsic_signal", "cf_credit") != "cf_credit":
        raise NotImplementedError("Frozen inference analyses CF-credit controls only")
    if donor_trajectories(p) is None:
        raise ValueError("Checkpoint has no donor trajectories")


def donor_trajectories(pipeline):
    """Donor bank training would use: the shaper's list once set, else the pipeline's random bank.

    Training assigns ``shaper._loss_trajs`` only on its first ``process`` call, so a step-0
    snapshot has it unset although the identical bank is already loaded on the pipeline.
    """
    donors = pipeline.shaper._loss_trajs
    return donors if donors is not None else pipeline.random_donor_trajectories


def episode_inputs(adapter, batch, b):
    """Native trajectories/states/rewards for episode ``b`` exactly as ``prepare`` builds them."""
    c = adapter.config
    filled = batch["filled"][b, :, 0].detach().cpu().numpy()
    count = int(filled.sum())
    if count < 2 or not np.array_equal(filled, np.r_[np.ones(count), np.zeros(len(filled) - count)]):
        raise ValueError("Analysis requires complete contiguous episodes and their final observation")
    length = count - 1
    if length > c.max_ep_len or bool(batch["terminated"][b, :length - 1].any()):
        raise ValueError("Invalid episode boundary")
    obs = batch["obs"][b, :count].detach().cpu().numpy()
    actions = batch["actions"][b, :length, :, 0].detach().cpu().numpy()
    states = [state_from_observations(o, c) for o in obs]
    trajectories = [[(obs[t, i].copy(), int(actions[t, i])) for t in range(length)]
                    for i in range(c.n_agents)]
    rewards = batch["reward"][b, :length, 0].detach().cpu().numpy()
    return trajectories, states, rewards, length


class FrozenCredit:
    """Checkpoint-fixed credit computation; holds no reference that it mutates."""

    def __init__(self, adapter, seed):
        check_supported(adapter)
        self.adapter = adapter
        self.rng = np.random.default_rng(int(seed))
        p, c = adapter.pipeline, adapter.config
        self.running_avg = float(np.mean(adapter.returns)) if len(adapter.returns) else 0.0
        self.fraction = (float(self.running_avg > c.beta_threshold) if c.beta_ramp == 0 else
                         float(np.clip((self.running_avg - c.beta_threshold) / c.beta_ramp, 0, 1)))
        self.weight = c.beta * self.fraction
        losses, wins = list(p.buffer.loss_buffer), list(p.buffer.win_buffer)
        enough = len(wins) + len(losses) >= _mixer_min_episodes()
        ready = adapter.episodes >= c.warmup_episodes and enough and getattr(p.density, "_is_fitted", False)
        if p.random_bank is not None:
            ready = ready and self.running_avg > c.beta_threshold
        self.ready = bool(ready)
        self.available = bool(p.random_bank is not None or losses)
        self.scale = p.shaper.running_max_abs
        self.scoring_reducer = (StdScaledScorer(p.reducer, p.score_divisor)
                                if p.score_std_scaling else p.reducer)

    def summary(self):
        return {"running_return": self.running_avg, "ramp_fraction": self.fraction,
                "effective_weight": self.weight, "ready": self.ready, "available": self.available,
                "running_scale": self.scale, "fit_version": self.adapter.pipeline.fit_version,
                "score_divisor": self.adapter.pipeline.score_divisor}

    def credit(self, trajectories, states, final_state, rewards):
        """Normalized per-agent credit and a small record; zeros when shaping is skipped."""
        p, c = self.adapter.pipeline, self.adapter.config
        env_return = float(np.sum(rewards))
        eligible = shaping_eligible(c, env_return, final_state)
        record = {"eligible": eligible, "scored": False, "env_return": env_return}
        if not (eligible and self.ready and self.available):
            record["skip_reason"] = ("episode_ineligible" if not eligible else
                                     "scorer_not_ready" if not self.ready else "no_loss_donors")
            return np.zeros(c.n_agents), record
        signatures = p.encoder.encode_per_agent(trajectories, c.n_agents, c)
        goal = occupancy_goal_context(states, final_state, c)
        joint = np.concatenate([*signatures, goal])
        donors = donor_trajectories(p)
        indices = self.rng.choice(len(donors), size=min(c.n_samples, len(donors)), replace=False)
        cf = [np.concatenate([p.shaper._construct_counterfactual_signature_for_loss_idx(
                  trajectories, ego, idx, p.encoder, c, agent_signatures=signatures), goal])
              for ego in range(c.n_agents) for idx in indices]
        values = self.scoring_reducer.transform(np.vstack([joint, *cf])).reshape(-1)
        factual = float(values[0])
        samples = values[1:].reshape(c.n_agents, len(indices))
        raw = factual - samples.mean(axis=1)
        scale = self.scale if self.scale is not None else max(1.0, float(np.max(np.abs(raw))))
        credit = raw / max(1e-8, scale)
        if p.shaper.clip_val is not None:
            credit = np.clip(credit, -p.shaper.clip_val, p.shaper.clip_val)
        record.update(scored=True, factual_score=factual, raw_credit=raw.tolist(),
                      normalized_credit=credit.tolist(), running_scale=scale)
        return credit, record

    def intrinsic_rewards(self, batch):
        """[B, T, n] raw-unit intrinsic rewards (uniform spreading) and per-episode records."""
        c = self.adapter.config
        out = th.zeros((batch.batch_size, batch.max_seq_length - 1, c.n_agents), dtype=th.float64)
        records = []
        for b in range(batch.batch_size):
            trajectories, states, rewards, length = episode_inputs(self.adapter, batch, b)
            credit, record = self.credit(trajectories, states[:-1], states[-1], rewards)
            for i in range(c.n_agents):
                spread = self.adapter.pipeline.shaper.spread_reward(
                    np.zeros(length), float(credit[i]), mode="uniform", dynamic_beta=self.weight)
                out[b, :length, i] = th.as_tensor(spread, dtype=th.float64)
            record.update(episode_length=length, applied_credit=(credit * self.weight).tolist(),
                          final_food_remaining=int(np.count_nonzero(states[-1]["food_grid"])))
            records.append(record)
        return out, records
