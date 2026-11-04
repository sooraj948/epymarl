"""Gradient alignment of MACA's injected rewards with environmental policy gradients at one checkpoint.

Primary (Monte Carlo, raw environment units, no outer gamma^t):
    g(A) = N^-1 sum_e sum_{i,t valid} grad log pi(a|h) A
    A_env = G_env - B,  A_shaped = G_shaped - B,  Delta = G_shaped - G_env
B is a frozen vanilla critic in raw units (sigma V^z + mu H_t, fixed time limit L).
g_env comes from an independent reference pool; g_delta from the intrinsic pool.

Supplementary (PPO, policy reward coordinates, epoch one, ratio = 1):
shaped n-step advantages use the checkpoint's own critic/target critic; environmental
n-step advantages use the vanilla critic. Effective directions apply the learner's
global-norm clipping per learner batch (the batch size the learner actually clips).
"""

from hashlib import sha256
import copy
import math
from types import SimpleNamespace

import numpy as np
import torch as th

from modules.critics import REGISTRY as critic_registry
from runners import REGISTRY as r_REGISTRY
from modules.maca_adapter import state_from_observations
from learners.teacher_checkpoint import metadata as teacher_metadata

from . import gradient_alignment as ga
from .checkpoint_stack import file_sha256, model_fingerprint, seeded
from .frozen_shaping import FrozenCredit

DEFINITIONS = ("mc_delta", "mc_shaped_total", "ppo_delta", "ppo_env_within", "ppo_effective_delta")
TEACHER_TASK_KEYS = ("env", "env_args", "gamma", "n_agents", "n_actions", "common_reward", "reward_scalarisation")


def stream_seed(master, *parts):
    text = "|".join(str(p) for p in (master, *parts))
    return int.from_bytes(sha256(text.encode()).digest()[:4], "little") & 0x7FFFFFFF


def load_reference_teacher(path, stack):
    """Frozen vanilla critic for a fixed (declared) seed, validated against the task, not the actor seed."""
    payload = th.load(path, map_location="cpu", weights_only=True)
    meta = payload["metadata"]
    args = stack.args
    expected = teacher_metadata(args, stack.learner.critic)
    for key in TEACHER_TASK_KEYS:
        if meta[key] != expected[key]:
            raise ValueError(f"Teacher {key} {meta[key]!r} does not match the analysed run {expected[key]!r}")
    if meta["standardise_returns"]:
        raise ValueError("Return-normalized teachers need a saved inverse transform")
    teacher_args = copy.copy(args)
    for key in ("critic_type", "hidden_dim", "obs_last_action", "obs_individual_obs"):
        setattr(teacher_args, key, meta[key])
    critic = critic_registry[meta["critic_type"]](stack.scheme, teacher_args)
    critic.load_state_dict(payload["critic"], strict=True)
    critic.eval().requires_grad_(False)
    mean, std = 0.0, 1.0
    if meta["standardise_rewards"]:
        moments = payload["reward_normalization"]
        if moments is None:
            raise ValueError("Teacher trained on standardized rewards is missing its moments")
        mean, std = float(th.as_tensor(moments["mean"]).item()), float(th.as_tensor(moments["var"]).sqrt().item())
        if not (std > 0 and math.isfinite(mean) and math.isfinite(std)):
            raise ValueError("Invalid teacher reward moments")
    return SimpleNamespace(critic=critic, mean=mean, std=std, seed=meta["seed"], path=str(path),
                           sha256=file_sha256(path), standardised=bool(meta["standardise_rewards"]))


def make_runner(stack, env_seed):
    args = copy.copy(stack.args)
    args.env_args = dict(stack.args.env_args, seed=int(env_seed))
    runner = r_REGISTRY[args.runner](args=args, logger=stack.logger)
    runner.setup(scheme=stack.runner.scheme, groups=stack.runner.groups,
                 preprocess=stack.runner.preprocess, mac=stack.mac)
    return runner


def collect(stack, n_episodes, env_seed, torch_seed):
    """Complete on-policy episodes with stochastic categorical sampling (test_mode=False)."""
    runner = make_runner(stack, env_seed)
    batches = []
    try:
        with seeded(torch_seed), th.no_grad():
            while sum(b.batch_size for b in batches) < n_episodes:
                batches.append(runner.run(test_mode=False))
    finally:
        runner.close_env()
    return batches


def final_food_remaining(adapter, batch, b):
    count = int(batch["filled"][b, :, 0].sum().item())
    obs = batch["obs"][b, count - 1].detach().cpu().numpy()
    return int(np.count_nonzero(state_from_observations(obs, adapter.config)["food_grid"]))


class BatchTerms:
    """Masks, raw returns and baselines for one runner batch."""

    def __init__(self, stack, teacher, batch):
        args = stack.args
        self.batch = batch
        self.steps = batch.max_seq_length - 1
        self.mask = ga.valid_action_mask(batch["filled"][:, :, 0], batch["terminated"][:, :, 0])
        self.mask_n = self.mask.unsqueeze(-1).expand(-1, -1, args.n_agents)
        self.r_env = batch["reward"][:, :-1, 0].double()
        self.actions = batch["actions"]
        with th.no_grad():
            v_teacher = teacher.critic(batch)[:, :, :, 0].double()  # [B, T+1, n]
        self.baseline_full = ga.raw_unit_baseline(v_teacher, teacher.mean, teacher.std,
                                                  args.gamma, int(args.env_args["time_limit"]))
        self.baseline = self.baseline_full[:, :-1]
        self.g_env = ga.mc_returns(self.r_env, self.mask, args.gamma).unsqueeze(-1).expand_as(self.baseline)


def score_gradients(stack, terms, advantages, n_episodes, gamma=None, agent_advantages=()):
    """One graph, several detached advantages -> flattened ascent gradients.

    With ``agent_advantages`` also returns, per such advantage, one gradient per agent (that agent's
    terms only, same shared-parameter space); they sum exactly to the advantage's total gradient.
    """
    _, params = ga.unique_parameters(stack.mac)
    log_pi = ga.taken_log_probs(stack.mac, terms.batch, terms.actions, terms.steps, terms.mask)
    out = []
    for adv in advantages:
        grads = ga.accumulate_score_gradient(log_pi, adv.detach(), terms.mask, params, n_episodes, gamma)
        out.append(ga.flatten(grads))
    if not agent_advantages:
        return out
    n_agents = log_pi.size(-1)
    agent_masks = []
    for i in range(n_agents):
        m = th.zeros_like(terms.mask_n, dtype=log_pi.dtype)
        m[:, :, i] = terms.mask_n[:, :, i]
        agent_masks.append(m)
    per_agent = [[ga.flatten(ga.accumulate_score_gradient(log_pi, adv.detach(), m, params, n_episodes, gamma))
                  for m in agent_masks] for adv in agent_advantages]
    return out, per_agent


def policy_coordinates(learner):
    """Frozen policy reward transform z = (r - mu) / sigma of the analysed learner."""
    if not learner.args.standardise_rewards:
        return 0.0, 1.0
    return float(learner.rew_ms.mean.item()), float(th.sqrt(learner.rew_ms.var).item())


def ppo_gradients(stack, teacher, terms, intrinsic):
    """Per-learner-batch PPO gradients (surrogate only, and clipped totals with entropy)."""
    args, learner = stack.args, stack.learner
    _, params = ga.unique_parameters(stack.mac)
    mu, sigma = policy_coordinates(learner)
    mask = terms.mask_n.float()
    shaped_raw = terms.r_env.unsqueeze(-1) + intrinsic
    z_shaped = ((shaped_raw - mu) / sigma).float()
    z_env = ((terms.r_env.unsqueeze(-1).expand_as(intrinsic) - mu) / sigma).float()
    with th.no_grad():
        target_vals = learner.target_critic(terms.batch).squeeze(3)
        current = learner.critic(terms.batch)[:, :-1].squeeze(3)
        horizon = ga.horizon_weights(int(args.env_args["time_limit"]), terms.steps + 1, args.gamma)
        v_env = ((terms.baseline_full - mu * horizon.view(1, -1, 1)) / sigma).float()
        adv_shaped = ga.nstep_advantages(learner, z_shaped, mask, target_vals, current)
        adv_env = ga.nstep_advantages(learner, z_env, mask, v_env, v_env[:, :-1])
    log_pi, pi = ga.policy_forward(stack.mac, terms.batch, terms.actions, terms.steps, mask)
    out = {}
    for name, adv, entropy in (("shaped", adv_shaped, False), ("env", adv_env, False),
                               ("shaped_total", adv_shaped, True), ("env_total", adv_env, True)):
        objective = ga.ppo_objective(log_pi, pi, adv.detach(), mask, args.eps_clip, args.entropy_coef, entropy)
        out[name] = ga.objective_gradient(objective, params)
    for name in ("shaped_total", "env_total"):
        out[name + "_clipped"] = ga.clip_like_learner(out[name], args.grad_norm_clip)
    return out


def _add(acc, key, value):
    acc[key] = value.clone() if key not in acc else acc[key] + value


def analyse_checkpoint(stack, teacher, *, reference_episodes, intrinsic_episodes, master_seed,
                       identity, n_splits=20, norm_guard=1e-12, time_weight="none", per_agent=False):
    """Return (rows, split_rows, episode_rows, summary) for one task/actor seed/checkpoint.

    ``per_agent`` adds rows ``mc_delta_agent{i}`` (cos of agent i's environmental gradient with its own
    shaping gradient) and ``mc_delta_agent{i}_vs_team`` (with the team's environmental gradient),
    plus per-agent reference reliability in ``summary["agent_splits"]``.
    """
    if time_weight not in ("none", "discounted"):
        raise ValueError("time_weight must be none or discounted")
    gamma_weight = stack.args.gamma if time_weight == "discounted" else None
    adapter = stack.learner.adapter
    if adapter is None:
        raise ValueError("Analysed checkpoint has no MACA shaping state")
    before = model_fingerprint(stack)
    seeds = {name: stream_seed(master_seed, *identity, name)
             for name in ("reference_env", "reference_actions", "intrinsic_env", "intrinsic_actions",
                          "intrinsic_cf", "splits")}
    frozen = FrozenCredit(adapter, seeds["intrinsic_cf"])

    # Reference pool: environmental gradient by runner block (kept for splits).
    reference = collect(stack, reference_episodes, seeds["reference_env"], seeds["reference_actions"])
    n_ref = sum(b.batch_size for b in reference)
    blocks, agent_blocks, block_sizes, episode_rows = [], [], [], []
    for batch in reference:
        terms = BatchTerms(stack, teacher, batch)
        # Block sums (unnormalized) so any split can be re-weighted by its own episode count.
        env_adv = terms.g_env - terms.baseline
        if per_agent:
            (g,), (g_agents,) = score_gradients(stack, terms, [env_adv], 1, gamma_weight, agent_advantages=[env_adv])
            agent_blocks.append(th.stack(g_agents))
        else:
            (g,) = score_gradients(stack, terms, [env_adv], 1, gamma_weight)
        blocks.append(g)
        block_sizes.append(batch.batch_size)
        for b in range(batch.batch_size):
            episode_rows.append({"pool": "reference", "env_return": float(terms.r_env[b].sum()),
                                 "length": int(terms.mask[b].sum()),
                                 "success": final_food_remaining(adapter, batch, b) == 0})
    blocks = th.stack(blocks)
    agent_blocks = th.stack(agent_blocks) if per_agent else None  # [blocks, agents, params]
    sizes = np.asarray(block_sizes)
    g_env_ref = blocks.sum(0) / n_ref

    # Intrinsic pool: shaped/environmental/difference gradients on the same episodes.
    intrinsic = collect(stack, intrinsic_episodes, seeds["intrinsic_env"], seeds["intrinsic_actions"])
    n_int = sum(b.batch_size for b in intrinsic)
    acc, n_batches = {}, len(intrinsic)
    records_all = []
    n_agents = stack.args.n_agents
    credit_sum = np.zeros(n_agents)
    for batch in intrinsic:
        terms = BatchTerms(stack, teacher, batch)
        intr, records = frozen.intrinsic_rewards(batch)
        g_shaped_ret = ga.mc_returns(terms.r_env.unsqueeze(-1) + intr, terms.mask, stack.args.gamma)
        delta = g_shaped_ret - terms.g_env
        advantages = [delta, g_shaped_ret - terms.baseline, terms.g_env - terms.baseline]
        if per_agent:
            (g_delta, g_shaped, g_env_same), (delta_agents,) = score_gradients(
                stack, terms, advantages, n_int, gamma_weight, agent_advantages=[delta])
            for i, g_i in enumerate(delta_agents):
                _add(acc, f"delta_agent{i}", g_i)
        else:
            g_delta, g_shaped, g_env_same = score_gradients(stack, terms, advantages, n_int, gamma_weight)
        _add(acc, "mc_delta", g_delta)
        _add(acc, "mc_shaped", g_shaped)
        _add(acc, "mc_env_same", g_env_same)
        ppo = ppo_gradients(stack, teacher, terms, intr)
        for key, value in ppo.items():
            _add(acc, "ppo_" + key, value / n_batches)  # learner batches weigh equally, as updates do
        for record in records:
            credit_sum += np.asarray(record["applied_credit"])
        for b, record in enumerate(records):
            record = {k: v for k, v in record.items() if k not in ("raw_credit", "normalized_credit", "applied_credit")} | {
                "pool": "intrinsic", "length": int(terms.mask[b].sum()),
                "success": record["final_food_remaining"] == 0,
                "intrinsic_return_mean": float(delta[b, 0].mean()),
                "abs_applied_credit_mean": float(np.mean(np.abs(records[b]["applied_credit"])))}
            records_all.append(record)
        episode_rows.extend(records_all[-len(records):])

    after = model_fingerprint(stack)
    if after != before:
        raise RuntimeError("Model or shaping state changed during analysis")

    # Linearity check on the same intrinsic batch.
    linear = acc["mc_shaped"] - acc["mc_env_same"]
    linearity_error = float((linear - acc["mc_delta"]).norm() / max(acc["mc_delta"].norm().item(), 1e-300))

    # Reference reliability over repeated disjoint halves (first split is the reported one).
    rng = np.random.default_rng(seeds["splits"])
    split_rows = []
    for split in range(n_splits):
        first, second = ga.disjoint_halves(len(blocks), rng)
        h1 = blocks[first].sum(0) / sizes[first].sum()
        h2 = blocks[second].sum(0) / sizes[second].sum()
        a = ga.alignment(h1, h2, norm_guard)
        split_rows.append({"split": split, "self_cosine": a["cosine"], "status": a["status"],
                           "half1_norm": a["norm_a"], "half2_norm": a["norm_b"],
                           "half1_episodes": int(sizes[first].sum()), "half2_episodes": int(sizes[second].sum())})

    agent_splits = []
    if per_agent:
        rng = np.random.default_rng(seeds["splits"])  # same halves as the team splits above
        for split in range(n_splits):
            first, second = ga.disjoint_halves(len(blocks), rng)
            for i in range(n_agents):
                h1 = agent_blocks[first, i].sum(0) / sizes[first].sum()
                h2 = agent_blocks[second, i].sum(0) / sizes[second].sum()
                a = ga.alignment(h1, h2, norm_guard)
                agent_splits.append({"split": split, "agent": i, "self_cosine": a["cosine"], "status": a["status"],
                                     "half1_norm": a["norm_a"], "half2_norm": a["norm_b"]})

    directions = {
        "mc_delta": acc["mc_delta"], "mc_shaped_total": acc["mc_shaped"],
        "ppo_delta": acc["ppo_shaped"] - acc["ppo_env"], "ppo_env_within": acc["ppo_env"],
        "ppo_effective_delta": acc["ppo_shaped_total_clipped"] - acc["ppo_env_total_clipped"],
    }
    ref_eps = [r for r in episode_rows if r["pool"] == "reference"]
    int_eps = [r for r in episode_rows if r["pool"] == "intrinsic"]
    pool_stats = {
        "reference_requested": reference_episodes, "reference_completed": n_ref,
        "reference_successes": int(sum(r["success"] for r in ref_eps)),
        "reference_success_rate": float(np.mean([r["success"] for r in ref_eps])),
        "reference_mean_return": float(np.mean([r["env_return"] for r in ref_eps])),
        "intrinsic_requested": intrinsic_episodes, "intrinsic_completed": n_int,
        "intrinsic_successes": int(sum(r["success"] for r in int_eps)),
        "intrinsic_success_rate": float(np.mean([r["success"] for r in int_eps])),
        "intrinsic_mean_return": float(np.mean([r["env_return"] for r in int_eps])),
        "eligible_episodes": int(sum(r["eligible"] for r in int_eps)),
        "scored_episodes": int(sum(r["scored"] for r in int_eps)),
        "mean_abs_applied_credit": float(np.mean([r["abs_applied_credit_mean"] for r in int_eps])),
        **{f"shaping_{k}": v for k, v in frozen.summary().items()},
    }
    self_split = split_rows[0]
    rows = []
    for name in DEFINITIONS:
        a = ga.alignment(g_env_ref, directions[name], norm_guard)
        status = a["status"]
        if name.endswith("delta") and pool_stats["scored_episodes"] == 0:
            status = "no_scored_episodes" if status == "ok" else status + ";no_scored_episodes"
        rows.append({"definition": name, "cosine": a["cosine"], "dot": a["dot"],
                     "reference_norm": a["norm_a"], "direction_norm": a["norm_b"], "status": status,
                     "self_cosine": self_split["self_cosine"], "self_status": self_split["status"],
                     "half1_norm": self_split["half1_norm"], "half2_norm": self_split["half2_norm"],
                     "linearity_relative_error": linearity_error, **pool_stats})
    if per_agent:
        mean_credit = credit_sum / max(1, n_int)
        for i in range(n_agents):
            g_env_i = agent_blocks[:, i].sum(0) / n_ref
            first_split = next(r for r in agent_splits if r["agent"] == i and r["split"] == 0)
            for suffix, reference_vector in (("", g_env_i), ("_vs_team", g_env_ref)):
                a = ga.alignment(reference_vector, acc[f"delta_agent{i}"], norm_guard)
                status = a["status"]
                if pool_stats["scored_episodes"] == 0:
                    status = "no_scored_episodes" if status == "ok" else status + ";no_scored_episodes"
                rows.append({"definition": f"mc_delta_agent{i}{suffix}", "agent": i, "cosine": a["cosine"],
                             "dot": a["dot"], "reference_norm": a["norm_a"], "direction_norm": a["norm_b"],
                             "status": status, "self_cosine": first_split["self_cosine"],
                             "self_status": first_split["status"], "half1_norm": first_split["half1_norm"],
                             "half2_norm": first_split["half2_norm"], "linearity_relative_error": linearity_error,
                             "agent_mean_applied_credit": float(mean_credit[i]), **pool_stats})
        # The per-agent terms must add up to the team gradient.
        total = sum(acc[f"delta_agent{i}"] for i in range(n_agents))
        rows[0]["agent_sum_relative_error"] = float((total - acc["mc_delta"]).norm() / max(acc["mc_delta"].norm().item(), 1e-300))
    summary = {"seeds": seeds, "fingerprint": before, "parameter_count": int(g_env_ref.numel()),
               "parameter_names": ga.unique_parameters(stack.mac)[0], "time_weight": time_weight,
               "policy_reward_coordinates": dict(zip(("mean", "std"), policy_coordinates(stack.learner))),
               "reference_blocks": len(blocks), "per_agent": per_agent, "agent_splits": agent_splits}
    return rows, split_rows, episode_rows, summary
