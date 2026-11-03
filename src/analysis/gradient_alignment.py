"""Pure estimators for checkpoint gradient-alignment analysis (walkthrough 111).

Nothing here updates parameters, optimizers, normalizers or shaping state.
Conventions: ascent directions, episode-mean/time-sum reduction
g(A) = N^-1 sum_e sum_{i,t valid} grad log pi(a|h) * A, no outer gamma^t unless
``time_weight="discounted"`` is requested for both gradients.
"""

import math

import numpy as np
import torch as th


def valid_action_mask(filled, terminated):
    """[B, T] mask of real actions: filled steps up to and including the terminal one."""
    mask = filled[:, :-1].float().clone()
    term = terminated[:, :-1].float()
    mask[:, 1:] = mask[:, 1:] * (1 - term[:, :-1])
    return mask


def mc_returns(rewards, mask, gamma):
    """Discounted reward-to-go over valid steps, zero tail. rewards/mask: [B, T, ...]."""
    if rewards.shape[:2] != mask.shape[:2]:
        raise ValueError("Rewards and mask must share batch/time dimensions")
    m = mask.reshape(mask.shape + (1,) * (rewards.dim() - mask.dim()))
    out = th.zeros_like(rewards, dtype=th.float64)
    running = th.zeros_like(rewards[:, 0], dtype=th.float64)
    for t in reversed(range(rewards.size(1))):
        running = rewards[:, t].double() * m[:, t].double() + gamma * running * m[:, t].double()
        out[:, t] = running
    return out


def horizon_weights(time_limit, steps, gamma):
    """H_t = sum_{j=0}^{L-t-1} gamma^j for t < steps, from the fixed task time limit L."""
    t = th.arange(steps, dtype=th.float64)
    remaining = (time_limit - t).clamp(min=0)
    if gamma == 1:
        return remaining
    return (1 - gamma ** remaining) / (1 - gamma)


def raw_unit_baseline(values_z, mean, std, gamma, time_limit):
    """Raw-unit, action-independent baseline sigma*V^z + mu*H_t from a standardized-reward critic.

    values_z: [B, T, n] detached critic outputs. This is a declared baseline
    convention (fixed horizon), not an exact inverse for stopped episodes.
    """
    if not (std > 0 and math.isfinite(std) and math.isfinite(mean)):
        raise ValueError("Teacher reward moments must be finite with positive std")
    h = horizon_weights(time_limit, values_z.size(1), gamma).to(values_z.device)
    return std * values_z.double() + mean * h.view(1, -1, *([1] * (values_z.dim() - 2)))


def unique_parameters(mac):
    """Unique actor parameters in stable order; shared tensors are counted once."""
    module = getattr(mac, "agent", mac)
    named = list(module.named_parameters())  # named_parameters already drops duplicates
    return [name for name, _ in named], [p for _, p in named]


def policy_forward(mac, batch, actions, steps, mask=None):
    """Replay whole episodes from zero hidden state; returns (log pi(a_t|h_t), pi) as [B,T,n], [B,T,n,A].

    Like the learner, masked (padded) steps get pi=1 so NaN probabilities on padding
    cannot leak into gradients through 0 * NaN.
    """
    mac.init_hidden(actions.size(0))
    pi = th.stack([mac.forward(batch, t=t) for t in range(steps)], dim=1)
    if mask is not None:
        m = mask if mask.dim() == 3 else mask.unsqueeze(-1).expand(pi.shape[:3])
        pi = pi.clone()
        pi[m == 0] = 1.0
    taken = th.gather(pi, dim=3, index=actions[:, :steps].long()).squeeze(3)
    return th.log(taken + 1e-10), pi


def taken_log_probs(mac, batch, actions, steps, mask=None):
    return policy_forward(mac, batch, actions, steps, mask)[0]


def accumulate_score_gradient(log_pi, advantages, mask, params, n_episodes, gamma=None):
    """Ascent gradient sum_{e,i,t} grad log pi * A / n_episodes as float64 CPU tensors.

    ``advantages`` is detached; ``mask`` is [B, T] or [B, T, n]. Passing ``gamma``
    applies gamma^t to the objective (the optional discounted diagnostic).
    Unused parameters yield explicit zeros.
    """
    if advantages.requires_grad:
        raise ValueError("Advantages must be detached")
    m = mask if mask.dim() == log_pi.dim() else mask.unsqueeze(-1).expand_as(log_pi)
    weight = advantages.to(log_pi.dtype) * m.to(log_pi.dtype)
    if gamma is not None:
        weight = weight * (gamma ** th.arange(log_pi.size(1), dtype=log_pi.dtype, device=log_pi.device)).view(1, -1, 1)
    objective = (log_pi * weight).sum() / n_episodes
    grads = th.autograd.grad(objective, params, allow_unused=True, retain_graph=True)
    return [th.zeros(p.shape, dtype=th.float64) if g is None else g.detach().double().cpu()
            for g, p in zip(grads, params)]


def flatten(grads):
    return th.cat([g.reshape(-1) for g in grads]) if grads else th.zeros(0, dtype=th.float64)


def add_into(total, grads):
    if total is None:
        return [g.clone() for g in grads]
    for acc, g in zip(total, grads):
        acc.add_(g)
    return total


def alignment(a, b, guard=1e-12):
    """Cosine/dot/norms in float64; cosine is NaN with a status when undefined."""
    a, b = a.double().reshape(-1), b.double().reshape(-1)
    if not (th.isfinite(a).all() and th.isfinite(b).all()):
        return {"cosine": float("nan"), "dot": float("nan"), "norm_a": float("nan"),
                "norm_b": float("nan"), "status": "nonfinite"}
    na, nb, dot = a.norm().item(), b.norm().item(), th.dot(a, b).item()
    status = "ok"
    if na == 0 or nb == 0:
        status = "exact_zero_" + ("a" if na == 0 else "b")
    elif na < guard or nb < guard:
        status = "below_norm_guard"
    cosine = dot / (na * nb) if status == "ok" else float("nan")
    return {"cosine": cosine, "dot": dot, "norm_a": na, "norm_b": nb, "status": status}


def disjoint_halves(n, rng):
    """Random disjoint equal halves of range(n) (an odd leftover episode is dropped)."""
    order = rng.permutation(n)
    half = n // 2
    return np.sort(order[:half]), np.sort(order[half:2 * half])


def random_derangement(n, rng):
    """Uniform permutation with no fixed points (rejection sampling); n >= 2."""
    if n < 2:
        raise ValueError("A derangement needs at least two agents")
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def ppo_objective(log_pi, pi, advantages, mask, eps_clip, entropy_coef, include_entropy=True):
    """The learner's masked-mean clipped surrogate (+ entropy) as an ascent objective.

    Old log-probabilities are the detached current ones, so ratio = 1 and clipping is inactive.
    """
    ratios = th.exp(log_pi - log_pi.detach())
    surr = th.min(ratios * advantages, th.clamp(ratios, 1 - eps_clip, 1 + eps_clip) * advantages)
    if include_entropy:
        surr = surr + entropy_coef * -th.sum(pi * th.log(pi + 1e-10), dim=-1)
    return (surr * mask).sum() / mask.sum()


def objective_gradient(objective, params):
    grads = th.autograd.grad(objective, params, allow_unused=True, retain_graph=True)
    return flatten([th.zeros(p.shape, dtype=th.float64) if g is None else g.detach().double().cpu()
                    for g, p in zip(grads, params)])


def clip_like_learner(vector, max_norm):
    """``clip_grad_norm_`` applied to one learner batch's full gradient vector."""
    norm = vector.norm().item()
    return vector * min(1.0, max_norm / (norm + 1e-6))


def nstep_advantages(learner, rewards, mask, target_values, current_values):
    """Pure copy of ``train_critic_sequential``'s residual (no critic update)."""
    if learner.args.standardise_returns:
        raise NotImplementedError("Return standardization needs the saved inverse transform")
    targets = learner.nstep_returns(rewards, mask, target_values, learner.args.q_nstep)
    return (targets - current_values) * mask
