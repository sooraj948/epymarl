import math

import numpy as np
import pytest
import torch as th

from analysis import gradient_alignment as ga


class ToyRecurrentMAC:
    """Shared GRU actor whose action probabilities depend on earlier observations."""

    def __init__(self, n_agents=2, obs_dim=3, n_actions=4, hidden=5, seed=0):
        th.manual_seed(seed)
        self.n_agents, self.hidden_dim = n_agents, hidden
        self.agent = th.nn.ModuleDict({"rnn": th.nn.GRUCell(obs_dim, hidden),
                                       "out": th.nn.Linear(hidden, n_actions),
                                       "unused": th.nn.Linear(1, 1)})
        self.h = None

    def init_hidden(self, batch_size):
        self.h = th.zeros(batch_size * self.n_agents, self.hidden_dim)

    def forward(self, batch, t):
        obs = batch["obs"][:, t].reshape(-1, batch["obs"].size(-1))
        self.h = self.agent["rnn"](obs, self.h)
        logits = self.agent["out"](self.h).view(-1, self.n_agents, self.agent["out"].out_features)
        return th.softmax(logits, dim=-1)


def toy_batch(b=6, t=7, n=2, obs_dim=3, n_actions=4, seed=1):
    g = th.Generator().manual_seed(seed)
    batch = {"obs": th.randn(b, t + 1, n, obs_dim, generator=g),
             "actions": th.randint(0, n_actions, (b, t + 1, n, 1), generator=g)}
    lengths = th.randint(2, t + 1, (b,), generator=g)
    mask = (th.arange(t).view(1, -1) < lengths.view(-1, 1)).float()
    return batch, mask


def gradient(mac, batch, adv, mask, idx=None, n_episodes=None, gamma=None):
    names, params = ga.unique_parameters(mac)
    idx = range(adv.size(0)) if idx is None else idx
    sub = {k: v[list(idx)] for k, v in batch.items()}
    log_pi = ga.taken_log_probs(mac, sub, sub["actions"], adv.size(1))
    return ga.flatten(ga.accumulate_score_gradient(
        log_pi, adv[list(idx)], mask[list(idx)], params, n_episodes or adv.size(0), gamma))


def test_mc_returns_hand_calculation_with_padding_and_gamma():
    rewards = th.tensor([[1., 0., 2., 5.], [0., 3., 9., 9.]])
    mask = th.tensor([[1., 1., 1., 0.], [1., 1., 0., 0.]])
    out = ga.mc_returns(rewards, mask, 0.5)
    assert th.allclose(out, th.tensor([[1.5, 1., 2., 0.], [1.5, 3., 0., 0.]], dtype=th.float64))
    assert th.allclose(ga.mc_returns(rewards, mask, 1.0)[0], th.tensor([3., 2., 2., 0.], dtype=th.float64))


def test_raw_unit_baseline_uses_fixed_time_limit_not_realized_length():
    values = th.zeros(1, 3, 1)
    base = ga.raw_unit_baseline(values, mean=2.0, std=3.0, gamma=0.5, time_limit=3)
    assert th.allclose(base.view(-1), th.tensor([2 * 1.75, 2 * 1.5, 2 * 1.0], dtype=th.float64))
    # For constant standardized rewards z_t = c, V^z = c*H_t and raw value = (sigma c + mu) H_t.
    h = ga.horizon_weights(3, 3, 0.9)
    base = ga.raw_unit_baseline((0.4 * h).view(1, 3, 1), mean=0.1, std=2.0, gamma=0.9, time_limit=3)
    assert th.allclose(base.view(-1), (2.0 * 0.4 + 0.1) * h)
    with pytest.raises(ValueError):
        ga.raw_unit_baseline(values, 0.0, 0.0, 0.9, 3)


def test_difference_gradient_is_linear_on_the_same_batch():
    mac, (batch, mask) = ToyRecurrentMAC(), toy_batch()
    g = th.Generator().manual_seed(3)
    a_env, a_shaped = th.randn(6, 7, 2, generator=g), th.randn(6, 7, 2, generator=g)
    lhs = gradient(mac, batch, a_shaped - a_env, mask)
    rhs = gradient(mac, batch, a_shaped, mask) - gradient(mac, batch, a_env, mask)
    assert th.allclose(lhs, rhs, atol=1e-10)


def test_identical_advantages_give_exact_zero_and_undefined_cosine():
    mac, (batch, mask) = ToyRecurrentMAC(), toy_batch()
    adv = th.randn(6, 7, 2)
    delta = gradient(mac, batch, adv - adv, mask)
    result = ga.alignment(gradient(mac, batch, adv, mask), delta)
    assert result["status"] == "exact_zero_b" and math.isnan(result["cosine"])


def test_known_aligned_opposed_and_orthogonal_directions():
    a = th.tensor([1., 0., 0.])
    assert ga.alignment(a, 2 * a)["cosine"] == pytest.approx(1)
    assert ga.alignment(a, -a)["cosine"] == pytest.approx(-1)
    assert ga.alignment(a, th.tensor([0., 1., 0.]))["cosine"] == pytest.approx(0)
    assert ga.alignment(a, th.tensor([1e-14, 0., 0.]))["status"] == "below_norm_guard"
    assert ga.alignment(a, th.tensor([float("nan"), 0., 0.]))["status"] == "nonfinite"
    # Scaling one advantage changes only the norm, never the direction.
    mac, (batch, mask) = ToyRecurrentMAC(), toy_batch()
    adv = th.randn(6, 7, 2)
    assert ga.alignment(gradient(mac, batch, adv, mask), gradient(mac, batch, 3 * adv, mask))["cosine"] == pytest.approx(1)


def test_episode_minibatch_size_invariance_and_unused_parameter_zeros():
    mac, (batch, mask) = ToyRecurrentMAC(), toy_batch()
    adv = th.randn(6, 7, 2)
    full = gradient(mac, batch, adv, mask)
    parts = sum(gradient(mac, batch, adv, mask, idx=chunk, n_episodes=6) for chunk in ([0, 1], [2, 3, 4], [5]))
    assert th.allclose(full, parts, atol=1e-10)
    names, params = ga.unique_parameters(mac)
    grads = ga.accumulate_score_gradient(ga.taken_log_probs(mac, batch, batch["actions"], 7), adv, mask, params, 6)
    unused = [g for n, g in zip(names, grads) if n.startswith("unused")]
    assert unused and all(float(g.abs().sum()) == 0 for g in unused)


def test_recurrence_makes_gradient_depend_on_earlier_observations():
    mac, (batch, mask) = ToyRecurrentMAC(), toy_batch()
    adv = th.zeros(6, 7, 2)
    adv[:, -1] = 1.0
    mask = th.ones_like(mask)
    base = gradient(mac, batch, adv, mask)
    batch["obs"][:, 0] += 1.0
    assert not th.allclose(base, gradient(mac, batch, adv, mask))


def test_masked_steps_do_not_contribute():
    mac, (batch, mask) = ToyRecurrentMAC(), toy_batch()
    adv = th.randn(6, 7, 2)
    noisy = adv.clone()
    noisy[mask == 0] = 1e6
    assert th.allclose(gradient(mac, batch, adv, mask), gradient(mac, batch, noisy, mask))


def test_shared_parameters_counted_once():
    layer = th.nn.Linear(2, 2)
    holder = th.nn.ModuleDict({"a": layer, "b": layer})
    names, params = ga.unique_parameters(holder)
    assert len(params) == 2


def test_valid_action_mask_includes_terminal_once():
    filled = th.tensor([[1., 1., 1., 0., 0.]])  # two actions, final observation, padding
    terminated = th.tensor([[0., 1., 0., 0., 0.]])
    assert ga.valid_action_mask(filled, terminated).tolist() == [[1., 1., 0., 0.]]


def test_disjoint_halves_and_derangements():
    rng = np.random.default_rng(0)
    first, second = ga.disjoint_halves(11, rng)
    assert len(first) == len(second) == 5 and not set(first) & set(second)
    assert ga.random_derangement(2, rng).tolist() == [1, 0]
    counts = {}
    for _ in range(4000):
        perm = tuple(ga.random_derangement(4, rng))
        assert all(p != i for i, p in enumerate(perm))
        counts[perm] = counts.get(perm, 0) + 1
    assert len(counts) == 9 and min(counts.values()) > 300  # uniform over D(4)=9
