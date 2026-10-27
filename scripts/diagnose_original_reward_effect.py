"""Observe same-batch shaping effects while running the historical MACA trainer.

The historical source is imported without edits. Diagnostics never change the
rewards, advantages, gradients or optimizer steps used by its trainer.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.distributions import Categorical

from experiment_paths import ROOT, create_run_directory, describe_jobs


def standardize(values):
    if values.numel() > 1 and values.std() > 1e-8:
        return (values - values.mean()) / (values.std() + 1e-8)
    return values - values.mean()


def comparison(plain, shaped):
    # Near-parallel gradients need float64 reductions: float32 dot products
    # can report cosines above one and obscure these small perturbations.
    plain, shaped = plain.detach().double(), shaped.detach().double()
    base = torch.linalg.vector_norm(plain).item()
    norm = torch.linalg.vector_norm(shaped).item()
    return dict(plain_norm=base, shaped_norm=norm,
                norm_ratio=norm / base if base else None,
                relative_change=torch.linalg.vector_norm(shaped - plain).item() / base if base else None,
                cosine=torch.dot(plain.reshape(-1), shaped.reshape(-1)).item() / (base * norm) if base * norm else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=ROOT.parent / 'Unsupervised-Multi-agent-Credit-Assignment')
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1587)
    cli = parser.parse_args()
    sys.path.insert(0, str(cli.original.resolve()))
    import train_credit_pipelines as trainer
    from maca.agents import MAPPOAgent
    from maca.shaper import CounterfactualRewardShaper

    torch.set_num_threads(1)
    job = dict(method='original_maca_beta_0p1', seed=cli.seed, budget_steps=cli.episodes * 50,
               command=['--config=maca_mappo', 'standardise_rewards=False'])
    out = create_run_directory(ROOT / 'results/reward_effect', describe_jobs([job], ['8x8_2p2f_coop']))
    args = trainer.build_parser().parse_args([
        '--pipeline', '5', '--env_name', 'Foraging-8x8-2p-2f-coop-v3',
        '--episodes', str(cli.episodes), '--seed', str(cli.seed), '--beta', '0.1',
        '--beta_mode', 'dynamic', '--beta_threshold', '-0.01', '--beta_ramp', '0.35',
        '--warmup_episodes', '0', '--fit_freq', '100', '--centralized_critic',
        '--mean-advantage-score', '--gae-advantage-score', '--negate-mean-advantage-score',
        '--occupancy-goal-input', '--online-critic-score', '--r_int_injection', 'uniform',
        '--random_donor_bank', str(out / 'random_donors.json'),
        '--save_path', str(out / 'original_result.json'), '--log_interval', '50',
    ])
    revision = subprocess.check_output(['git', '-C', str(cli.original), 'rev-parse', 'HEAD'], text=True).strip()
    (out / 'manifest.json').write_text(json.dumps(dict(original=str(cli.original.resolve()), revision=revision,
        arguments=vars(args), description='Same-state, same-trajectory immediate effect; no reward standardization; GAE advantages standardized per agent batch',
        diagnostic_actor_loss='PPO clipped surrogate minus entropy bonus; first epoch, before gradient clipping and Adam',
        historical_source_modified=False), indent=2) + '\n')
    records, episodes, agents, pending = [], [], [], []
    original_spread = CounterfactualRewardShaper.spread_reward
    original_gae = MAPPOAgent.compute_gae
    original_update = MAPPOAgent.update

    def spread(self, rewards, *args, **kwargs):
        result = original_spread(self, rewards, *args, **kwargs)
        pending.append((np.asarray(rewards).copy(), result.copy()))
        return result

    def gae(self, rewards, values, dones, next_value=0.):
        result = original_gae(self, rewards, values, dones, next_value)
        if not pending:
            raise RuntimeError('Expected one uniform shaping call before each policy GAE')
        plain_rewards, shaped_rewards = pending.pop(0)
        assert np.array_equal(np.asarray(rewards), shaped_rewards)
        if self not in agents:
            agents.append(self)
            self._diagnostic_plain = []
            self._diagnostic_episode = 0
        plain = original_gae(self, plain_rewards, values, dones, next_value)[0]
        self._diagnostic_plain.append(plain)
        self._diagnostic_episode += 1
        episodes.append(dict(episode=self._diagnostic_episode, agent=agents.index(self), length=len(rewards),
            env_return=float(plain_rewards.sum()), intrinsic_return=float((shaped_rewards-plain_rewards).sum()),
            shaped_return=float(shaped_rewards.sum())))
        return result

    def update(self, obs, critic_obs, actions, old_log_probs, advantages, returns, **kwargs):
        rng_before = torch.random.get_rng_state().clone()
        plain = torch.cat(self._diagnostic_plain)
        assert plain.shape == advantages.shape
        shaped_std, plain_std = standardize(advantages), standardize(plain)
        dist = Categorical(logits=self.actor_net(obs))
        ratio = torch.exp(dist.log_prob(actions) - old_log_probs)
        entropy = dist.entropy().mean()
        params = tuple(self.actor_net.parameters())

        def gradient(advs, include_entropy):
            loss = -torch.minimum(ratio * advs, torch.clamp(ratio, 1-self.clip_eps, 1+self.clip_eps) * advs).mean()
            if include_entropy:
                loss = loss - self.entropy_coef * entropy
            grads = torch.autograd.grad(loss, params, retain_graph=True)
            return torch.cat([g.reshape(-1) for g in grads]).detach()

        record = dict(agent=agents.index(self), episode_end=self._diagnostic_episode,
            episode_count=len(self._diagnostic_plain), transitions=plain.numel(),
            affected=bool(torch.any(advantages != plain)),
            raw_advantage_sign_flips=float((torch.sign(plain) != torch.sign(advantages)).float().mean()),
            standardized_advantage_sign_flips=float((torch.sign(plain_std) != torch.sign(shaped_std)).float().mean()))
        for name, first, second in [('raw_advantage', plain, advantages),
                                    ('standardized_advantage', plain_std, shaped_std),
                                    ('policy_gradient', gradient(plain_std, False), gradient(shaped_std, False)),
                                    ('actor_gradient', gradient(plain_std, True), gradient(shaped_std, True))]:
            record.update({name + '_' + key: value for key, value in comparison(first, second).items()})
        assert torch.equal(rng_before, torch.random.get_rng_state()), 'Diagnostics consumed training RNG'
        records.append(record)
        self._diagnostic_plain = []
        return original_update(self, obs, critic_obs, actions, old_log_probs, advantages, returns, **kwargs)

    CounterfactualRewardShaper.spread_reward = spread
    MAPPOAgent.compute_gae = gae
    MAPPOAgent.update = update
    trainer.train(args)
    for name, rows in [('updates.csv', records), ('episodes.csv', episodes)]:
        with (out / name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    affected = [r for r in records if r['affected']]
    result = json.loads((out / 'original_result.json').read_text())
    ledger = result['trackers']['credit_episodes']
    credit = np.asarray([r['applied_credit'] for r in ledger])
    summary = dict(episodes=len(ledger), environment_steps=sum(r['episode_length'] for r in ledger),
        scored_fraction=float(np.mean([r['scored'] for r in ledger])),
        env_return=float(np.mean(result['rewards_history'])), intrinsic_return=float(credit.mean()),
        intrinsic_absolute=float(np.abs(credit).mean()), shaped_return=float(np.mean(result['rewards_history']) + credit.mean()),
        per_agent_updates=len(records), affected_agent_updates=len(affected),
        explanation='Update summaries weight each agent/update equally; sign flips also exported per update. Cosines exclude undefined zero-gradient comparisons.')
    for scope, rows in [('all', records), ('affected', affected)]:
        summary[scope] = {}
        for key in records[0]:
            if key.startswith(('raw_advantage_', 'standardized_advantage_', 'policy_gradient_', 'actor_gradient_')):
                values = [r[key] for r in rows if r[key] is not None]
                summary[scope][key] = dict(mean=float(np.mean(values)), min=float(np.min(values)), max=float(np.max(values))) if values else None
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(out)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
