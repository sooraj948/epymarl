"""Measure first-epoch same-batch reward-shaping effects in stock shared MACA PPO."""
import argparse
import csv
import json
import sys

import numpy as np
import torch
import yaml

from diagnose_original_reward_effect import comparison
from experiment_paths import ROOT, create_run_directory, describe_jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normalization', choices=['environment', 'shaped', 'none'], default='environment')
    parser.add_argument('--seed', type=int, default=1587)
    parser.add_argument('--without-diagnostics', action='store_true', help='Run a reference for checking observational equivalence')
    cli = parser.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(ROOT / 'src'))
    import main as entry
    from sacred.observers import FileStorageObserver
    from learners.ppo_learner import PPOLearner

    mode = 'environment' if cli.normalization == 'none' else cli.normalization
    job = dict(method='maca_beta_0p1', seed=cli.seed, budget_steps=10000, command=[
        '--config=maca_mappo', 'standardise_rewards=' + str(cli.normalization != 'none'),
        'maca.reward_standardization=' + mode])
    out = create_run_directory(ROOT / 'results/reward_effect', describe_jobs([job], ['8x8_2p2f_coop']))
    config = {}
    for path in ['default.yaml', 'envs/gymma.yaml', 'algs/maca_mappo.yaml']:
        config = entry.recursive_dict_update(config, yaml.safe_load((ROOT / 'src/config' / path).read_text()))
    config = entry.recursive_dict_update(config, dict(seed=cli.seed, use_cuda=False, t_max=9999,
        save_model=False, local_results_path=str(out), standardise_rewards=cli.normalization != 'none',
        test_nepisode=100, test_interval=50000, log_interval=5000, learner_log_interval=5000,
        runner_log_interval=5000, env_args=dict(key='lbforaging:Foraging-8x8-2p-2f-coop-v3', time_limit=50),
        maca=dict(reward_standardization=mode), label='reward_effect_diagnostic'))
    records = []
    original = PPOLearner.train_critic_sequential

    def observe(self, critic, target_critic, batch, rewards, mask):
        # The MACA override has already computed credit and current policy moments.
        # Inspect only epoch one: actor parameters equal the saved behavior policy.
        if getattr(self, '_diagnostic_last_t', None) != self._t_env:
            self._diagnostic_last_t = self._t_env
            rng = torch.random.get_rng_state().clone()
            with torch.no_grad():
                values = critic(batch)[:, :-1].squeeze(3)
                targets = target_critic(batch).squeeze(3)
                env = batch['reward'][:, :-1]
                if self.args.standardise_rewards:
                    env = (env - self.rew_ms.mean) / torch.sqrt(self.rew_ms.var)
                env = env.expand_as(rewards)
                plain = (self.nstep_returns(env, mask, targets, self.args.q_nstep) - values) * mask
                shaped = (self.nstep_returns(rewards, mask, targets, self.args.q_nstep) - values) * mask
            self.mac.init_hidden(batch.batch_size)
            pi = torch.stack([self.mac.forward(batch, t=t) for t in range(batch.max_seq_length-1)], dim=1)
            pi = pi.clone()
            pi[mask == 0] = 1.
            selected = torch.gather(pi, 3, batch['actions'][:, :-1]).squeeze(3)
            log_pi = torch.log(selected + 1e-10)
            ratios = torch.exp(log_pi - log_pi.detach())
            entropy = -(pi * torch.log(pi + 1e-10)).sum(-1)
            params = tuple(self.agent_params)

            def gradient(advantages, include_entropy):
                surr = torch.minimum(ratios * advantages, ratios.clamp(1-self.args.eps_clip, 1+self.args.eps_clip) * advantages)
                if include_entropy:
                    surr = surr + self.args.entropy_coef * entropy
                loss = -(surr * mask).sum() / mask.sum()
                grads = torch.autograd.grad(loss, params, retain_graph=True)
                return torch.cat([g.reshape(-1) for g in grads]).detach()

            valid = mask.bool()
            record = dict(t_env=self._t_env, transitions=int(mask.sum().item()),
                affected=bool(torch.any(plain != shaped)),
                advantage_sign_flips=float((torch.sign(plain[valid]) != torch.sign(shaped[valid])).float().mean()))
            for name, first, second in [('advantage', plain[valid], shaped[valid]),
                ('policy_gradient', gradient(plain, False), gradient(shaped, False)),
                ('actor_gradient', gradient(plain, True), gradient(shaped, True))]:
                record.update({name+'_'+key: value for key, value in comparison(first, second).items()})
            assert torch.equal(rng, torch.random.get_rng_state())
            records.append(record)
        return original(self, critic, target_critic, batch, rewards, mask)

    if not cli.without_diagnostics:
        PPOLearner.train_critic_sequential = observe
    entry.ex.add_config(config)
    entry.ex.observers.append(FileStorageObserver.create(str(out / 'sacred')))
    run = entry.ex.run()
    if run.status != 'COMPLETED':
        raise RuntimeError(run.status)
    if records:
        with (out / 'updates.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    ledger = []
    for path in (out / 'maca').glob('*/credit_episodes.jsonl'):
        ledger.extend(json.loads(line) for line in path.open())
    credit = np.asarray([r['applied_credit'] for r in ledger])
    summary = dict(normalization=cli.normalization, diagnostics=not cli.without_diagnostics,
        episodes=len(ledger), environment_steps=ledger[-1]['t_env'],
        scored_fraction=float(np.mean([r['scored'] for r in ledger])),
        env_return=float(np.mean([r['env_return'] for r in ledger])), intrinsic_return=float(credit.mean()),
        intrinsic_absolute=float(np.abs(credit).mean()), shaped_return=float(np.mean([r['env_return'] for r in ledger])+credit.mean()),
        updates=len(records), affected_updates=sum(r['affected'] for r in records),
        description='Same-critic, same-trajectory epoch-one clipped PPO gradients before clipping/Adam; no advantage standardization; counterfactual environment reward uses the same policy moments')
    for scope, subset in [('all', records), ('affected', [r for r in records if r['affected']])]:
        summary[scope] = {}
        for key in records[0] if records else {}:
            if key.startswith(('advantage_', 'policy_gradient_', 'actor_gradient_')):
                values = [r[key] for r in subset if r[key] is not None]
                summary[scope][key] = dict(mean=float(np.mean(values)), min=float(np.min(values)), max=float(np.max(values))) if values else None
    (out / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(out)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
