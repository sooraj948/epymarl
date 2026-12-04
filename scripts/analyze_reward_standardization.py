"""Reconstruct training reward returns from existing MACA episode ledgers."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiment_paths import ROOT, create_run_directory, describe_jobs, open_ledger, resolve_ledger_path


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reconstruct(row, mean, std):
    """Center environment once; intrinsic contribution is scaled, never centered."""
    credit = np.asarray(row['applied_credit'], dtype=float)
    env, length = row['env_return'], row['episode_length']
    env_std = (env - length * mean) / std
    return dict(env_raw=env, intrinsic_raw=float(credit.mean()),
                shaped_raw=float(env + credit.mean()), env_std=env_std,
                intrinsic_std=float(credit.mean() / std),
                total_std=float(env_std + credit.mean() / std))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=1587)
    args = parser.parse_args()
    specs = [
        ('8x8', 'lbf3tasks__*__2m-4m*', [0.1], 'Foraging-8x8-2p-2f-coop-v3'),
        ('8x8', '8x8_2p2f_coop__*__no-reward-norm__1m*', [0.1], 'Foraging-8x8-2p-2f-coop-v3'),
        ('10x10', '10x10_3p3f__maca-b0p08-0p1-0p15__reward-norm__4m*', [0.08, 0.1], 'Foraging-10x10-3p-3f-v3'),
        ('10x10', '10x10_3p3f__*__shaped-reward-norm__4m*', [0.08, 0.1], 'Foraging-10x10-3p-3f-v3'),
    ]
    selected = []
    for task, pattern, betas, env in specs:
        for suite in sorted((ROOT / 'results/shared_suite').glob(pattern)):
            for manifest in sorted(suite.glob(f'*/maca/*seed{args.seed}_*/manifest.json')):
                config = json.loads(manifest.read_text())['config']
                if config['env_args']['key'].split(':')[-1] != env or config['maca']['beta'] not in betas:
                    continue
                selected.append((task, manifest, config))
    if len(selected) != 6:
        raise ValueError(f'Expected six matching runs, found {len(selected)}')
    jobs = [dict(method='maca_beta_' + str(c['maca']['beta']), seed=args.seed,
                 budget_steps=10000, command=['--config=maca_mappo',
                    'standardise_rewards=' + str(c['standardise_rewards']),
                    'maca.reward_standardization=' + c['maca'].get('reward_standardization', 'environment')])
            for _, _, c in selected]
    output = create_run_directory(ROOT / 'results/reward_analysis', describe_jobs(jobs, ['8x8_2p2f_coop', '10x10_3p3f']))
    sources, summaries, bins = [], [], []
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    metrics = ['env_raw', 'intrinsic_raw', 'shaped_raw', 'env_std', 'intrinsic_std', 'total_std']
    for task, manifest, config in selected:
        mode = config['maca'].get('reward_standardization', 'environment') if config['standardise_rewards'] else 'none'
        label = f"{task}_beta{config['maca']['beta']}_{mode}"
        policy = None
        sacred = None
        if mode == 'shaped':
            matches = []
            for path in (ROOT / 'results/sacred/maca_mappo' / config['env_args']['key']).glob('*/config.json'):
                saved = json.loads(path.read_text())
                if all(saved.get(k) == config.get(k) for k in ['label', 'seed', 't_max', 'maca']):
                    matches.append(path)
            if len(matches) != 1:
                raise ValueError(f'{label}: ambiguous Sacred match {matches}')
            sacred = matches[0].with_name('metrics.json')
            data = json.loads(sacred.read_text())
            moments = [dict(zip(data['maca/policy_reward_' + k]['steps'], data['maca/policy_reward_' + k]['values'])) for k in ['mean', 'std']]
            policy = {step: (mean, moments[1][step]) for step, mean in moments[0].items()}
        rows = []
        with open_ledger(manifest.with_name('credit_episodes.jsonl')) as stream:
            for line in stream:
                row = json.loads(line)
                mean, std = ((0., 1.) if mode == 'none' else policy[row['t_env']] if policy else (row['reward_mean'], row['reward_std']))
                assert np.isfinite([mean, std]).all() and std > 0
                values = reconstruct(row, mean, std)
                # Verify the full per-agent decomposition, including signed credit.
                direct = (row['env_return'] + np.asarray(row['applied_credit']) - row['episode_length'] * mean) / std
                assert np.isclose(direct.mean(), values['total_std'], rtol=1e-6, atol=1e-6)
                if row.get('scored'):
                    assert np.allclose(np.asarray(row['normalized_credit']) * row['effective_weight'], row['applied_credit'])
                rows.append(dict(episode=row['episode'], t_env=row['t_env'], length=row['episode_length'],
                                 mean=mean, std=std, scored=int(row['scored']),
                                 positive_credit_fraction=float(np.mean(np.asarray(row['applied_credit']) > 0)),
                                 negative_credit_fraction=float(np.mean(np.asarray(row['applied_credit']) < 0)),
                                 intrinsic_abs=float(np.abs(row['applied_credit']).mean()),
                                 intrinsic_std_abs=float(np.abs(row['applied_credit']).mean() / std), **values))
        write_csv(output / (label + '_episodes.csv'), rows)
        last = rows[-1]['t_env']
        for window, subset in [('first10k', [r for r in rows if r['t_env'] <= 10000]),
                               ('full', rows), ('last10k', [r for r in rows if r['t_env'] > last - 10000])]:
            summaries.append(dict(run=label, window=window, episodes=len(subset),
                                  first_step=subset[0]['t_env'], last_step=subset[-1]['t_env'],
                                  **{k: float(np.mean([r[k] for r in subset])) for k in rows[0] if k not in ['episode', 't_env']}))
        grouped = defaultdict(list)
        for row in rows:
            grouped[(row['t_env'] - 1) // 10000].append(row)
        for bucket, subset in sorted(grouped.items()):
            bins.append(dict(run=label, t_env=float(np.mean([r['t_env'] for r in subset])), episodes=len(subset),
                             **{k: float(np.mean([r[k] for r in subset])) for k in metrics}))
        for ax, metric in zip(axes.flat, metrics):
            series = [b for b in bins if b['run'] == label]
            ax.plot([b['t_env'] for b in series], [b[metric] for b in series], label=label)
            ax.set(title=metric, xlabel='Environment steps', ylabel='Mean episode return')
            ax.axhline(0, color='gray', linewidth=0.5)
        sources.append(dict(run=label, manifest=str(manifest.relative_to(ROOT)), sacred_metrics=str(sacred.relative_to(ROOT)) if sacred else None,
                            ledger_bytes=resolve_ledger_path(manifest.with_name('credit_episodes.jsonl')).stat().st_size,
                            episodes=len(rows), last_step=last))
    axes.flat[0].legend(fontsize=6)
    fig.savefig(output / 'reward_progression.png', dpi=160)
    fig.savefig(output / 'reward_progression.pdf')
    write_csv(output / 'summary.csv', summaries)
    write_csv(output / 'progression_10k_bins.csv', bins)
    (output / 'sources.json').write_text(json.dumps(sources, indent=2) + '\n')
    print(output)
    for row in summaries:
        print(row)


if __name__ == '__main__':
    main()
