"""Export the latest validated original/EPyMARL shaping-effect probes."""
from collections import defaultdict
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiment_paths import ROOT, create_run_directory, describe_jobs


def main():
    candidates = sorted((ROOT/'results/reward_effect').glob('*/observational_validation.json'))
    selected = {}
    for path in candidates:
        summary = json.loads(path.with_name('summary.json').read_text())
        kind = 'Original: advantage standardization' if 'original_' in path.parent.name else 'EPyMARL: ' + summary['normalization'] + ' reward standardization'
        selected[kind] = (path.parent, summary)
    assert len(selected) == 3
    jobs = [dict(method='orig-b0p1' if 'Original' in label else 'epy-'+('env' if s['normalization']=='environment' else 'shaped')+'-b0p1',
        seed=1587, budget_steps=10000, command=['--config=maca_mappo',
        'standardise_rewards='+str('Original' not in label),
        'maca.reward_standardization='+s.get('normalization','environment')]) for label, (_, s) in selected.items()]
    out = create_run_directory(ROOT/'results/reward_effect', describe_jobs(jobs,['8x8_2p2f_coop']))
    rows, sources = [], {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for label, (path, summary) in selected.items():
        sources[label] = str(path.relative_to(ROOT))
        updates = list(csv.DictReader((path/'updates.csv').open()))
        original = 'Original' in label
        flips = 'standardized_advantage_sign_flips' if original else 'advantage_sign_flips'
        for scope in ['all', 'affected']:
            s = summary[scope]
            rows.append(dict(implementation=label, scope=scope, episodes=summary['episodes'],
                environment_steps=summary['environment_steps'], env_return=summary['env_return'],
                intrinsic_return=summary['intrinsic_return'], absolute_intrinsic=summary['intrinsic_absolute'],
                scored_fraction=summary['scored_fraction'],
                updates=summary.get('per_agent_updates',summary.get('updates')),
                affected_updates=summary.get('affected_agent_updates',summary.get('affected_updates')),
                mean_actor_gradient_change_percent=100*s['actor_gradient_relative_change']['mean'],
                max_actor_gradient_change_percent=100*s['actor_gradient_relative_change']['max'],
                mean_actor_gradient_cosine=s['actor_gradient_cosine']['mean'],
                mean_advantage_sign_flip_percent=100*s[flips]['mean']))
        groups = defaultdict(list)
        for row in updates:
            step = int(row['episode_end'])*50 if original else int(row['t_env'])
            groups[step].append(row)
        x = sorted(groups)
        for ax, key in zip(axes, ['actor_gradient_relative_change', flips]):
            ax.plot(x,[100*np.mean([float(r[key]) for r in groups[t]]) for t in x],marker='.',label=label)
            ax.set_xlabel('Training environment steps')
            ax.grid(alpha=.2)
    axes[0].set_ylabel('Actor gradient change relative to unshaped (%)')
    axes[1].set_ylabel('Advantage sign flips (%)')
    axes[0].legend(fontsize=8)
    fig.suptitle('8×8 2p2f cooperative; seed 1587; β cap 0.1\nSame-batch comparisons, first PPO epoch; original agents averaged for plotting')
    fig.savefig(out/'gradient_effect.png',dpi=170)
    fig.savefig(out/'gradient_effect.pdf')
    with (out/'comparison.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    print(out)
    for row in rows:
        if row['scope']=='affected':print(row)


if __name__=='__main__':
    main()
