"""Repeat standard delivery+partial MACA at beta .05; reuse .1/MAPPO baselines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from experiment_paths import create_run_directory, settings_for
from run_comparison import ROOT, Job, run_pool
from run_overcooked_comparison import sacred_run
from run_overcooked_delivery_shaped import report

DEFAULT_SUITE = ROOT / ('results/overcooked_delivery_shaped/'
    'cramped_room__maca-b0p1+mappo+qmix__reward-norm__5m-delivery+partial__4seeds__20261111T162246Z_m4_p0811')


def comparison(out, jobs):
    report(out, jobs)
    with (out / 'auc_comparison.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        groups.setdefault((row['method'], row['metric']), []).append(row)
    with (out / 'aggregate_comparison.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'metric', 'seeds', 'final_return_mean',
                         'final_return_sd', 'normalized_auc_mean', 'normalized_auc_sd'])
        for (method, metric), group in groups.items():
            final = np.array([float(row['final_return']) for row in group])
            auc = np.array([float(row['normalized_auc']) for row in group])
            writer.writerow([method, metric, len(group), final.mean(),
                             final.std(ddof=1) if len(group)>1 else 0,
                             auc.mean(), auc.std(ddof=1) if len(group)>1 else 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, default=DEFAULT_SUITE)
    parser.add_argument('--output', type=Path, help='Reuse a previously created beta-.05 launch directory')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    suite = args.suite.resolve()
    original = json.loads((suite / 'commands.json').read_text())
    out = args.output or create_run_directory(suite,
        'cramped_room__maca-b0p05-vs-b0p1+mappo__reward-norm__5m-delivery+partial__4seeds', args.dry_run)
    out = out.resolve()
    jobs, baselines = [], []
    for prior in original:
        if prior['method'] not in ('maca_mappo', 'mappo'):
            continue
        assert prior['training_reward'] == '20_per_delivery_plus_common_partial'
        assert prior['budget_steps'] == 5_000_000 and prior['fresh_start']
        baseline = dict(prior, report_method=('MACA beta=0.1' if prior['method']=='maca_mappo' else 'MAPPO'))
        assert sacred_run(prior['method'], prior['label']) is not None, 'Baseline must be complete'
        baselines.append(baseline)
        if prior['method'] != 'maca_mappo':
            continue
        cmd = []
        for arg in prior['command']:
            if arg.startswith('label='):
                continue
            if arg == 'maca.beta=0.1':
                arg = 'maca.beta=0.05'
            if arg.startswith('local_results_path='):
                arg = f'local_results_path={out / "artifacts"}'
            cmd.append(arg)
        label = f'overcooked_delivery_shaped_maca_b005_s{prior["seed"]}_' + hashlib.sha256(
            '\n'.join(cmd).encode()).hexdigest()[:12]
        cmd.append(f'label={label}')
        job = dict(prior, command=cmd, label=label, report_method='MACA beta=0.05')
        # Prove that the training overrides differ only in beta and output metadata.
        old, new = settings_for(prior), settings_for(job)
        assert {k for k in old.keys() | new.keys() if old.get(k)!=new.get(k)} == {
            'maca.beta', 'local_results_path', 'label'}
        assert new['env_args.reward_type']=='delivery_shaped' and new['common_reward']=='True'
        assert not any(a.startswith('checkpoint_path=') for a in cmd)
        jobs.append(job)
    assert sorted(j['seed'] for j in jobs)==[1587,2398,2875,3370]
    if args.dry_run:
        print(json.dumps(dict(output=str(out), jobs=jobs, baselines=baselines), indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'commands.json'
    if manifest.exists() and json.loads(manifest.read_text())!=jobs:
        raise ValueError('Existing manifest differs; refusing to overwrite')
    manifest.write_text(json.dumps(jobs, indent=2)+'\n')
    # Reuse identical completed .05 runs even if another output directory was used.
    for job in jobs:
        for config in (ROOT/'results/sacred/maca_mappo/cramped_room').glob('*/config.json'):
            resolved = json.loads(config.read_text())
            if resolved.get('seed')!=job['seed'] or resolved.get('maca',{}).get('beta')!=.05:
                continue
            run = json.loads(config.with_name('run.json').read_text())
            if run.get('status')!='COMPLETED':
                continue
            # Compare to the complete original resolved config, changing only beta.
            baseline = next(b for b in baselines if b['method']=='maca_mappo' and b['seed']==job['seed'])
            source = json.loads((sacred_run(baseline['method'], baseline['label'])/'config.json').read_text())
            source['maca']['beta'] = .05
            ignored = {'label','local_results_path','unique_token'}
            if {k:v for k,v in source.items() if k not in ignored} == {k:v for k,v in resolved.items() if k not in ignored}:
                job['label'] = resolved['label']
                print(f'Reusing completed seed {job["seed"]}: {config.parent}', flush=True)
                break
    (out / 'comparison_commands.json').write_text(json.dumps(jobs+baselines, indent=2)+'\n')
    print(f'Output: {out}', flush=True)
    comparison(out, jobs+baselines)
    pending = [j for j in jobs if sacred_run(j['method'],j['label']) is None]
    if pending:
        run_pool([Job(j['method'],j['seed'],j['command'],j['budget_steps']) for j in pending],
                 out/'logs'/'maca_mappo', 4, on_complete=lambda _:comparison(out,jobs+baselines))
    comparison(out, jobs+baselines)
    print('All beta .05 runs complete; comparison plots and AUC tables updated.', flush=True)


if __name__=='__main__':
    main()
