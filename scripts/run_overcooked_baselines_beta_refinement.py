"""Add prescribed QMIX/COMA baselines and MACA beta .15/.25/.3/.35 on two layouts."""
import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import time

import yaml

from experiment_paths import create_run_directory
from run_comparison import ROOT, Job, run_pool
from run_overcooked_beta005 import DEFAULT_SUITE
from run_overcooked_layout_beta_sweep import (
    LAYOUTS, SEEDS, STEPS, canonical, locate, plan, records, report,
)

BETAS = (.15, .25, .3, .35)
PREVIOUS = ROOT / ('results/overcooked_delivery_shaped/'
    'cramped_room+coordination_ring__maca-b0p1-0p01-0p2-0p5+mappo__reward-norm__5m__4seeds__20261114T021449Z_88g5avig')


def merge(target, updates):
    for key, value in updates.items():
        if isinstance(value, dict):
            merge(target.setdefault(key, {}), value)
        else:
            target[key] = value
    return target


def resolve(command, method):
    """Mirror main.py's config merge, so reuse requires every training setting."""
    config = {}
    for file in ('default.yaml', 'envs/overcooked_delivery_shaped.yaml', f'algs/{method}.yaml'):
        merge(config, yaml.safe_load((ROOT/'src/config'/file).read_text()))
    for arg in command[command.index('with')+1:]:
        key, value = arg.split('=', 1)
        branch = config
        parts = key.split('.')
        for name in parts[:-1]:
            branch = branch.setdefault(name, {})
        branch[parts[-1]] = yaml.safe_load(value)
    return canonical(config)


def build(out, previous):
    original = json.loads((DEFAULT_SUITE/'commands.json').read_text())
    existing = records(('qmix', 'coma'))
    baselines = []
    for layout in LAYOUTS:
        for method in ('qmix', 'coma'):
            for seed in SEEDS:
                prior = next(j for j in original if j['method']=='qmix' and j['seed']==seed)
                command = []
                for arg in prior['command']:
                    if arg.startswith('label='):
                        continue
                    if arg.startswith('--config='):
                        arg = f'--config={method}'
                    if arg.startswith('env_args.key='):
                        arg = f'env_args.key={layout}'
                    if arg.startswith('local_results_path='):
                        arg = f'local_results_path={out/"artifacts"/layout/method}'
                    if method=='coma' and arg.startswith('lr='):
                        arg = 'lr=0.0003'
                    command.append(arg)
                if method=='coma':
                    command.append('entropy_coef=0.001')
                expected = resolve(command, method)
                assert expected['obs_last_action'] is False and expected['use_rnn'] is True
                assert expected['env_args']['reward_type']=='delivery_shaped' and expected['common_reward']
                identity = hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()[:12]
                label = f'overcooked_delivery_{layout}_{method}_s{seed}_{identity}'
                command.append(f'label={label}')
                job = dict(layout=layout,method=method,variant=method,beta=None,seed=seed,
                           label=label,command=command,budget_steps=STEPS,fresh_start=True,
                           training_reward='20_per_delivery_plus_common_partial',expected_config=expected)
                matches = [(p,c,s) for p,c,s in existing if s in ('COMPLETED','RUNNING')
                           and canonical(c)==expected]
                matches.sort(key=lambda item:(item[2]!='COMPLETED',-item[0].stat().st_mtime))
                if matches:
                    p,c,status = matches[0]
                    job.update(reuse_path=str(p.resolve()),reuse_status=status,source_label=c['label'])
                baselines.append(job)
    maca = plan(DEFAULT_SUITE, out, betas=BETAS, include_mappo=False)
    historical = json.loads((previous/'commands.json').read_text())
    for prior in historical:
        path,status = locate(prior)
        assert status=='COMPLETED', f'Previous comparison must be complete: {prior["label"]}'
        prior.update(reuse_path=str(path.resolve()),reuse_status=status)
    return baselines+maca, historical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-suite',type=Path,default=PREVIOUS)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--report-only',action='store_true')
    args = parser.parse_args()
    if args.report_only and not args.output:parser.error('--report-only requires --output')
    out = (args.output or create_run_directory(ROOT/'results/overcooked_delivery_shaped',
        'cramped_room+coordination_ring__qmix+coma+maca-b0p15-0p25-0p3-0p35__reward-norm__5m__4seeds',
        args.dry_run)).resolve()
    manifest = out/'commands.json'
    if manifest.exists():
        jobs = json.loads(manifest.read_text())
        historical = json.loads((out/'historical_comparison_commands.json').read_text())
    else:
        jobs,historical = build(out,args.previous_suite.resolve())
    if args.dry_run:
        print(json.dumps(dict(output=str(out),jobs=jobs,historical=historical),indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    all_jobs = jobs+historical
    if args.report_only:
        report(out,all_jobs);return
    with (out/'.launcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not manifest.exists():
            manifest.write_text(json.dumps(jobs,indent=2)+'\n')
            (out/'historical_comparison_commands.json').write_text(json.dumps(historical,indent=2)+'\n')
        print(f'Output: {out}',flush=True)
        print(f'{len(jobs)} requested runs; {sum(bool(j.get("reuse_path")) for j in jobs)} reused; '
              f'{len(historical)} historical comparison runs',flush=True)
        report(out,all_jobs)
        # Finish QMIX/COMA on both layouts first, then run the four new MACA betas.
        groups = list(dict.fromkeys((j['layout'],j['variant']) for j in jobs))
        for layout,variant in groups:
            selected = [j for j in jobs if (j['layout'],j['variant'])==(layout,variant)]
            while any(locate(j)[1]=='RUNNING' for j in selected if j.get('reuse_path')):
                print(f'Waiting for matching {layout}/{variant}; not launching duplicates.',flush=True)
                time.sleep(30)
            pending = [j for j in selected if locate(j)[1]!='COMPLETED' and not j.get('reuse_path')]
            if pending:
                run_pool([Job(j['method'],j['seed'],j['command'],STEPS) for j in pending],
                         out/'logs'/layout/variant,4,on_complete=lambda _:report(out,all_jobs))
            report(out,all_jobs)
        failed = [j for j in jobs if locate(j)[1]!='COMPLETED']
        if failed:raise RuntimeError(f'{len(failed)} runs incomplete; see run_status.json')
        print('All baselines and beta refinements complete; comparison reports updated.',flush=True)


if __name__=='__main__':main()
