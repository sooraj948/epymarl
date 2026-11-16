"""Episodic Cramped Room and Coordination Ring: MACA beta .2, 5M, four seeds."""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import time

from experiment_paths import create_run_directory
from run_comparison import ROOT, Job, run_pool
from run_episodic_overcooked_10m import build_jobs, report
from run_overcooked_comparison import sacred_run
from run_overcooked_layout_beta_sweep import LAYOUTS, canonical, locate, records

STEPS = 5_000_000
REFERENCE = ROOT / ('results/episodic_overcooked_eval100/'
    'cramped_room-K2__maca-b0p1+mappo__reward-norm__10m-eval100-fresh__4seeds__20261111T201601Z_c_1phghw')


def plan(out):
    originals = json.loads((REFERENCE/'commands.json').read_text())
    existing = records(('maca_mappo',))
    jobs = []
    for layout in LAYOUTS:
        for template in build_jobs(out/layout, STEPS, 2):
            if template['method']!='maca_mappo':
                continue
            prior = next(j for j in originals if j['method']=='maca_mappo' and j['seed']==template['seed'])
            path = sacred_run(prior['method'],prior['label'])
            if path is None:raise ValueError('Reference run must be complete')
            expected = json.loads((path/'config.json').read_text())
            expected['t_max'] = STEPS
            expected['env_args']['key'] = layout
            expected['maca']['beta'] = .2
            expected = canonical(expected)
            command = []
            for arg in template['command']:
                if arg.startswith('label='):
                    continue
                if arg.startswith('env_args.key='):
                    arg = f'env_args.key={layout}'
                if arg.startswith('maca.beta='):
                    arg = 'maca.beta=0.2'
                if arg.startswith('local_results_path='):
                    arg = f'local_results_path={out/"artifacts"/layout}'
                command.append(arg)
            identity = hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()[:12]
            label = f'episodic_K2_b02_{layout}_s{template["seed"]}_{identity}'
            command.append(f'label={label}')
            job = dict(template,layout=layout,beta=.2,label=label,command=command,
                       training_reward='20_per_delivery_plus_common_partial',expected_config=expected)
            matches = [(p,c,s) for p,c,s in existing if s in ('COMPLETED','RUNNING') and canonical(c)==expected]
            matches.sort(key=lambda item:(item[2]!='COMPLETED',-item[0].stat().st_mtime))
            if matches:
                p,c,status = matches[0]
                job.update(reuse_path=str(p.resolve()),source_label=c['label'],reuse_status=status)
            jobs.append(job)
    return jobs


def write_report(out,jobs):
    statuses = []
    per_seed,summary = [],[]
    for layout in LAYOUTS:
        destination = out/layout
        destination.mkdir(exist_ok=True)
        complete = []
        for job in jobs:
            if job['layout']!=layout:continue
            path,status = locate(job)
            statuses.append(dict(layout=layout,seed=job['seed'],status=status,
                                 sacred_path=str(path) if path else None))
            if path:
                assert canonical(json.loads((path/'config.json').read_text()))==job['expected_config'], f'Config drift: {path}'
            if status=='COMPLETED':
                # The original reporter locates runs by label and layout.
                complete.append(dict(job,label=job.get('source_label',job['label'])))
        report(destination,complete,layout)
        for name,rows in [('auc_per_seed.csv',per_seed),('auc_summary.csv',summary)]:
            with (destination/name).open() as stream:
                rows.extend(dict(layout=layout,**row) for row in csv.DictReader(stream))
    for name,rows in [('auc_per_seed.csv',per_seed),('auc_summary.csv',summary)]:
        with (out/name).open('w',newline='') as stream:
            fields = list(rows[0]) if rows else ['layout','method','metric']
            writer = csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (out/'run_status.json').write_text(json.dumps(statuses,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--report-only',action='store_true')
    args = parser.parse_args()
    if args.report_only and not args.output:parser.error('--report-only requires --output')
    out = (args.output or create_run_directory(ROOT/'results/episodic_overcooked_eval100',
        'cramped_room+coordination_ring-K2__maca-b0p2__reward-norm__5m-eval100-fresh__4seeds',args.dry_run)).resolve()
    manifest = out/'commands.json'
    jobs = json.loads(manifest.read_text()) if manifest.exists() else plan(out)
    if args.dry_run:
        print(json.dumps(dict(output=str(out),jobs=jobs),indent=2));return
    out.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        write_report(out,jobs);return
    with (out/'.launcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not manifest.exists():manifest.write_text(json.dumps(jobs,indent=2)+'\n')
        print(f'Output: {out}',flush=True)
        print(f'{len(jobs)} runs; {sum(bool(j.get("reuse_path")) for j in jobs)} matching existing runs',flush=True)
        write_report(out,jobs)
        for layout in LAYOUTS:
            selected = [j for j in jobs if j['layout']==layout]
            while any(locate(j)[1]=='RUNNING' for j in selected if j.get('reuse_path')):
                print(f'Waiting for matching {layout} trainers; no duplicate runs.',flush=True);time.sleep(30)
            pending = [j for j in selected if locate(j)[1]!='COMPLETED' and not j.get('reuse_path')]
            if pending:
                run_pool([Job(j['method'],j['seed'],j['command'],STEPS) for j in pending],
                         out/'logs'/layout,4,on_complete=lambda _:write_report(out,jobs))
            write_report(out,jobs)
        if any(locate(j)[1]!='COMPLETED' for j in jobs):raise RuntimeError('Some runs incomplete; see run_status.json')
        print('All episodic beta .2 runs complete; plots and AUC tables updated.',flush=True)


if __name__=='__main__':main()
