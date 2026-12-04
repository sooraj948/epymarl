"""Episodic Coordination Ring (K=2): MAPPO baseline, 5M steps, 4 seeds, eval100."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

from experiment_paths import create_run_directory
from run_comparison import ROOT, Job, run_pool
from run_episodic_overcooked_10m import build_jobs, report
from run_overcooked_layout_beta_sweep import canonical, locate, records

STEPS = 5_000_000
LAYOUT = 'coordination_ring'


def plan(out):
    existing = records(('mappo',))
    jobs = []
    for template in build_jobs(out, STEPS, 2):
        if template['method'] != 'mappo':
            continue
        command = []
        for arg in template['command']:
            if arg.startswith('label='):
                continue
            if arg.startswith('env_args.key='):
                arg = f'env_args.key={LAYOUT}'
            if arg.startswith('local_results_path='):
                arg = f'local_results_path={out / "artifacts"}'
            command.append(arg)
        identity = hashlib.sha256('\n'.join(command).encode()).hexdigest()[:12]
        label = f'episodic_K2_mappo_{LAYOUT}_s{template["seed"]}_{identity}'
        command.append(f'label={label}')
        job = dict(template, layout=LAYOUT, label=label, command=command,
                   training_reward='20_per_delivery_plus_common_partial')
        matches = [(p, c, s) for p, c, s in existing
                   if s in ('COMPLETED', 'RUNNING')
                   and c.get('label') == label
                   and c.get('env_args', {}).get('key') == LAYOUT]
        matches.sort(key=lambda item: (item[2] != 'COMPLETED', -item[0].stat().st_mtime))
        if matches:
            p, c, status = matches[0]
            job.update(reuse_path=str(p.resolve()), source_label=c['label'], reuse_status=status)
        jobs.append(job)
    return jobs


def write_report(out, jobs):
    statuses = []
    complete = []
    for job in jobs:
        path, status = locate(job)
        statuses.append(dict(layout=LAYOUT, seed=job['seed'], status=status,
                             sacred_path=str(path) if path else None))
        if status == 'COMPLETED':
            complete.append(dict(job, label=job.get('source_label', job['label'])))
    report(out, complete, LAYOUT)
    (out / 'run_status.json').write_text(json.dumps(statuses, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.report_only and not args.output:
        parser.error('--report-only requires --output')
    out = (args.output or create_run_directory(
        ROOT / 'results/episodic_overcooked_eval100',
        f'{LAYOUT}-K2__mappo__reward-norm__5m-eval100-fresh__4seeds',
        args.dry_run,
    )).resolve()
    manifest = out / 'commands.json'
    jobs = json.loads(manifest.read_text()) if manifest.exists() else plan(out)
    if args.dry_run:
        print(json.dumps(dict(output=str(out), jobs=jobs), indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        write_report(out, jobs)
        return
    with (out / '.launcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not manifest.exists():
            manifest.write_text(json.dumps(jobs, indent=2) + '\n')
        print(f'Output: {out}', flush=True)
        print(f'{len(jobs)} runs; {sum(bool(j.get("reuse_path")) for j in jobs)} matching existing runs', flush=True)
        write_report(out, jobs)
        while any(locate(j)[1] == 'RUNNING' for j in jobs if j.get('reuse_path')):
            print(f'Waiting for matching {LAYOUT} trainers; no duplicate runs.', flush=True)
            time.sleep(30)
        pending = [j for j in jobs if locate(j)[1] != 'COMPLETED' and not j.get('reuse_path')]
        if pending:
            run_pool([Job(j['method'], j['seed'], j['command'], STEPS) for j in pending],
                     out / 'logs', 4, on_complete=lambda _: write_report(out, jobs))
        write_report(out, jobs)
        if any(locate(j)[1] != 'COMPLETED' for j in jobs):
            raise RuntimeError('Some runs incomplete; see run_status.json')
        print('All episodic coordination_ring MAPPO runs complete; plots and AUC tables updated.', flush=True)


if __name__ == '__main__':
    main()

