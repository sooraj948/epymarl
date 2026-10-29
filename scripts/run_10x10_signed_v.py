"""Four 2M-step 10x10 3p3f splice ±V MACA runs, beta .07; reuse vanilla."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile

from experiment_paths import create_run_directory, describe_jobs, resolve_result_path
from plot_lbf_experiment import plot_experiment
from run_comparison import Job, ROOT, print_resources, resources, run_pool
from run_lbf_cf_experiments import stages_for as cf_stages
from run_lbf_level_experiments import existing_baseline, new_runs, preflight


def make_stage(output):
    stage=cf_stages(output,[3])[0]
    method='maca_signed_v_b0p07'
    stage.update(number=1,method=method,budget_steps=2_000_000,output=str(output),shape_nonperfect=True,
        plot_labels={'mappo':'Vanilla MAPPO',method:'MACA'},
        plot_colors={'mappo':'#2563eb',method:'#dc2626'},
        plot_title='10×10 3p3f',
        plot_note='MACA: splice ±V, β max=.07, agent + food levels; nonperfect episodes')
    for job in stage['jobs']:
        settings={'t_max':2_000_000,'maca.beta':.07,'maca.shape_nonperfect':True,
                  'maca.counterfactual_mode':'splice','maca.score_kind':'mean_value',
                  'maca.return_sign_switch':True,'local_results_path':str(output),
                  'label':Path(output).name,'name':f'{method}_{Path(output).name}'}
        job['method']=method;job['budget_steps']=2_000_000
        job['command']=[a for a in job['command'] if a.split('=',1)[0] not in settings]
        job['command'] += [f'{k}={v}' for k,v in settings.items()]
    return stage


def run(stage,output,parallel):
    status=output/'campaign_status.json'
    def record(state,**extra):
        temporary=status.with_suffix('.tmp')
        temporary.write_text(json.dumps({'status':state,**extra},indent=2)+'\n')
        temporary.replace(status)
    try:
        # Validate and pin the existing baseline before starting MACA jobs.
        baseline=existing_baseline(stage)
        done=new_runs(stage,True,required=False)
        pending=[Job(**j) for j in stage['jobs'] if j['seed'] not in done]
        record('running',phase='training',completed_seeds=sorted(done))
        print(f'{len(pending)} MACA jobs pending; vanilla reused, zero vanilla jobs.',flush=True)
        if pending:run_pool(pending,output,parallel)
        record('running',phase='plotting')
        cohorts={'mappo':baseline,stage['method']:new_runs(stage,True)}
        source={'stage':{k:v for k,v in stage.items() if k!='jobs'},'cohorts':cohorts,'limit':2_000_000}
        (output/'comparison_sources.json').write_text(json.dumps(source,indent=2)+'\n')
        plot_experiment(stage,cohorts,output)
        record('completed',phase='completed')
    except BaseException as error:
        record('cancelled' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tmux',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--max-parallel',type=int,default=4)
    args=parser.parse_args(argv)
    if args.max_parallel<1:parser.error('Concurrency must be positive')
    if args.dry_run and (args.tmux or args.resume):parser.error('Use --dry-run separately')
    parent=ROOT/'results/lbf_signed_v'
    if args.tmux:
        parent.mkdir(parents=True,exist_ok=True)
        session='epymarl-maca'
        if subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode:
            subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT)],check=True)
        fd,log=tempfile.mkstemp(prefix='launch_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',suffix='.log',dir=parent)
        os.close(fd)
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--max-parallel',str(args.max_parallel)]
        if args.resume:command+=['--resume',str(resolve_result_path(args.resume))]
        window=subprocess.check_output(['tmux','new-window','-d','-P','-F','#{window_id}',
            '-t',session+':','-n','10x10-signed-v-b0p07','-c',str(ROOT),
            f'exec {shlex.join(command)} >> {shlex.quote(log)} 2>&1'],text=True).strip()
        print(f'Started {session} window {window}; log: {log}',flush=True)
        return 0
    if args.resume:
        output=resolve_result_path(args.resume)
        stage=json.loads((output/'experiment_plan.json').read_text())[0]
    else:
        preview=make_stage(parent/'preview')
        output=create_run_directory(parent,describe_jobs(preview['jobs'],['10x10_3p3f']),args.dry_run)
        stage=make_stage(output)
    print('Output:',output,flush=True)
    preflight([stage])
    if args.dry_run:
        for job in stage['jobs']:print(shlex.join(job['command']))
        print('Vanilla: reuse existing four completed seeds, cap plots at 2M.')
        return 0
    with (output/'.campaign.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This campaign is already running')
        if not args.resume:
            (output/'experiment_plan.json').write_text(json.dumps([stage],indent=2)+'\n')
            (output/'commands.json').write_text(json.dumps(stage['jobs'],indent=2)+'\n')
        print_resources(resources(),args.max_parallel,10)
        previous={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
        def cancel(signum,frame):raise KeyboardInterrupt
        for sig in previous:signal.signal(sig,cancel)
        try:run(stage,output,args.max_parallel)
        except KeyboardInterrupt:return 130
        finally:
            for sig,handler in previous.items():signal.signal(sig,handler)
    return 0


if __name__=='__main__':raise SystemExit(main())
