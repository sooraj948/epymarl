"""Compare vanilla against the best completed compatible MACA cohort per LBF task."""

import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from experiment_paths import create_run_directory, resolve_result_path
from plot_shared_suite import metric_series, write_csv
from summarize_lbf_cf_auc import normalized_auc

ROOT=Path(__file__).resolve().parents[1]
SEEDS=(1587,2398,2875,3370)
TASKS=('8x8-2p-2f-coop','8x8-3p-2f','10x10-3p-3f','15x15-4p-3f','15x15-3p-5f')
BASELINE_IDS=((5,6,7,8),(5,6,7,8),(4,5,6,7),(1,2,3,4),(5,6,7,8))
SCIENTIFIC_KEYS=('action_selector','agent','agent_output_type','batch_size','batch_size_run','buffer_size',
    'common_reward','critic_type','entropy_coef','epochs','eps_clip','gamma','grad_norm_clip','hidden_dim',
    'lr','mac','mask_before_softmax','obs_agent_id','obs_individual_obs','obs_last_action','q_nstep',
    'reward_scalarisation','runner','standardise_returns','standardise_rewards','target_update_interval_or_tau','use_rnn')


def exact_paired_pvalue(differences):
    """Two-sided sign-flip permutation test of the paired mean difference."""
    d=np.asarray(differences,dtype=float)
    if d.ndim!=1 or not len(d) or not np.isfinite(d).all():raise ValueError('Need finite paired differences')
    perm=np.asarray(list(itertools.product((-1.,1.),repeat=len(d))))
    values=np.abs((perm*d).mean(axis=1));observed=abs(float(d.mean()))
    return float(np.mean(values>=observed-1e-14))


def load(path):
    path=resolve_result_path(path)
    c=json.loads((path/'config.json').read_text());r=json.loads((path/'run.json').read_text())
    if r['status']!='COMPLETED':raise ValueError('Incomplete run')
    data=(path/'metrics.json').read_bytes();metrics=json.loads(data)
    metric_series(metrics,'test_return_mean')
    return {'folder':str(path),'config':c,'metrics':metrics,'sha256':hashlib.sha256(data).hexdigest()}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    output=args.output or create_run_directory(ROOT/'results/auc_comparisons',
        'lbf5tasks__vanilla+best-maca__reward-norm__2m-3m__4seeds')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summary=[];candidate_rows=[];individual=[];metadata=[];source_rows=[]
    for task,ids in zip(TASKS,BASELINE_IDS):
        env='lbforaging:Foraging-'+task+'-v3'
        cap=2_000_000 if task.startswith('8x8') else 3_000_000
        vanilla={}
        for rid in ids:
            run=load(ROOT/'results/sacred/mappo'/env/str(rid))
            vanilla[run['config']['seed']]=run
        assert set(vanilla)==set(SEEDS)
        groups=defaultdict(dict);excluded=[]
        for path in (ROOT/'results/sacred/maca_mappo'/env).glob('*/config.json'):
            try:
                c=json.loads(path.read_text())
                if c.get('t_max',0)<cap or not c.get('standardise_rewards') or c.get('seed') not in SEEDS:continue
                if c.get('name','').startswith('cf7_'):continue # Explicit previous exclusion persists.
                run=load(path.parent)
                base=vanilla[c['seed']]['config']
                if any(c.get(k)!=base.get(k) for k in SCIENTIFIC_KEYS):
                    excluded.append({'folder':str(path.parent),'reason':'different policy/critic/normalization parameters'});continue
                if c['env_args']!=base['env_args']:
                    excluded.append({'folder':str(path.parent),'reason':'different environment parameters'});continue
                group=(c['label'],c['name'],c['t_max'])
                if c['seed'] in groups[group]:raise RuntimeError(f'Duplicate seed: {group}')
                groups[group][c['seed']]=run
            except (ValueError,KeyError,json.JSONDecodeError) as error:
                excluded.append({'folder':str(path.parent),'reason':str(error)})
        cohorts={name:runs for name,runs in groups.items() if set(runs)==set(SEEDS)}
        if not cohorts:raise ValueError(f'No completed compatible MACA cohort for {task}')
        all_runs=list(vanilla.values())+[r for runs in cohorts.values() for r in runs.values()]
        all_series=[metric_series(r['metrics'],'test_return_mean') for r in all_runs]
        start=max(x[0] for x,y in all_series);stop=min(cap,min(x[-1] for x,y in all_series))
        def aucs(runs):return np.array([normalized_auc(*metric_series(runs[s]['metrics'],'test_return_mean'),start,stop) for s in SEEDS])
        baseline=aucs(vanilla)
        scored={name:aucs(runs) for name,runs in cohorts.items()}
        best=max(scored,key=lambda k:float(scored[k].mean()));best_aucs=scored[best]
        delta=best_aucs-baseline;p=exact_paired_pvalue(delta)
        for method,values in [('Vanilla',baseline),('MACA',best_aucs)]:
            summary.append({'task':task,'method':method,'mean_auc':float(values.mean()),
                'sample_sd':float(values.std(ddof=1)),'cross_seed_variance':float(values.var(ddof=1)),
                'seeds_below_vanilla':int(np.count_nonzero(delta<-.01)) if method=='MACA' else '',
                'two_sided_exact_p':p if method=='MACA' else '',
                'start_step':float(start),'stop_step':float(stop),'n_seeds':4})
            for seed,value in zip(SEEDS,values):
                individual.append({'task':task,'method':method,'seed':seed,'auc':float(value),
                    'delta_vs_vanilla':float(value-baseline[SEEDS.index(seed)])})
        for name,values in sorted(scored.items(),key=lambda p:-p[1].mean()):
            c=cohorts[name][SEEDS[0]]['config']
            candidate_rows.append({'task':task,'name':name[1],'label':name[0], 'beta':c['maca']['beta'],
                'reward_standardization':c['maca'].get('reward_standardization','environment'),
                'mean_auc':float(values.mean()),'sample_sd':float(values.std(ddof=1)),
                'selected':name==best})
        metadata.append({'task':task,'candidate_count':len(cohorts),'selected_name':best[1],
            'selected_label':best[0],'selected_maca_config':cohorts[best][SEEDS[0]]['config']['maca'],
            'window':[float(start),float(stop)],'paired_differences':delta.tolist(),
            'unadjusted_exact_p':p,'excluded_records':excluded,
            'baseline_runtime_note':'Seed 1587 is an imported historical CUDA run; other seeds ran on CPU.' if task==TASKS[0] else None})
        selected_config=cohorts[best][SEEDS[0]]['config']
        manifest_root=resolve_result_path(selected_config['local_results_path'])/'maca'
        manifests=list(manifest_root.glob(selected_config['name']+'_seed1587*/manifest.json'))
        if len(manifests)==1:
            manifest=json.loads(manifests[0].read_text())
            metadata[-1].update(selected_level_inputs=manifest.get('maca_config',{}).get('occupancy_level_input',False),
                                selected_manifest=str(manifests[0]))
        for method,runs in [('Vanilla',vanilla),*[(name[1],rs) for name,rs in cohorts.items()]]:
            for seed,r in runs.items():source_rows.append({'task':task,'method':method,'seed':seed,
                'folder':r['folder'],'metrics_sha256':r['sha256']})
    write_csv(output/'summary.csv',summary);write_csv(output/'per_seed.csv',individual)
    write_csv(output/'candidate_ranking.csv',candidate_rows)
    (output/'metadata.json').write_text(json.dumps({'metric':'test_return_mean','seeds':SEEDS,
        'auc':'piecewise-linear normalized AUC over common support within each task and all eligible cohorts',
        'test':'two-sided exact paired sign-flip permutation of mean AUC difference, all 16 assignments',
        'selection':'highest observed mean AUC among completed compatible four-seed reward-normalized MACA cohorts',
        'p_value_caveat':'Unadjusted exploratory p-values; selected best on the same seeds. No post-selection or multi-task correction.',
        'tie_tolerance':.01,'variance':'sample AUC variance ddof=1','excluded_group_7':True,
        'tasks':metadata,'sources':source_rows},indent=2)+'\n')
    print('OUTPUT',output.resolve());print(json.dumps(summary,indent=2))
    print('SELECTED',json.dumps([{k:v for k,v in r.items() if k in ['task','candidate_count','selected_name','paired_differences']} for r in metadata],indent=2))


if __name__=='__main__':main()
