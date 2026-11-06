"""Benchmark config fidelity and resource bounds, without launching trainers."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_smac_benchmark import DEFAULT_SEEDS, benchmark_jobs, pool_limit


def test_benchmark_preserves_stock_learning_settings():
    assert DEFAULT_SEEDS == (1587, 2398, 2875, 3370)
    jobs = benchmark_jobs(SimpleNamespace(maps=['3m', '2s3z'], seeds=DEFAULT_SEEDS,
                                          steps=2050000, device='cpu'))
    assert len(jobs) == len({j['key'] for j in jobs}) == 24
    for job in jobs:
        stock = yaml.safe_load((ROOT / 'src/config/algs' / (job['method'] + '.yaml')).read_text())
        for key, value in stock.items():
            if key != 't_max':
                assert job['config'][key] == value, (job['method'], key)
        assert job['config']['t_max'] == 2050000
        assert job['config']['test_nepisode'] == 100
        assert job['config']['test_interval'] == job['config']['log_interval'] == 50000
        assert job['config']['env_args']['game_version'] == '4.10'
        assert job['config']['use_cuda'] is False
        assert job['config']['save_model'] is True
    cuda = benchmark_jobs(SimpleNamespace(maps=['3m'], seeds=[1], steps=2050000, device='cuda'))
    assert all(j['config']['use_cuda'] is True for j in cuda)
    assert not ({j['key'] for j in jobs} & {j['key'] for j in cuda})


def test_parallel_limit_respects_cpu_and_memory():
    assert pool_limit(dict(effective_cpu_cores=128, memory_headroom_bytes=126 * 1024**3), 3) == 3
    assert pool_limit(dict(effective_cpu_cores=24, memory_headroom_bytes=126 * 1024**3), 6) == 2
    assert pool_limit(dict(effective_cpu_cores=128, memory_headroom_bytes=20 * 1024**3), 6) == 1


def test_sparse_mappo_keeps_stock_algorithm_and_separates_identity():
    settings = dict(maps=['3m', '2s3z'], seeds=DEFAULT_SEEDS, steps=4000000, device='cpu', algorithms=['mappo'])
    sparse = benchmark_jobs(SimpleNamespace(**settings, reward_mode='sparse'))
    dense = benchmark_jobs(SimpleNamespace(**settings, reward_mode='dense'))
    assert len(sparse) == 8
    assert not ({j['key'] for j in sparse} & {j['key'] for j in dense})
    for job in sparse:
        assert job['method'] == 'mappo'
        assert job['config']['env_args']['reward_sparse'] is True
        assert job['config']['env_args']['reward_scale'] is False
        assert job['config']['t_max'] == 4000000
        assert job['config']['batch_size_run'] == job['config']['batch_size'] == 10
        assert job['config']['standardise_rewards'] is True


def test_auc_summary_uses_common_support_and_sample_sd(tmp_path):
    import csv
    import numpy as np
    from run_smac_baselines import write_auc_summary
    job = dict(method='mappo', seed=1587, budget_steps=10)
    curves = {('sc2', '3m', 'test_return_mean'): [
        (job, np.array([0, 10]), np.array([0., 1.])),
        (dict(job, seed=2398), np.array([2, 10, 12]), np.array([0., 0., 1.]))]}
    write_auc_summary(curves, tmp_path)
    row = next(csv.DictReader((tmp_path / 'auc_summary.csv').open()))
    assert int(row['first_step']) == 2 and int(row['last_step']) == 10
    assert int(row['n_seeds']) == 2
    assert np.isclose(float(row['normalized_auc_mean']), .3)
    assert np.isclose(float(row['normalized_auc_sd']), np.std([.6, 0.], ddof=1))


def test_shell_dry_run_from_outside_repo_creates_no_output(tmp_path):
    output = tmp_path / 'unused'
    result = subprocess.run([str(ROOT / 'scripts/run_smac_benchmark.sh'), '--dry-run',
                             '--seeds', '1', '--output', str(output)], cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    assert not output.exists()
    assert '6 runs;' in result.stdout
    assert result.stdout.count('--config=') == 6
    assert '--env-config=sc2' in result.stdout
    default = subprocess.run([str(ROOT / 'scripts/run_smac_benchmark.sh'), '--dry-run'],
                             cwd=tmp_path, capture_output=True, text=True, check=True)
    assert '24 runs;' in default.stdout
    assert default.stdout.count('--config=') == 24
    assert all(f'seed={seed}' in default.stdout for seed in DEFAULT_SEEDS)
