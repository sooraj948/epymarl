import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from plot_smac_consolidated import aggregate


def test_shared_support_mean_sd_and_auc():
    series = [
        ({'method': 'mappo', 'budget_steps': 10}, np.array([0, 10]), np.array([0., 1.])),
        ({'method': 'mappo', 'budget_steps': 10}, np.array([2, 10, 12]), np.array([0., 0., 1.])),
        ({'method': 'coma', 'budget_steps': 10}, np.array([1, 8, 11]), np.array([.5, .5, .5])),
    ]
    grid, result = aggregate(series)
    assert grid[0] == 2 and grid[-1] == 10
    assert np.isclose(result['mappo']['auc_mean'] / 8, .3)
    assert np.isclose(result['mappo']['auc_sd'] / 8, np.std([.6, 0.], ddof=1))
    assert np.isclose(result['coma']['auc_mean'] / 8, .5)
    assert result['coma']['sd'] is None and result['coma']['auc_sd'] is None
