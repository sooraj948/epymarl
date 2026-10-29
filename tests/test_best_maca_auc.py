"""Exact paired permutation tests must retain finite four-seed resolution."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_best_maca_auc import exact_paired_pvalue


def test_all_four_improve_has_minimum_two_sided_p():
    assert exact_paired_pvalue([.1,.2,.3,.4]) == .125
    assert exact_paired_pvalue([-.1,-.2,-.3,-.4]) == .125


def test_balanced_or_zero_differences():
    assert exact_paired_pvalue([.1,-.1,.2,-.2]) == 1.
    assert exact_paired_pvalue([0.,0.,0.,0.]) == 1.
    assert exact_paired_pvalue([0.,0.,0.,.1]) == 1.


@pytest.mark.parametrize('values',[[],[float('nan')],[float('inf')],[[1,2],[3,4]]])
def test_invalid_pairs(values):
    with pytest.raises(ValueError,match='finite paired'):exact_paired_pvalue(values)
