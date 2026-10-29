"""AUC integration must honor logged knots and observed comparison boundaries."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_lbf_cf_auc import normalized_auc


def test_nonuniform_knots_and_clipped_boundaries():
    # Between .5 and 3, the ramp contributes .375 and plateau contributes 2.
    assert normalized_auc(np.array([0.,1.,4.]),np.array([0.,1.,1.]),.5,3.) == pytest.approx(.95)
    assert normalized_auc(np.array([0.,2.,5.]),np.array([0.,1.,0.]),1.,4.) == pytest.approx(25/36)


@pytest.mark.parametrize('start,stop',[(-1,3),(0,5),(2,2),(3,1)])
def test_auc_rejects_extrapolation_or_empty_windows(start,stop):
    with pytest.raises(ValueError,match='observed support'):
        normalized_auc(np.array([0.,1.,4.]),np.array([0.,1.,1.]),start,stop)
