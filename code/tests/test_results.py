"""Saved results regenerate. Needs the price files for the historical part."""

import os

import numpy as np
import pandas as pd
import pytest

from experiments import main_design
from experiments.common import RESULTS
from taxcoord.markets import DATA


@pytest.mark.skipif(not os.path.exists(DATA + '/SPY.csv'), reason='price files not downloaded')
@pytest.mark.parametrize(
    'status,case', [('single', (1, 55000, 150000, 2, 0.02)), ('joint', (7, 90000, 225000, 0, 0.0))]
)
def test_main_design(status, case):
    d = pd.read_csv(f'{RESULTS}/main_{status}.csv.gz')
    saved = d[(d[main_design.KEY] == list(case)).all(axis=1)].set_index(['tax', 'sample', 'policy'])
    for row in main_design.one((*case, status)):
        if row[5] != 'rates':
            assert np.allclose(
                row[8:11], saved.loc[row[5:8], ['deadline', 'liquid', 'tax_paid']].to_numpy(float), atol=0.01
            )
