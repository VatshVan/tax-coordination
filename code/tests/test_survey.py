"""The household version of the bound, on made-up households. Does not need the survey files."""

import numpy as np
import pandas as pd

from experiments import survey
from taxcoord.schedule import largest_saving
from taxcoord.tax import Household


def made_up(n=400):
    r = np.random.default_rng(3)
    columns = {
        k: r.uniform(0, top, n)
        for k, top in (('wages', 7e5), ('other', 1e5), ('security', 5e4), ('realized', 5e4), ('gain', 1e6))
    }
    return pd.DataFrame(columns | dict(joint=r.random(n) < 0.5, older=r.integers(0, 2, n)))


def test_bound_matches_the_library():
    d = made_up()
    for years in (2, 3, 4):
        b = survey.bound(d, years=years)
        for i, h in d.iterrows():
            income = max(10000, h.wages + h.other + 0.85 * h.security)
            exact = largest_saving(Household(income, 'joint' if h.joint else 'single'), h.gain, years)
            assert income == 10000 or abs(b[i] - exact) < 1e-6


def test_weighted_median():
    assert survey.weighted_median(np.array([3.0, 1.0, 2.0]), np.array([5.0, 1.0, 1.0])) == 3.0
