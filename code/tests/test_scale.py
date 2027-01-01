"""The integer program against enumeration, and that new options leave Algorithm 1 unchanged."""

import numpy as np

from experiments import scale
from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.tax import Household


def test_integer_program_matches_enumeration():
    every = s.all_schedules(6)
    for seed in range(12):
        case, tax = pf.portfolio(seed, 150000, 0), Household(
            (20000, 55000, 130000)[seed % 3], ('single', 'joint')[seed % 2]
        )
        paths = markets.draws(np.random.default_rng(seed), 8, 0.02)
        assert paths[0].min() * case.value.min() > 0
        values = s.evaluate(case, tax, every, *paths)['deadline'].mean(1)
        x, value, limit = scale.exact(case, tax, *paths)
        mine = s.evaluate(case, tax, x[None], *paths)['deadline'].mean()
        assert mine > values.max() - 0.5 and limit > values.max() - 0.01
        pairs = np.array([0, 0, 1, 1, 2, 2])
        x, _, _ = scale.exact(case, tax, *paths, pairs)
        allowed = (every[:, ::2] == every[:, 1::2]).all(1)
        assert s.evaluate(case, tax, x[None], *paths)['deadline'].mean() > values[allowed].max() - 0.5
