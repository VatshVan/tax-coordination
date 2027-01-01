"""Re-planning at the second date."""

import numpy as np

from experiments import replanning as rp
from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.tax import Household


def setting(seed):
    case, tax = pf.portfolio(seed, 150000, 2), Household(20000)
    return case, tax, markets.draws(np.random.default_rng(seed), 12, 0.02, 'independent')


def test_growth_has_the_assumed_mean():
    for error in (0.0, 0.05):
        a, b = rp.last_period(np.random.default_rng(1), 32, 0.02, error)
        years = markets.CAL.t[2] - markets.CAL.t[1]
        assert np.allclose(a.mean(0), (1.06 + error) ** years) and np.isclose(b.mean(), 1.08**years)


def test_known_future_gives_the_best_completion():
    """If the last period's growth is known, no schedule with the same first sales does better on any path."""
    for seed in range(6):
        case, tax, (legacy, dest) = setting(seed)
        first = s.optimal(case, tax, markets.expected(0.02))[0] == 0
        options = rp.EVERY[((rp.EVERY == 0) == first).all(1)]
        for p in range(12):
            path = legacy[:, p : p + 1], dest[:, p : p + 1]
            growth = path[0][2] / path[0][1], path[1][2] / path[1][1]
            x = rp.replan(case, tax, first, *path, growth)
            best = s.evaluate(case, tax, options, *path)['deadline'].max()
            assert ((x[0, :, 0] == 0) == first).all()
            assert np.isclose(s.evaluate(case, tax, x, *path)['deadline'][0, 0], best)


def test_last_prices_are_not_used():
    case, tax, (legacy, dest) = setting(3)
    growth, first = rp.last_period(np.random.default_rng(2), 32, 0.02), np.zeros(6, bool)
    x = rp.replan(case, tax, first, legacy, dest, growth)
    later = legacy.copy()
    later[2] *= 3
    assert np.array_equal(x, rp.replan(case, tax, first, later, dest * [[1], [1], [0.5]], growth))


def test_anticipating_matches_a_direct_search():
    case, tax, plan = setting(4)
    growth = rp.last_period(np.random.default_rng(5), 8, 0.02)
    best = (-np.inf, None)
    for k in range(64):
        first = np.array([(k >> i) % 2 == 1 for i in range(6)])
        options, total = rp.EVERY[((rp.EVERY == 0) == first).all(1)], 0.0
        for p in range(12):
            path = rp.extend(plan[0][:, p : p + 1], plan[1][:, p : p + 1], growth)
            total += s.evaluate(case, tax, options, *path)['deadline'].mean(1).max() / 12
        best = max(best, (total, k))
    found = rp.anticipate(case, tax, plan, growth)
    assert sum(1 << i for i in range(6) if found[i]) == best[1]
