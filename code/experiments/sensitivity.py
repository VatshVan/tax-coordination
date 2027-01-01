"""Further checks of modeling choices: how the flat tax is matched, evaluation on independent paths, the state tax on net
losses, and the flat short-term rate when the destination is sold."""

from itertools import product

import numpy as np
from scipy.optimize import fsolve

from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.tax import STATE, Flat, Household

from .common import STATUS, parallel, rng, save
from .robustness import KEY, ONE, cases, gains, start

STREAM = 20270909
INDEPENDENT = 20000


def matched_value(case, house, legacy, dest):
    """Flat rates under which the timing rule and selling now have the household's value at the deadline."""
    main = s.matched_flat(case, house, legacy, dest)
    if not case.lt_from.any():
        return main  # both policies sell at once, so equal tax is equal value
    rules = s.timing_rule(case), s.sell_now(case)
    value = lambda tax, x: s.evaluate(case, tax, x, legacy, dest)['deadline'][0, 0]
    goal = [value(house, x) for x in rules]
    gap = lambda r: [value(Flat(*r), x) - g for x, g in zip(rules, goal)]
    short, long = fsolve(gap, (main.short, main.long), xtol=1e-12)
    assert max(map(abs, gap((short, long)))) < 0.01
    return Flat(short, long)


def matching(job):
    case, house, _, plan, test = start(job, ONE)
    center = markets.expected(job[5])
    value = lambda tax: gains(case, tax, s.optimal(case, tax, plan), test).mean()
    return [
        (
            *job,
            value(house),
            value(s.matched_flat(case, house, *center)),
            value(matched_value(case, house, *center)),
        )
    ]


def independent(job):
    """The same schedules on the balanced evaluation paths and on many independent paths."""
    case, house, r, plan, test = start(job, ONE)
    flat = s.matched_flat(case, house, *markets.expected(job[5]))
    chosen = [(t, s.optimal(case, t, plan)) for t in (house, flat)]
    balanced = [gains(case, t, x, test).mean() for t, x in chosen]
    parts = []
    for k in range(INDEPENDENT // 2000):
        paths = markets.draws(rng(STREAM, job[1], k), 2000, job[5], 'independent')
        parts.append([gains(case, t, x, paths) for t, x in chosen])
    a, b = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    error = lambda x: x.std() / np.sqrt(len(x))
    return [(*job, *balanced, a.mean(), b.mean(), error(a), error(a - b))]


class NoRepeatedStateBenefit(Household):
    """State tax falls only by the part of a net loss that is used up."""

    def tax(self, year, short, long, carry, dividends=0.0):
        t, out = super().tax(year, short, long, carry, dividends)
        a, b = carry if isinstance(carry, tuple) else (carry, 0.0)
        net = short + a + long + b
        left = -(out[0] + out[1])
        used = np.where(net < 0, -net - left, 0.0)
        return t + STATE * (np.minimum(3000.0, np.maximum(-net, 0)) - used), out


def state_tax(job):
    """Couples with wages below the standard deduction, the only households affected."""
    seed, gain, short, advantage = job
    case, r = pf.portfolio(seed, gain, short), lambda k: rng(pf.MAIN, seed, k)
    plan, test = markets.draws(r(1), 32, advantage), markets.draws(r(2), 64, advantage)
    value = []
    for house in (Household(20000, 'joint'), NoRepeatedStateBenefit(20000, 'joint')):
        value.append(gains(case, house, s.optimal(case, house, plan), test).mean())
    return [(*job, *value)]


def liquidation_rate(job):
    """Bracket value after liquidation when all legacy lots are long-term, for other short-term flat rates."""
    status, seed, wage, gain, advantage = job
    case, house = pf.portfolio(seed, gain, 0), Household(wage, status)
    plan, test = (markets.draws(rng(pf.MAIN, seed, k), n, advantage) for k, n in ((1, 32), (2, 64)))
    flat = s.matched_flat(case, house, *markets.expected(advantage))

    def value(tax):
        x = s.optimal(case, tax, plan, 'liquid')
        v = lambda y: s.evaluate(case, tax, y, *test)['liquid'].mean()
        return v(x) - v(s.timing_rule(case))

    base = value(house)
    return [(*job, *(base - value(Flat(flat.long + d, flat.long)) for d in (0.0, 0.05, 0.10, 0.15)))]


def run(workers):
    save(parallel(matching, cases(24), workers, 4), 'check_matching.csv.gz', KEY + 'household tax value')
    columns = KEY + 'balanced balanced_flat independent independent_flat error error_difference'
    save(parallel(independent, cases(24), workers, 4), 'check_independent.csv.gz', columns)
    grid = product(range(48), pf.GAINS, pf.SHORT_TERM, pf.ADVANTAGE)
    save(
        parallel(state_tax, list(grid), workers, 8),
        'check_state.csv',
        'seed gain short_term advantage main alternative',
    )
    grid = product(STATUS, range(48), pf.WAGES, pf.GAINS, pf.ADVANTAGE)
    columns = 'status seed wage gain advantage plus0 plus5 plus10 plus15'
    save(parallel(liquidation_rate, list(grid), workers, 8), 'check_liquidation.csv.gz', columns)
