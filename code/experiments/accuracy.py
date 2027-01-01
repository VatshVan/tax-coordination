"""Algorithm 1 and the propositions about it, on six-lot cases that can also be solved exactly."""

from datetime import date
from itertools import product

import cvxpy as cp
import numpy as np

from lotsearch import market, model as m
from lotsearch.optimizer import optimize
from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.dates import CAL
from taxcoord.tax import STATE, Household

from .common import parallel, rng, save
from .large import EngineTax

STREAM = 20270505
BOUGHT = {0: date(2020, 10, 1), 1: date(2025, 10, 1), 2: date(2026, 2, 1)}


def relaxation(case, house, legacy, dest):
    """Best fractional schedule for long-term lots on one path, with the exact tax. Returns value, shares and gains."""
    K, keep = CAL.K, 1 - case.spread
    p = np.array([keep * case.value * legacy[k, 0, case.asset] for k in range(K)]).T
    g = p - case.basis[:, None]
    z = cp.Variable(p.shape, nonneg=True)
    v = 0
    for k in range(K):
        x = g[:, k] @ z[:, k]
        v += (
            keep
            * dest[-1, 0]
            / dest[k, 0]
            * (p[:, k] @ z[:, k] - STATE * x - sum(d * cp.pos(x - r) for d, r in house.steps(CAL.years[k])))
        )
    q = cp.Problem(cp.Maximize(v), [cp.sum(z, 1) == 1])
    q.solve(solver='CLARABEL')
    assert q.status == 'optimal'
    return q.value, np.clip(z.value, 0, 1), g


def single_moves(score, starts):
    best = None
    for x in starts:
        x = np.array(x)
        v, moved = score(x), True
        while moved:
            moved = False
            for i, k in product(range(len(x)), range(CAL.K)):
                y = x.copy()
                y[i] = k
                u = score(y)
                if u > v + 1:
                    x, v, moved = y, u, True
        best = v if best is None else max(best, v)
    return best


def one(job):
    seed, wage, gain, short, adv = job
    case, house = pf.portfolio(seed, gain, short, STREAM), Household(wage)
    r = lambda k: rng(STREAM, seed, k)
    L, K = 6, CAL.K
    every = s.all_schedules(L)
    out = dict.fromkeys(('separation', 'diminishing', 'relaxation_gap', 'rounding_slack'), np.nan)
    plan, test, center = markets.draws(r(1), 32, adv), markets.draws(r(2), 200, adv), markets.expected(adv)
    scores = s.evaluate(case, house, every, *plan)['deadline'].mean(1)
    at = lambda x: int(np.dot(x, 3 ** np.arange(L)[::-1]))
    starts = [np.zeros(L, int), np.full(L, K - 1)]
    if short == 0:  # the assumptions of the propositions hold
        v = s.evaluate(case, house, every, *center)['deadline'][:, 0]
        upper, z, g = relaxation(case, house, *center)
        rounded = np.array([next(k for k in range(K) if z[i, : k + 1].sum() >= 0.5 - 1e-9) for i in range(L)])
        keep = 1 - case.spread
        F = lambda k, a: (
            keep
            * center[1][-1, 0]
            / center[1][k, 0]
            * ((g[a, k] + case.basis[a]).sum() - float(house.tax(CAL.years[k], 0.0, g[a, k].sum(), 0.0)[0]))
            if a
            else 0.0
        )
        x = r(3).integers(0, K, L)
        out['separation'] = abs(sum(F(k, [i for i in range(L) if x[i] == k]) for k in range(K)) - v[at(x)])
        o = [int(i) for i in r(4).permutation(L)]
        a, b, i = o[:2], o[:4], o[5]
        out['diminishing'] = max((F(k, b + [i]) - F(k, b)) - (F(k, a + [i]) - F(k, a)) for k in range(K))
        out['relaxation_gap'] = upper - v.max()
        T = lambda k, q: STATE * q + sum(d * max(q - m_, 0) for d, m_ in house.steps(CAL.years[k]))
        e = np.eye(K)[rounded]
        change = abs(sum(T(k, g[:, 0] @ e[:, k]) - T(k, g[:, 0] @ z[:, k]) for k in range(K)))
        out['rounding_slack'] = (
            2 * (STATE + 0.238) * (abs(g[:, 0]) * (1 - z[np.arange(L), rounded])).sum() - change
        )
        starts.append(rounded)
    found = single_moves(lambda x: scores[at(x)], starts)
    out |= dict(search_loss=scores.max() - found, search_hit=float(found > scores.max() - 0.01))
    hs = [
        m.Holding(
            f'h{a}',
            'a',
            f'L{a}',
            case.value[case.asset == a].sum(),
            [
                m.Lot(BOUGHT[case.lt_from[i]].replace(day=1 + int(i)), case.value[i], case.basis[i])
                for i in np.flatnonzero(case.asset == a)
            ],
            spread=case.spread,
        )
        for a in range(3)
    ]
    p = m.Problem(
        CAL.days[0],
        CAL.days[-1],
        {'a': m.Account('a', m.TAXABLE)},
        hs + [m.Holding('t', 'a', 'N', spread=case.spread)],
        {'a': {'t': 1.0}},
        household=m.Household(wages=wage),
    )
    ret = np.array([0.08 - adv] * 3 + [0.08, 0.02])
    cor = np.eye(5)
    cor[:4, :4] = 0.65 + 0.35 * np.eye(4)
    c = market.CMA(['L0', 'L1', 'L2', 'N', p.cash_asset], ret, ret, np.array([*markets.VOL, 0]), cor)
    o = optimize(p, EngineTax(house), c, CAL.days, search_seed=6000 + seed, select_seed=5000 + seed)
    ends = {'sell now': 0, 'sell at deadline': K - 1}
    y = np.zeros(L, int)
    for j, group in enumerate(o['groups']):
        for q, i in enumerate(np.flatnonzero(case.asset == int(group.hid[1]))):
            if f'@initial:{q}' in group.lot_ids:
                y[i] = ends.get(o['name'], None) if o['name'] in ends else o['policy'].node[j]
    worth = lambda x: s.evaluate(case, house, np.array(x)[None], *test)['deadline'].mean()
    base = worth(s.timing_rule(case)[0])
    return [(*job, *out.values(), worth(y) - base, worth(every[int(scores.argmax())]) - base)]


def run(workers):
    jobs = [
        (k, *c)
        for k in range(12)
        for c in product((20000, 55000, 130000), (75000, 225000), (0, 2), (0.0, 0.02))
    ]
    d = save(
        parallel(one, jobs, workers, 2),
        'accuracy.csv',
        'seed wage gain short_term advantage separation diminishing relaxation_gap rounding_slack search_loss search_hit method exact',
    )
    assert (
        d.separation.max() < 0.01
        and d.diminishing.max() < 0.01
        and d.relaxation_gap.min() > -0.01
        and d.rounding_slack.min() > -0.01
    )
