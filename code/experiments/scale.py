"""Portfolios of 32 to 256 lots: run time, performance, and the sources of error. See protocols/scale.md."""

import time
from datetime import date

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from lotsearch import simulator
from lotsearch.optimizer import optimize
from taxcoord import schedule as s
from taxcoord.dates import CAL
from taxcoord.tax import STATE

from .common import parallel, save
from .large import FUNDS, EngineTax, Rule, history, setup

HOLDINGS = (8, 16, 32, 64)  # four lots each
SEEDS = range(2000, 2024)
FRESH = 256  # evaluation paths


def arrays(paths):
    """Engine paths as growth of the legacy funds (dates, paths, funds) and of the destination (dates, paths)."""
    x = np.array([[p.index[f] for f in FUNDS] for p in paths]).transpose(2, 0, 1)
    return x[..., :4], x[..., 4]


# ------------------------------------------------------------------------------------ an exact benchmark
def long_gains(seed, holdings):
    """The portfolio of `large.setup` in one account with every lot long-term and at a gain."""
    p, market, household = setup(seed, holdings, 1)
    r = np.random.default_rng([20270909, seed])
    for h in p.holdings:
        for year, lot in zip((2019, 2021, 2023, 2024), h.lots):
            lot.acquired, lot.basis = date(year, 10, 1), lot.units * r.uniform(0.3, 0.94)
    lots = [(j, lot) for j, h in enumerate(p.holdings) for lot in h.lots]
    value, basis = (np.array([getattr(lot, k) for _, lot in lots], float) for k in ('units', 'basis'))
    holding = np.array([j for j, _ in lots])
    return p, market, household, s.Case(value, basis, 0 * holding, holding % 4, 0.0005), holding


def exact(case, household, legacy, dest, together=None, limit=60.0):
    """Best schedule for the mean value over the given paths, by integer programming, when all lots are long-term and no
    year ends with a net loss. Lots with equal `together` are sold on one date. Returns dates, value, proven bound.
    """
    K, P, keep = CAL.K, dest.shape[1], 1 - case.spread
    group = np.arange(len(case.value)) if together is None else together
    n = group.max() + 1
    proceeds = keep * case.value[:, None, None] * legacy[:, :, case.asset].transpose(2, 0, 1)
    add = lambda x: np.array([x[group == g].sum(0) for g in range(n)])
    gain, proceeds = add(proceeds - case.basis[:, None, None]), add(proceeds)
    weight = keep * dest[-1] / dest / P  # value at the deadline of a dollar invested on each date
    steps = [household.steps(y) for y in CAL.years]
    J = len(steps[0])
    cost = [-(weight * (proceeds - STATE * gain)).sum(2).ravel()]
    cost.append(
        np.array([weight[k, p] * steps[k][j][0] for k in range(K) for p in range(P) for j in range(J)])
    )
    size = n * K + K * P * J
    A, low = lil_matrix((n + K * P * J, size)), np.ones(n + K * P * J)
    for g in range(n):
        A[g, g * K : g * K + K] = 1
    row = n
    for k in range(K):
        for p in range(P):
            for j in range(J):  # amount above the step >= net gain - room
                A[row, n * K + row - n] = 1
                A[row, np.arange(n) * K + k] = -gain[:, k, p]
                low[row] = -steps[k][j][1]
                row += 1
    high = np.full(len(low), np.inf)
    high[:n] = 1
    integer, upper = np.zeros(size), np.full(size, np.inf)
    integer[: n * K], upper[: n * K] = 1, 1
    options = dict(time_limit=limit, mip_rel_gap=1e-6)
    r = milp(
        np.concatenate(cost),
        constraints=LinearConstraint(A.tocsr(), low, high),
        integrality=integer,
        bounds=Bounds(0, upper),
        options=options,
    )
    return r.x[: n * K].reshape(n, K).argmax(1)[group], -r.fun, -r.mip_dual_bound


# ------------------------------------------------------------------------------------------ experiments
def size_and_time(job):
    """Part A: value at the deadline over the timing rule in basis points, and seconds."""
    seed, holdings = job
    p, market, household = setup(seed, holdings, 1)
    tax = EngineTax(household)
    sim = simulator.Simulator(p, CAL.days, tax)
    sim.liquidate = False
    wealth = sum(h.value for h in p.holdings)
    samples = {
        'simulated': market.simulate(CAL.days, 64, seed=78000 + seed),
        'historical': history(p.cash_asset),
    }
    planners = {'timing': (Rule('timing', household), {})}
    for name, limit in (('algorithm', 20), ('no limit', 10**6)):
        if name == 'algorithm' or holdings <= 32:
            o = optimize(
                p, tax, market, CAL.days, search_seed=92000 + seed, select_seed=84000 + seed, max_groups=limit
            )
            planners[name] = (o['policy'], o['seconds'] | dict(groups=len(o['groups'])))
    planners['fill'] = (Rule('fill', household), {})
    rows = []
    for sample, paths in samples.items():
        value = {
            k: np.array([sim.run(x, q).continuing_wealth for q in paths]) for k, (x, _) in planners.items()
        }
        for k, (_, t) in planners.items():
            gain = 1e4 * (value[k] - value['timing']).mean() / wealth
            times = [t.get(c, np.nan) for c in ('groups', 'relax', 'improve', 'select', 'total')]
            rows.append((seed, 4 * holdings, household.wages[0], k, sample, gain, *times))
    return rows


def sources(job):
    """Part B: mean value over selling now in basis points, on the selection paths and on fresh paths."""
    seed, holdings = job
    p, market, household, case, holding = long_gains(seed, holdings)
    select_seed = 84000 + seed
    select = arrays(market.simulate(CAL.days, 16, seed=select_seed, balanced=True))
    fresh = arrays(market.simulate(CAL.days, FRESH, seed=78000 + seed, balanced=True))
    found, seconds, gap = {'timing': np.zeros(len(holding), int)}, {}, {}
    for name, together in (('exact, lots', None), ('exact, groups', holding)):
        clock = time.perf_counter()
        found[name], value, limit = exact(case, household, *select, together)
        seconds[name], gap[name] = time.perf_counter() - clock, limit - value
    ends = {'sell now': 0, 'sell at deadline': CAL.K - 1}
    for suffix, most in (('', 20), (', no limit', 10**6)):
        if suffix and holdings <= 20:
            continue
        o = optimize(
            p,
            EngineTax(household),
            market,
            CAL.days,
            search_seed=92000 + seed,
            select_seed=select_seed,
            max_groups=most,
            penalties=False,
        )
        assert len(o['groups']) == holdings

        def dates(name):
            if name in ends:
                return np.full(len(holding), ends[name])
            node = {g.hid: d for g, d in zip(o['groups'], o['candidates'][name].node)}
            return np.array([node[f'h{j}'] for j in holding])

        rounded = [k for k in o['candidates'] if k.startswith('rounded')]
        found['rounded' + suffix] = dates(max(rounded, key=o['scores'].get))
        found['algorithm' + suffix] = dates(o['name'])
        seconds['algorithm' + suffix] = o['seconds']['total']
    wealth, rows = case.value.sum(), []
    for sample, paths in (('selection', select), ('fresh', fresh)):
        value = lambda x: s.evaluate(case, household, x, *paths)['deadline'].mean()
        now = value(found['timing'][None])
        every = {k: value(x[None]) for k, x in found.items()} | {
            'fill': value(s.bracket_fill(case, household, paths[0]))
        }
        for k, v in every.items():
            row = (seed, 4 * holdings, household.wages[0], k, sample, 1e4 * (v - now) / wealth)
            rows.append((*row, seconds.get(k, np.nan), gap.get(k, np.nan)))
    return rows


def run(workers):
    jobs = [(k, h) for h in HOLDINGS[::-1] for k in SEEDS]
    save(
        parallel(sources, jobs, workers, 1),
        'scale_sources.csv',
        'seed lots wage planner sample gain seconds gap',
    )
    columns = 'seed lots wage planner sample gain groups relax improve select total'
    save(parallel(size_and_time, jobs, workers, 1), 'scale_size.csv', columns)
