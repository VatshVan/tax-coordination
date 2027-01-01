"""The integer program on the portfolios of Algorithm 1's tests. See protocols/integer.md."""

import time

import numpy as np
import pandas as pd

from lotsearch import model as m, simulator
from taxcoord import integer, markets, schedule as s
from taxcoord.dates import CAL
from taxcoord.tax import Household

from .common import parallel, save
from .large import FUNDS, EngineTax, Rule, history, setup
from .scale import HOLDINGS, SEEDS, arrays


def taxable_lots(p):
    """The lots in taxable accounts as a Case, and the holding and position of each."""
    lots = [
        (h, i)
        for h in p.holdings
        if h.value and p.accounts[h.account].wrapper == m.TAXABLE
        for i in range(len(h.lots))
    ]
    get = lambda f: np.array([f(h, h.lots[i]) for h, i in lots])
    first = lambda lot: next(k for k, d in enumerate(CAL.days) if m.is_long_term(lot.acquired, d))
    case = s.Case(
        get(lambda h, lot: float(lot.units)),
        get(lambda h, lot: float(lot.basis)),
        get(lambda h, lot: first(lot)),
        get(lambda h, lot: FUNDS.index(h.asset)),
        0.0005,
    )
    return case, [(h.hid, i) for h, i in lots]


class Dates:
    """Sells each taxable lot on its date. Roth accounts move at once."""

    def __init__(self, lots, dates):
        self.date = {f'{h}@{i}': k for (h, i), k in zip(lots, dates)}

    def orders(self, sim, st):
        full, sell = {}, {}
        for h in sim.p.holdings:
            if not h.value or not st.hold[h.hid].lots:
                continue
            if sim.wrap[h.hid] != m.TAXABLE:
                full[h.hid] = 1.0
                continue
            for lot in st.hold[h.hid].lots:
                if self.date[f"{h.hid}@{lot.lot_id.split(':')[-1]}"] <= st.k:
                    sell.setdefault(h.hid, set()).add(lot.lot_id)
        return simulator.Orders(full, sell_lots=sell)


def one(job):
    part, seed, holdings, accounts = job
    p, market, household = setup(seed, holdings, accounts, part == 'B')
    case, lots = taxable_lots(p)
    plan = arrays(market.simulate(CAL.days, 16, seed=84000 + seed, balanced=True))
    clock = time.perf_counter()
    dates, value, bound = integer.solve(case, household, *plan)
    seconds = time.perf_counter() - clock
    assert dates is not None
    sim = simulator.Simulator(p, CAL.days, EngineTax(household))
    sim.liquidate = False
    wealth = sum(h.value for h in p.holdings)
    rows, policy = [], Dates(lots, dates)
    paths = market.simulate(CAL.days, 64, seed=78000 + seed) + history(p.cash_asset)
    for j, path in enumerate(paths):
        x = sim.run(policy, path)
        liquid = sim.liquidation_value(x.final_state)[0]
        rows.append(
            (
                *job,
                j,
                liquid,
                x.continuing_wealth,
                x.ledger['tax'],
                wealth,
                seconds,
                1e4 * (bound - value) / wealth,
            )
        )
    return rows


def random_case(seed):
    """Six lots with short-term lots and losses, for the comparison with enumeration."""
    r = np.random.default_rng([77, seed])
    value = r.uniform(5000, 120000, 6)
    basis = value * r.uniform(0.3, (0.95, 1.3, 1.9)[seed % 3], 6)
    case = s.Case(value, basis, r.integers(0, 3, 6), np.arange(6) % 3, 0.0005)
    tax = Household([20000, 55000, 130000, 185000, 250000][seed % 5], ('single', 'joint')[seed % 2])
    return case, tax, markets.draws(r, 8, 0.02)


def against_enumeration(seed):
    case, tax, paths = random_case(seed)
    best = s.evaluate(case, tax, s.all_schedules(6), *paths)['deadline'].mean(1).max()
    _, value, bound = integer.solve(case, tax, *paths)
    return [(seed, best, value, bound)]


def size(job):
    """The timing rule on the portfolios of part C."""
    seed, holdings = job
    p, market, household = setup(seed, holdings, 1)
    sim = simulator.Simulator(p, CAL.days, EngineTax(household))
    sim.liquidate = False
    paths = market.simulate(CAL.days, 64, seed=78000 + seed) + history(p.cash_asset)
    return [
        (seed, holdings, j, sim.run(Rule('timing', household), x).continuing_wealth)
        for j, x in enumerate(paths)
    ]


def run(workers):
    check = parallel(against_enumeration, list(range(1500)), workers, 20)
    save(check, 'integer_check.csv', 'seed best value bound')
    jobs = [('C', k, h, 1) for h in HOLDINGS[::-1] for k in SEEDS]
    jobs += [('A', k, h, a) for k in range(1000, 1100) for h in (16, 8) for a in (1, 3)]
    jobs += [('B', k, 12, 3) for k in range(1000, 1100)]
    columns = 'part seed holdings accounts path liquid deadline tax initial seconds gap'
    d = save(parallel(one, jobs, workers, 1), 'integer.csv.gz', columns).query("part == 'C'")
    compare_sizes(d, workers)


def compare_sizes(d, workers):
    rows = parallel(size, [(k, h) for h in HOLDINGS for k in SEEDS], workers, 1)
    rule = pd.DataFrame(rows, columns=['seed', 'holdings', 'path', 'timing'])
    d = d.merge(rule, on=['seed', 'holdings', 'path'])
    d['integer'], d['lots'] = 1e4 * (d.deadline - d.timing) / d.initial, 4 * d.holdings
    d['sample'] = np.where(d.path < 64, 'simulated', 'historical')
    mean = d.groupby(['seed', 'lots', 'sample']).integer.mean().reset_index()
    save(mean.to_numpy().tolist(), 'integer_size.csv', list(mean.columns))
