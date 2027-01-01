"""Portfolios of 32 to 64 lots in one or three accounts. Seeds 0 to 23 were used while the method was developed. Seeds
1000 to 1099 are the test set, fixed in protocols/large_portfolios.md before any of them was generated."""

import random
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from lotsearch import market, model as m, simulator, taxes
from lotsearch.optimizer import optimize
from lotsearch.policies import DirectNow
from taxcoord import markets, schedule
from taxcoord.dates import CAL
from taxcoord.tax import Household

from .common import parallel, save

FUNDS = ('IWM', 'EFA', 'EEM', 'VNQ', 'SPY')
WAGES = (20000, 55000, 130000, 185000)
METHODS = ('balanced', 'independent', 'fill', 'even', 'timing', 'timing_or_loss', 'now')


class EngineTax(taxes.TaxModel):
    """The study's tax rules behind the engine's interface."""

    name = 'household'

    def __init__(self, household):
        self.h = household

    def year_tax(self, year, items, carry_in=0.0, age=99.0):
        t, c = self.h.tax(year, items.st_gain, items.lt_gain, carry_in)
        return taxes.TaxOut(float(t), tuple(float(x) for x in c))


def setup(seed, holdings, accounts, staggered=False):
    """Four lots a holding. Values are uniform on $5,000 to $18,000. Three lots have basis of 30% to 94% of value and one of
    105% to 140%. Gain lots date from 2019, 2021 and 2025 and the loss lot from 2023. With `staggered`, loss lots and half
    of the youngest gain lots were bought in spring 2026."""
    r = random.Random(93201 + seed)
    acc = {str(k): m.Account(str(k), w) for k, w in enumerate([m.TAXABLE, m.TAXABLE, m.ROTH][:accounts])}
    hs = []
    for j in range(holdings):
        ls = []
        for b in range(4):
            u = r.randint(5, 18) * 1000
            basis = u * (r.uniform(1.05, 1.4) if b == 2 else r.uniform(0.3, 0.94))
            ls.append(m.Lot(date([2019, 2021, 2023, 2025][b], 10, 1), u, basis))
        if staggered:
            ls[2].acquired = date(2026, 4, 1)
            if j % 2:
                ls[3].acquired = date(2026, 3, 1)
        hs.append(
            m.Holding(f'h{j}', str(j % accounts), FUNDS[j % 4], sum(x.units for x in ls), ls, spread=0.0005)
        )
    hs += [m.Holding('t' + k, k, 'SPY', spread=0.0005) for k in acc]
    w = WAGES[seed % 4]
    p = m.Problem(
        CAL.days[0], CAL.days[-1], acc, hs, {k: {'t' + k: 1.0} for k in acc}, household=m.Household(wages=w)
    )
    ret = np.array([0.065, 0.055, 0.075, 0.06, 0.08, 0.02])
    cor = np.eye(6)
    cor[:5, :5] = 0.65 + 0.35 * np.eye(5)
    return (
        p,
        market.CMA([*FUNDS, p.cash_asset], ret, ret, np.array([0.21, 0.18, 0.22, 0.19, 0.16, 0]), cor),
        Household(w),
    )


@lru_cache(None)
def history(cash):
    data = {f: markets.prices(f) for f in FUNDS}
    out = []
    for y in range(2005, 2024):
        ix = {cash: 1.02**CAL.t}
        for f, s in data.items():
            x = np.array([s.asof(pd.Timestamp(d.replace(year=y + d.year - 2026))) for d in CAL.days])
            ix[f] = x / x[0]
        out.append(market.PricePath(CAL.days, ix))
    return out


class Rule:
    """A simple rule applied to all taxable lots of the household together. Roth accounts move at once."""

    def __init__(self, kind, household):
        self.kind, self.h = kind, household

    def orders(self, sim, st):
        full, rows = {}, []
        for h in sim.p.holdings:
            if not h.value or not st.hold[h.hid].lots:
                continue
            if sim.wrap[h.hid] != m.TAXABLE:
                full[h.hid] = 1.0
            else:
                rows += [
                    (
                        h.hid,
                        l.lot_id,
                        l.units * st.price[h.hid],
                        l.basis,
                        m.is_long_term(l.acquired, st.date),
                        h.spread,
                    )
                    for l in st.hold[h.hid].lots
                ]
        gross = np.array([x[2] for x in rows])
        v = gross * (1 - np.array([x[5] for x in rows]))
        basis = np.array([x[3] for x in rows])
        lt = [x[4] for x in rows]
        carried = sum(st.carry_in) if isinstance(st.carry_in, tuple) else st.carry_in
        if self.kind == 'fill':
            pick = schedule.fill_step(v - basis, v, lt, st.k, carried, self.h)
        elif self.kind == 'even':
            pick = schedule.even_step(v - basis, v, lt, st.k)
        else:
            pick = [
                i
                for i in range(len(rows))
                if lt[i] or (self.kind == 'timing_or_loss' and gross[i] < basis[i])
            ]
        sell = {}
        for i in pick:
            sell.setdefault(rows[i][0], set()).add(rows[i][1])
        return simulator.Orders(full, sell_lots=sell)


def one(job):
    seed, holdings, accounts, method = job
    p, c, h = setup(seed, holdings, accounts, holdings == 12)
    tax = EngineTax(h)
    sim = simulator.Simulator(p, CAL.days, tax)
    sim.liquidate = False
    if method in ('balanced', 'independent'):
        policy = optimize(
            p,
            tax,
            c,
            CAL.days,
            search_seed=92000 + seed,
            select_seed=84000 + seed,
            balanced=method == 'balanced',
        )['policy']
    else:
        policy = DirectNow() if method == 'now' else Rule(method, h)
    rows, start = [], sum(x.value for x in p.holdings)
    for j, path in enumerate(c.simulate(CAL.days, 64, seed=78000 + seed) + history(p.cash_asset)):
        x = sim.run(policy, path)
        st = x.final_state
        assert all(sim.units(st, f'h{z}') < 1e-5 for z in range(holdings))
        rows.append(
            (*job, j, sim.liquidation_value(st)[0], x.continuing_wealth, x.ledger['tax'], x.bench_T, start)
        )
    return rows


def jobs(seeds, staggered_seeds):
    return [
        (s, n, a, k) for k in METHODS if k != 'timing_or_loss' for s in seeds for n in (8, 16) for a in (1, 3)
    ] + [(s, 12, 3, k) for k in METHODS if k != 'now' for s in staggered_seeds]


COLUMNS = 'seed holdings accounts method path liquid deadline tax benchmark initial'


def test_set(workers):
    save(parallel(one, jobs(range(1000, 1100), range(1000, 1100)), workers, 1), 'large_test.csv.gz', COLUMNS)


def development_set(workers):
    save(parallel(one, jobs(range(24), range(16)), workers, 1), 'large_development.csv.gz', COLUMNS)
