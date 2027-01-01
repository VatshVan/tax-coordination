"""Schedules against a second simulator that tracks every lot and payment, and the rules and bounds of the paper."""

from datetime import date

import numpy as np
import pytest

from experiments.large import EngineTax
from lotsearch import lots, market, model as m, simulator
from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.dates import CAL
from taxcoord.tax import Flat, Household


@pytest.mark.parametrize('seed', range(24))
def test_second_simulator(seed):
    r = np.random.default_rng(seed)
    ages = [date(2023, 2, 1), date(2024, 5, 1), date(2025, 10, 1), date(2026, 2, 1)]
    ids = r.integers(0, 4, 6)
    v = r.integers(12, 60, 6) * 1000.0
    b = v * r.uniform(0.15, 1.25 if seed % 2 else 0.95, 6)
    c = [0, 0.0005][seed % 2]
    hs = [
        m.Holding(f'h{i}', 'a', f'A{i % 3}', v[i], [m.Lot(ages[ids[i]], v[i], b[i])], spread=c)
        for i in range(6)
    ]
    p = m.Problem(
        CAL.days[0],
        CAL.days[-1],
        {'a': m.Account('a', m.TAXABLE)},
        hs + [m.Holding('t', 'a', 'D', spread=c)],
        {'a': {'t': 1.0}},
    )
    case = s.Case(
        v,
        b,
        np.array([next(k for k, d in enumerate(CAL.days) if m.is_long_term(ages[j], d)) for j in ids]),
        np.arange(6) % 3,
        c,
    )
    g = np.exp(np.cumsum(r.normal(0, 0.12, (3, 4, 4)), 0))
    g[0] = 1
    for tax in (
        Household([20000, 55000, 130000, 185000][seed % 4], ['single', 'joint'][seed % 2]),
        Flat(0.31, 0.17),
    ):
        sim = simulator.Simulator(p, CAL.days, EngineTax(tax))
        sim.liquidate = False
        gr = lots.build_groups(sim)
        sc = np.vstack(
            [r.integers(0, 3, (6, 6)), s.sell_now(case), s.sell_at_deadline(case), s.timing_rule(case)]
        )
        o = s.evaluate(case, tax, sc, g[..., :3], g[..., 3])
        for j in range(4):
            ix = {f'A{a}': g[:, j, a] for a in range(3)} | {'D': g[:, j, 3], p.cash_asset: 1.02**CAL.t}
            for n, row in enumerate(sc):
                x = sim.run(
                    lots.LotPolicy(gr, [int(row[int(z.hid[1:])]) for z in gr]), market.PricePath(CAL.days, ix)
                )
                assert (
                    abs(x.continuing_wealth - o['deadline'][n, j]) < 0.05
                    and abs(x.ledger['tax'] - o['tax'][n, j]) < 0.05
                    and abs(sim.liquidation_value(x.final_state)[0] - o['liquid'][n, j]) < 0.05
                )


def test_matched_flat_tax_pays_the_same():
    for k in range(20):
        c, h, p = pf.portfolio(k, 150000, 2), Household(55000), markets.expected(0.0)
        f = s.matched_flat(c, h, *p)
        for rule in (s.timing_rule(c), s.sell_now(c)):
            assert (
                abs(s.evaluate(c, h, rule, *p)['tax'][0, 0] - s.evaluate(c, f, rule, *p)['tax'][0, 0]) < 0.01
            )


def test_bracket_fill_stays_beneath_the_step():
    for k in range(40):
        c, h = pf.portfolio(k, 150000, 2), Household([20000, 90000, 130000][k % 3])
        leg, _ = markets.draws(np.random.default_rng(k), 8, 0.0)
        x = s.bracket_fill(c, h, leg, spill=False)[0]
        for p in range(8):
            for d in range(2):
                g = leg[d, p, c.asset] * c.value * (1 - c.spread) - c.basis
                on = x[:, p] == d
                assert (
                    g[on].sum() <= h.thresholds(CAL.years[d])[0] + 1e-6
                    and (c.lt_from[on & (g > 0)] <= d).all()
                )


def test_proposition_1():
    r = np.random.default_rng(0)
    for _ in range(4000):
        v, e, a, g = 1e5, r.integers(0, 3), r.uniform(0.2, 0.45), r.uniform(0, 0.12)
        b, l = v * r.uniform(0.3, 0.999), r.uniform(0.05, a - 0.02)
        R = (1 + g) ** CAL.t
        c = s.Case(np.array([v]), np.array([b]), np.array([e]), np.array([0]))
        x = s.evaluate(c, Flat(a, l), np.array([[0], [1], [2]]), R[:, None, None], R[:, None])['deadline'][
            :, 0
        ]
        best = e if e == 0 or (a - l) * v >= b * (a - l / R[e]) else 0
        assert x[best] > x.max() - 1e-6


def test_proposition_2():
    r = np.random.default_rng(0)
    for st in ('single', 'joint'):
        for w in pf.WAGES:
            h = Household(w, st)
            T = lambda x: h.tax(2026, 0 * x, x, 0.0)[0]
            for g, n in ((30000.0, 3), (150000.0, 2), (225000.0, 3), (600000.0, 4)):
                saved = T(np.array([g]))[0] - T(
                    np.vstack([r.dirichlet(np.ones(n), 2000), np.full((1, n), 1 / n)]) * g
                ).sum(1)
                b = s.largest_saving(h, g, n)
                assert saved.max() < b + 0.01 and abs(saved[-1] - b) < 0.01


def test_rounding_bound():
    r = np.random.default_rng(0)
    T = lambda x: 0.05 * x + 0.15 * max(x - 40000, 0) + 0.038 * max(x - 150000, 0)
    for _ in range(3000):
        n = r.integers(2, 9)
        g = r.uniform(0, 60000, n)
        v = g + r.uniform(0, 2e5, n)
        q = r.dirichlet(np.ones(3) * 0.4, n)
        group = r.integers(0, 3, n)
        day = {
            a: next(
                k
                for k in range(3)
                if (v[group == a] @ q[group == a])[: k + 1].sum() / v[group == a].sum() >= 0.5 - 1e-12
            )
            for a in set(group)
        }
        d = np.array([day[a] for a in group])
        change = abs(sum(T(g[d == k].sum()) - T(g @ q[:, k]) for k in range(3)))
        assert change <= 2 * 0.238 * (g * (1 - q[np.arange(n), d])).sum() + 1e-6


def test_balanced_paths_have_the_assumed_mean():
    a, b = markets.draws(np.random.default_rng(1), 16, 0.02), markets.expected(0.02)
    assert np.allclose(a[0].mean(1), b[0][:, 0]) and np.allclose(a[1].mean(1), b[1][:, 0])


def test_fat_tails_keep_mean_and_volatility():
    """The capped Student t shocks have unit variance, and growth keeps its assumed mean without rescaling."""
    z = markets._shocks(np.random.default_rng(1), 400000, 'independent', 4)
    assert abs(z.std() - 1) < 0.01 and abs(z.mean()) < 0.01
    a, b = markets.draws(np.random.default_rng(2), 400000, 0.0, 'independent', df=4), markets.expected(0.0)
    assert np.allclose(a[1].mean(1), b[1][:, 0], rtol=0.01)


def test_tighter_rounding_bound():
    """Proposition 8 without the factor 2."""
    r = np.random.default_rng(4)
    T = lambda x: 0.05 * x + 0.15 * max(x - 40000, 0) + 0.038 * max(x - 150000, 0)
    for _ in range(3000):
        n = r.integers(2, 9)
        g, q = r.uniform(0, 60000, n), r.dirichlet(np.ones(3) * 0.4, n)
        d = r.integers(0, 3, n)[r.integers(0, n, n)]
        change = abs(sum(T(g[d == k].sum()) - T(g @ q[:, k]) for k in range(3)))
        assert change <= 0.238 * (g * (1 - q[np.arange(n), d])).sum() + 1e-6


def test_more_than_one_year():
    from datetime import date

    assert not s.long_held(date(2027, 1, 4), date(2028, 1, 4)) and s.long_held(
        date(2027, 1, 4), date(2028, 1, 5)
    )
    assert not s.long_held(date(2027, 3, 1), date(2028, 3, 1))  # 366 days, exactly one year
    assert s.long_held(date(2027, 3, 1), date(2028, 3, 2)) and not s.long_held(
        date(2028, 2, 29), date(2029, 2, 28)
    )
    assert s.long_held(date(2028, 2, 29), date(2029, 3, 1))


def test_sale_on_the_anniversary():
    """The last purchase is short-term one year after the deadline. Its gain is B (1.08 k^2 - 1) for spending B."""
    c, h, p = pf.portfolio(1, 150000, 0), Household(55000), markets.expected(0.0)
    x = s.sell_at_deadline(c)
    o = s.evaluate(c, h, x, *p)
    (spent, _), keep = o['bought'][-1], 1 - c.spread
    short = spent * (1.08 * keep**2 - 1)
    received = o['units'] * p[1][-1] * 1.08 * keep
    due = h.tax(2029, short, received - sum(b for b, _ in o['bought']) - short, o['carry'])[0]
    value = (received - due) / 1.08 - (o['units'] * p[1][-1] - o['deadline'])
    assert np.allclose(value, s.value_if_held(c, h, x, *p, 1))
    assert (s.value_if_held(c, h, x, *p, 1, character='after') > s.value_if_held(c, h, x, *p, 1)).all()


def test_forced_short_term_sale_is_matched():
    """With two dates a lot may not qualify in time. The flat tax still matches both policies."""
    CAL.use(2)
    try:
        for k in range(10):
            c, h, p = pf.portfolio(k, 150000, 2), Household(55000), markets.expected(0.0)
            assert c.lt_from.max() == 2
            f = s.matched_flat(c, h, *p)
            for rule in (s.timing_rule(c), s.sell_now(c)):
                mine, flat = (s.evaluate(c, t, rule, *p)['tax'][0, 0] for t in (h, f))
                assert abs(mine - flat) < 0.01
    finally:
        CAL.use(3)
