"""One household's schedule, and one continuous plan rounded to whole groups, for two explanatory figures."""

import json

import numpy as np

from lotsearch.optimizer import optimize
from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.dates import CAL
from taxcoord.tax import Household

from .common import RESULTS, rng
from .large import EngineTax, setup


def run(workers=1):
    case, house, out = pf.portfolio(0, 150000, 0), Household(20000), {}
    center = markets.expected(0.0)
    for name, sc in (
        ('timing', s.timing_rule(case)),
        ('optimizer', s.optimal(case, house, markets.draws(rng(pf.MAIN, 0, 1), 32, 0.0))),
    ):
        gain = [
            float(
                sum(
                    center[0][k, 0, case.asset[i]] * case.value[i] * (1 - case.spread) - case.basis[i]
                    for i in range(6)
                    if sc[0, i] == k
                )
            )
            for k in range(3)
        ]
        out[name] = dict(
            gain=gain,
            room=[house.thresholds(y)[:2] for y in CAL.years],
            tax=[float(house.tax(y, 0.0, g, 0.0)[0]) for y, g in zip(CAL.years, gain)],
            value=float(s.evaluate(case, house, sc, *center)['deadline'][0, 0]),
        )
    p, c, h = setup(0, 8, 1)
    o = optimize(p, EngineTax(h), c, CAL.days, search_seed=92000, select_seed=84000)
    plan = o['plans'][1.0]
    out['plan'] = [
        dict(
            label=g.label,
            cumulative=np.cumsum(
                np.sum([u for l, u in plan.lot_sells[g.hid] if l in g.lot_ids], 0) / g.units
            ).tolist(),
            rounded=o['candidates']['rounded 1'].node[i],
        )
        for i, g in enumerate(o['groups'])
    ]
    json.dump(out, open(RESULTS + '/examples.json', 'w'), indent=1)
