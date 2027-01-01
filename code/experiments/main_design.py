"""The main design: every combination of wages, gain, short-term lots and return advantage, and a random sample."""

from itertools import product

import numpy as np

from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.tax import Household

from .common import RESULTS, parallel, rng, save

KEY = ['seed', 'wage', 'gain', 'short_term', 'advantage']
COLUMNS = KEY + ['tax', 'sample', 'policy', 'deadline', 'liquid', 'tax_paid', 'sd', 'ahead', 'behind']


def setting(job, status):
    seed, wage, gain, short, adv = job
    case, house = pf.portfolio(seed, gain, short), Household(wage, status)
    plan, test = markets.draws(rng(pf.MAIN, seed, 1), 32, adv), markets.draws(rng(pf.MAIN, seed, 2), 64, adv)
    return case, house, s.matched_flat(case, house, *markets.expected(adv)), plan, test


def one(job):
    *job, status = job
    job = tuple(job)
    case, house, flat, plan, test = setting(job, status)
    noisy = markets.draws(rng(pf.MAIN, job[0], 3), 16, job[4], 'independent')
    rows = []
    for tax in (house, flat):
        chosen = dict(
            optimizer=s.optimal(case, tax, plan),
            optimizer_liquid=s.optimal(case, tax, plan, 'liquid'),
            optimizer_16_independent=s.optimal(case, tax, noisy),
        )
        for sample, (leg, dst) in (('simulated', test), ('historical', markets.history())):
            policies = dict(
                now=s.sell_now(case),
                deadline=s.sell_at_deadline(case),
                even=s.even_split(case, leg),
                **chosen,
            )
            if tax is house:
                policies |= dict(
                    strict_fill=s.bracket_fill(case, tax, leg, False), fill=s.bracket_fill(case, tax, leg)
                )
            base = s.evaluate(case, tax, s.timing_rule(case), leg, dst)
            for name, sc in policies.items():
                o = s.evaluate(case, tax, sc, leg, dst)
                d, l = ((o[m] - base[m])[0] for m in ('deadline', 'liquid'))
                rows.append(
                    (
                        *job,
                        tax.name,
                        sample,
                        name,
                        d.mean(),
                        l.mean(),
                        (o['tax'] - base['tax']).mean(),
                        d.std(),
                        (d > 0.01).mean(),
                        (d < -0.01).mean(),
                    )
                )
    return rows + [(*job, 'rates', '', '', flat.short, flat.long, 0.0, 0.0, 0.0, 0.0)]


def grid(seeds=48):
    return [(k, *c) for k in range(seeds) for c in product(pf.WAGES, pf.GAINS, pf.SHORT_TERM, pf.ADVANTAGE)]


def random_cases(seeds=48):
    out = []
    for k in range(seeds):
        r = rng(pf.MAIN, k, 9)
        out += [
            (
                k,
                round(r.uniform(15000, 260000)),
                round(r.uniform(20000, 240000)),
                int(r.integers(0, 6)),
                round(r.uniform(-0.01, 0.03), 4),
            )
            for _ in range(24)
        ]
    return out


def _run(cases, status, name, workers):
    d = save(parallel(one, [(*c, status) for c in cases], workers, 24), name + '.csv.gz', COLUMNS)
    q = d[d.tax == 'rates'].rename(columns=dict(deadline='flat_short', liquid='flat_long'))
    save(d[d.tax != 'rates'], name + '.csv.gz', COLUMNS)
    save(q[KEY + ['flat_short', 'flat_long']], name + '_rates.csv', KEY + ['flat_short', 'flat_long'])


def single(workers):
    _run(grid(), 'single', 'main_single', workers)


def joint(workers):
    _run(grid(), 'joint', 'main_joint', workers)


def random(workers):
    _run(random_cases(), 'single', 'main_random', workers)


EDGES = np.arange(-60000, 60001, 2000.0)


def path_outcomes(job):
    """Histogram of the optimizer's gain over paths where it departs from the timing rule, and its mean by start year."""
    *job, status = job
    case, house, _, plan, test = setting(tuple(job), status)
    sc = s.optimal(case, house, plan)
    f = lambda p: (
        s.evaluate(case, house, sc, *p)['deadline']
        - s.evaluate(case, house, s.timing_rule(case), *p)['deadline']
    )[0]
    x = f(test)
    return [
        (
            np.histogram(np.clip(x, EDGES[0], EDGES[-1]), EDGES)[0] if x.std() > 1 else 0 * EDGES[1:],
            f(markets.history()),
        )
    ]


def paths(workers):
    for status in ('single', 'joint'):
        r = parallel(path_outcomes, [(*c, status) for c in grid()], workers, 24)
        np.savez_compressed(
            f'{RESULTS}/paths_{status}.npz',
            edges=EDGES,
            histogram=sum(a for a, _ in r),
            by_year=np.mean([b for _, b in r], 0),
        )
