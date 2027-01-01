"""Number of planning paths, number of tax years, later sale of the destination, and dividends, wages and Medicare."""

from itertools import product


from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.dates import CAL
from taxcoord.tax import Household

from .common import STATUS, parallel, rng, save

PATHS = (4, 8, 16, 32, 64, 128)


def planning_paths(job):
    seed, wage, gain, short, adv = job
    st = 20270202
    case, house = pf.portfolio(seed, gain, short, st), Household(wage)
    flat = s.matched_flat(case, house, *markets.expected(adv))
    rows = []
    r = lambda *k: rng(st, seed, *k)
    test = markets.draws(r(0), 400, adv)
    rule = s.timing_rule(case)
    for tax in (house, flat):
        sale = lambda sc, p, c='after': s.value_if_held(case, tax, sc, *p, 1, growth=1.0, character=c)
        base = s.evaluate(case, tax, rule, *test)
        gain_of = lambda sc: (s.evaluate(case, tax, sc, *test)['deadline'] - base['deadline']).mean()
        for n in PATHS:
            for b in (False, True):
                rows.append(
                    (
                        *job,
                        tax.name,
                        'paths',
                        n,
                        b,
                        gain_of(
                            s.optimal(
                                case,
                                tax,
                                markets.draws(r(1, n, b), n, adv, 'balanced' if b else 'independent'),
                            )
                        ),
                    )
                )
        rows.append((*job, tax.name, 'paths', 0, True, gain_of(s.optimal(case, tax, markets.expected(adv)))))
        plan = markets.draws(r(2), 32, adv)
        every = s.all_schedules(6)
        for m in ('deadline', 'liquid'):
            rows.append(
                (
                    *job,
                    tax.name,
                    m,
                    32,
                    True,
                    (s.evaluate(case, tax, s.optimal(case, tax, plan, m), *test)[m] - base[m]).mean(),
                )
            )
        best = every[int(sale(every, plan).mean(1).argmax())][None]
        rows.append((*job, tax.name, 'next_year', 32, True, (sale(best, test) - sale(rule, test)).mean()))
        # Only the tax year changes: the schedule and the character of the gains are those of a sale at the deadline
        same = s.optimal(case, tax, plan, 'liquid')
        moved = (sale(same, test, 'deadline') - sale(rule, test, 'deadline')).mean()
        rows.append((*job, tax.name, 'only_year', 32, True, moved))
    return rows


def sampling(workers):
    jobs = [
        (k, *c)
        for k in range(40)
        for c in product((20000, 55000, 130000, 250000), (75000, 225000), (0, 2), (0.0, 0.02))
    ]
    save(
        parallel(planning_paths, jobs, workers),
        'planning_paths.csv.gz',
        'seed wage gain short_term advantage tax kind n balanced value',
    )


def tax_years(job):
    seed, wage, gain, short, adv = job
    st = 20270303
    house = Household(wage)
    rows = []
    for k in (2, 3, 4):
        CAL.use(k)
        case = pf.portfolio(seed, gain, short, st)
        plan, test = markets.draws(rng(st, seed, 1, k), 32, adv), markets.draws(rng(st, seed, 2, k), 200, adv)
        g = lambda tax: (
            s.evaluate(case, tax, s.optimal(case, tax, plan), *test)['deadline']
            - s.evaluate(case, tax, s.timing_rule(case), *test)['deadline']
        ).mean()
        rows.append((*job, k, g(house), g(s.matched_flat(case, house, *markets.expected(adv)))))
    CAL.use(3)
    return rows


def horizon(workers):
    jobs = [
        (k, *c)
        for k in range(24)
        for c in product((20000, 55000, 130000, 250000), (75000, 225000), (0, 2), (0.0, 0.02))
    ]
    save(
        parallel(tax_years, jobs, workers),
        'horizon.csv.gz',
        'seed wage gain short_term advantage years household flat',
    )


# scenario: (wages in each year relative to the first, dividend yield, Medicare)
SCENARIOS = dict(
    base=((1, 1, 1), 0.0, False),
    dividends=((1, 1, 1), 0.02, False),
    wage_fall=((1, 0.5, 0.5), 0.0, False),
    wage_rise=((1, 1.5, 1.5), 0.0, False),
    medicare=((1, 1, 1), 0.0, True),
    together=((1, 0.5, 0.5), 0.02, True),
)


def scenario(job):
    seed, status, wage, gain, short, adv = job
    st = 20270404
    case = pf.portfolio(seed, gain, short)
    rows = []
    plan, test = markets.draws(rng(st, seed, 1), 32, adv), markets.draws(rng(st, seed, 2), 200, adv)
    rule = s.timing_rule(case)
    for name, (relative, y, medicare) in SCENARIOS.items():
        house = Household([max(10000, wage * x) for x in relative], status, medicare)
        flat = s.matched_flat(case, house, *markets.expected(adv), y)
        price = ((1 + y) ** -CAL.t)[:, None, None]  # the rule sees prices without dividends, as the tax does
        v = lambda tax, sc, p: s.evaluate(case, tax, sc, *p, y)['deadline'][0]
        d = [v(t, s.optimal(case, t, plan, dividend=y), test) - v(t, rule, test) for t in (house, flat)]
        rows.append(
            (
                *job,
                name,
                d[0].mean(),
                d[1].mean(),
                d[0].mean() - d[1].mean(),
                (d[0] < -0.01).mean(),
                (v(house, s.bracket_fill(case, house, test[0] * price), test) - v(house, rule, test)).mean(),
            )
        )
    return rows


def features(workers):
    jobs = [
        (k, st, *c)
        for k in range(24)
        for st in STATUS
        for c in product(pf.WAGES, pf.GAINS, (0, 2), pf.ADVANTAGE)
    ]
    save(
        parallel(scenario, jobs, workers),
        'features.csv.gz',
        'seed status wage gain short_term advantage scenario optimizer flat bracket behind fill',
    )
