"""Robustness: other flat taxes, planning methods, a problem with a known solution, wrong forecasts, other markets, risk
aversion, later sale, resampled history, portfolio size and parts of lots."""

from itertools import product

import numpy as np

from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.dates import CAL
from taxcoord.tax import Flat, FlatHouseholdLosses, Household

from .common import RESULTS, STATUS, parallel, rng, save

ONE, TWO = 20270606, 20270607  # random streams
CELLS = list(product((20000, 55000, 130000), (75000, 225000), (0, 2), (0.0, 0.02)))
KEY = 'status seed wage gain short_term advantage '
ERRORS, YEARS = (-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10), (0, 1, 3, 5, 10, 20)


def cases(seeds, status=STATUS, cells=CELLS):
    return [(st, k, *c) for k in range(seeds) for st in status for c in cells]


def start(job, stream):
    st, seed, wage, gain, short, adv = job
    r = lambda *k: rng(stream, seed, *k)
    return (
        pf.portfolio(seed, gain, short),
        Household(wage, st),
        r,
        markets.draws(r(1), 32, adv),
        markets.draws(r(2), 400, adv),
    )


def gains(case, tax, sc, p):
    return (
        s.evaluate(case, tax, sc, *p)['deadline'] - s.evaluate(case, tax, s.timing_rule(case), *p)['deadline']
    )[0]


def flat_taxes(job):
    case, house, r, plan, test = start(job, ONE)
    gain, center = job[3], markets.expected(job[5])
    main = s.matched_flat(case, house, *center)
    gain_of = lambda t: gains(case, t, s.optimal(case, t, plan), test).mean()
    h = gain_of(house)
    o = [
        {
            k: float(np.asarray(v)[0, 0])
            for k, v in s.evaluate(case, house, sc, *center).items()
            if k in ('tax', 'long')
        }
        for sc in (s.timing_rule(case), s.sell_at_deadline(case))
    ]
    pooled = (o[0]['tax'] + o[1]['tax']) / (o[0]['long'] + o[1]['long'])
    t = lambda a, b: float(house.tax(2026, a, b, 0.0)[0])
    first = Flat(t(1000.0, 0.0) / 1000, t(0.0, 1000.0) / 1000)
    last = Flat(*[(t(a, gain + b) - t(0.0, float(gain))) / 1000 for a, b in ((1000.0, 0.0), (0.0, 1000.0))])
    options = {
        'Main: timing rule and sell now': main,
        'Same, with household loss rules': FlatHouseholdLosses(main.short, main.long, house),
        'Timing rule and sell at deadline, pooled': Flat(pooled + main.short - main.long, pooled),
        'Rates on first \\$1,000 of gain': first,
        'Rates on the last dollar, sell now': last,
    }
    return [(*job, n, h, gain_of(f)) for n, f in options.items()]


SIXTEEN = {
    'Independent': 'independent',
    'Antithetic only': 'antithetic',
    'Mean matching only': 'matched',
    'Balanced (both)': 'balanced',
    'Sobol': 'sobol',
}


def planning(job):
    case, house, r, _, _ = start(job, ONE)
    adv = job[5]
    big, far = markets.draws(r(3), 2048, adv), markets.draws(r(4), 8192, adv)
    every = s.all_schedules(6)
    score = np.mean(
        [
            s.evaluate(case, house, every, big[0][:, i : i + 256], big[1][:, i : i + 256])['deadline'].mean(1)
            for i in range(0, 2048, 256)
        ],
        0,
    )
    best = gains(case, house, every[score.argmax()][None], far).mean()
    v = {'Expected path': markets.expected(adv)} | {
        n: markets.draws(r(5), 16, adv, k) for n, k in SIXTEEN.items()
    }
    v = {n: gains(case, house, s.optimal(case, house, p), far).mean() for n, p in v.items()}
    return [(*job, 'Reference (2,048 balanced)', best, 0.0)] + [(*job, n, x, best - x) for n, x in v.items()]


def known_solution(job):
    """Proposition 1 holds exactly: flat rates, equal expected returns, no cost, and losses credited at once at the rate at
    which gains are taxed and reinvested. Value is then a sum over lots on every path, so the general simulator, which
    carries losses forward, is not used here."""
    adv = job[5]
    if adv:
        return []
    case, house, r, _, _ = start(job, TWO)
    case.spread = 0.0
    flat = s.matched_flat(case, house, *markets.expected(0.0))
    K = CAL.K
    rate = np.where(case.lt_from[:, None] <= np.arange(K), flat.long, flat.short)

    def by_lot(legacy, dest):
        worth = case.value[:, None, None] * legacy[:, :, case.asset].transpose(2, 0, 1)
        return (
            ((1 - rate[..., None]) * worth + rate[..., None] * case.basis[:, None, None])
            * (dest[-1] / dest)[None]
        ).mean(2)

    R = (1 + markets.DEST_RETURN) ** CAL.t
    true = (1 - rate) * case.value[:, None] * R[-1] + rate * case.basis[:, None] * R[-1] / R
    lots = np.arange(6)
    best = true.argmax(1)
    chosen = {
        'Timing rule': s.timing_rule(case)[0],
        'Expected path': by_lot(*markets.expected(0.0)).argmax(1),
    } | {
        n: by_lot(*markets.draws(r(4), 16, 0.0, k)).argmax(1)
        for n, k in (
            ('Mean matching only', 'matched'),
            ('Balanced (both)', 'balanced'),
            ('Independent', 'independent'),
        )
    }
    return [
        (*job, n, (true[lots, best] - true[lots, x]).sum(), float((x == best).all()))
        for n, x in chosen.items()
    ]


def forecasts(job):
    case, house, r, _, test = start(job, ONE)
    few = (test[0][:, :64], test[1][:, :64])
    rows = [
        (
            *job,
            str(e),
            *(
                gains(
                    case,
                    house,
                    s.optimal(case, house, markets.draws(r(1), 32, job[5], k, legacy_error=e)),
                    test,
                ).mean()
                for k in ('balanced', 'independent')
            ),
        )
        for e in ERRORS
    ]
    return rows + [(*job, 'fill', gains(case, house, s.bracket_fill(case, house, few[0]), few).mean(), 0.0)]


def other_markets(job):
    case, house, r, plan, test = start(job, ONE)
    sc = s.optimal(case, house, plan)
    rows = []
    for n, k in {
        'As assumed': {},
        'Fat tails (capped Student t, 4 df)': dict(df=4),
        'Correlation 0.30': dict(corr=0.3),
        'Correlation 0.90': dict(corr=0.9),
        'Volatility 1.5 times': dict(vol_scale=1.5),
    }.items():
        x = gains(case, house, sc, markets.draws(r(2), 400, job[5], **k))
        rows.append((*job, n, x.mean(), (x < -0.01).mean()))
    case.spread = 0.005
    x = gains(case, house, s.optimal(case, house, plan), test)
    return rows + [(*job, 'Trading cost 0.50\\% (known)', x.mean(), (x < -0.01).mean())]


def risk_aversion(job):
    case, house, r, plan, test = start(job, ONE)
    every = s.all_schedules(6)
    a = s.evaluate(case, house, every, *plan)['deadline']
    d = a - s.evaluate(case, house, s.timing_rule(case), *plan)['deadline']
    rows = []
    for g in (0, 2, 5, 10):
        x = gains(case, house, every[(a.mean(1) - g / (2 * pf.VALUE) * d.var(1)).argmax()][None], test)
        rows.append((*job, g, x.mean(), x.std(), (x < -0.01).mean()))
    return rows


def later_sale(job):
    case, house, r, plan, test = start(job, ONE)
    flat = s.matched_flat(case, house, *markets.expected(job[5]))
    a, b = s.optimal(case, house, plan), s.optimal(case, flat, plan)
    rule = s.timing_rule(case)
    f = lambda t, sc, n: (
        s.value_if_held(case, t, sc, *test, n) - s.value_if_held(case, t, rule, *test, n)
    ).mean()
    return [(*job, str(n), f(house, a, n), f(flat, b, n)) for n in YEARS] + [
        (*job, 'kept', gains(case, house, a, test).mean(), gains(case, flat, b, test).mean())
    ]


def uncertain_sale(job):
    case, house, r, plan, test = start(job, TWO)
    rule = s.timing_rule(case)
    flat = s.matched_flat(case, house, *markets.expected(job[5]))
    chosen = [(t, s.optimal(case, t, plan)) for t in (house, flat)]
    mu = markets.DEST_RETURN
    s2 = np.log(1 + (markets.VOL[3] / (1 + mu)) ** 2)
    rows = []
    for n in (1, 5, 20):
        k = (
            np.exp((np.log(1 + mu) - s2 / 2) * n + np.sqrt(s2 * n) * r(5).standard_normal(400))
            / (1 + mu) ** n
        )
        held = lambda t, sc, q: s.value_if_held(case, t, sc, *test, n, surprise=q)[0]
        d, flat_d = ([held(t, sc, q) - held(t, rule, q) for q in (1.0, k)] for t, sc in chosen)
        bracket = (d[0] - flat_d[0]).mean(), (d[1] - flat_d[1]).mean()
        rows.append((*job, n, d[0].mean(), d[1].mean(), d[1].std(), (d[1] < -0.01).mean(), *bracket))
    return rows


def resampled(job):
    case, house, r, plan, _ = start(job, ONE)
    p = markets.resampled_history(rng(ONE, 99))
    few = (p[0][:, :200], p[1][:, :200])
    return [
        (
            job[0],
            gains(case, house, s.optimal(case, house, plan), p),
            gains(case, house, s.bracket_fill(case, house, few[0]), few).mean(),
        )
    ]


def size(job):
    """The gain is set by `share` of `value`, so the gain column of the output is zero."""
    st, seed, wage, _, short, adv = job
    _, house, r, plan, test = start((st, seed, wage, 75000, short, adv), ONE)
    rows = []
    for v in (3e5, 1e6, 5e6):
        for share in (0.25, 0.75):
            case = pf.portfolio(seed, share * v, short, value=v)
            flat = s.matched_flat(case, house, *markets.expected(adv))
            rows.append(
                (
                    *job,
                    v,
                    share,
                    *(gains(case, t, s.optimal(case, t, plan), test).mean() for t in (house, flat)),
                )
            )
    return rows


def climb(score, starts):
    """Best schedule reached by single moves and exchanges, scoring all neighbors at once."""
    best = None
    for x in starts:
        x = np.array(x)
        v = score(x[None])[0]
        n = len(x)
        while True:
            near = [np.where(np.arange(n) == i, k, x) for i in range(n) for k in range(3) if k != x[i]]
            for i in range(n):
                for j in range(i + 1, n):
                    if x[i] != x[j]:
                        y = x.copy()
                        y[i], y[j] = x[j], x[i]
                        near.append(y)
            u = score(np.array(near))
            b = int(u.argmax())
            if u[b] <= v + 0.5:
                break
            x, v = near[b], u[b]
        if best is None or v > best[1]:
            best = (x, v)
    return best[0]


def parts_of_lots(job):
    case, house, r, plan, test = start(job, TWO)
    quarter = lambda a: np.repeat(a, 4)
    rule = s.timing_rule(case)
    few = (test[0][:, :64], test[1][:, :64])
    q = s.Case(
        quarter(case.value / 4),
        quarter(case.basis / 4),
        quarter(case.lt_from),
        quarter(case.asset),
        case.spread,
    )
    whole = s.optimal(case, house, plan)
    v = lambda c, sc, p: s.evaluate(c, house, sc, *p)['deadline'].mean(1)
    fine = climb(
        lambda z: v(q, z, plan),
        [quarter(whole[0]), quarter(rule[0]), np.tile([0, 1, 2, 0], 6), np.tile([0, 1, 2, 2], 6)],
    )[None]
    base = v(case, rule, test)[0]
    return [
        (
            *job,
            v(case, whole, test)[0] - base,
            v(q, fine, test)[0] - base,
            v(q, s.bracket_fill(q, house, few[0]), few)[0] - v(case, rule, few)[0],
        )
    ]


def run(workers):
    go = lambda f, jobs, name, columns: save(
        parallel(f, jobs, workers, 4), f'robust_{name}.csv.gz', KEY + columns
    )
    go(flat_taxes, cases(24), 'flat_taxes', 'level household flat')
    go(planning, cases(8, ('single',)), 'planning', 'level improvement regret')
    go(known_solution, cases(24), 'known_solution', 'level loss exact')
    go(forecasts, cases(24), 'forecasts', 'level balanced independent')
    go(other_markets, cases(24), 'markets', 'level improvement behind')
    go(risk_aversion, cases(24), 'risk', 'level improvement sd behind')
    go(later_sale, cases(24), 'later_sale', 'level household flat')
    go(
        uncertain_sale,
        cases(24),
        'uncertain_sale',
        'level fixed random sd behind fixed_bracket random_bracket',
    )
    go(parts_of_lots, cases(12), 'parts', 'whole parts fill')
    go(
        size,
        cases(12, cells=list(product((20000, 130000, 400000), (0,), (0, 2), (0.0, 0.02)))),
        'size',
        'value share household flat',
    )
    rows = parallel(resampled, cases(12), workers, 4)
    for st in STATUS:
        np.save(f'{RESULTS}/markets_{st}.npy', np.mean([x for a, x, _ in rows if a == st], 0))
