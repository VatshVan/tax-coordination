"""A schedule fixed at the start against one chosen again at the second date. See protocols/replanning.md."""

import numpy as np

from taxcoord import markets, portfolios as pf, schedule as s
from taxcoord.tax import Household

from .common import parallel, rng, save
from .robustness import KEY, ONE, cases

STREAM, PATHS, CHUNK = 20270808, 32, 50
EVERY = s.all_schedules(pf.LOTS)
SETTINGS = {  # error in the expected legacy return, later wages relative to the first year's
    'main': (0.0, 1.0),
    'forecast too high': (0.05, 1.0),
    'forecast too low': (-0.05, 1.0),
    'wages halve': (0.0, 0.5),
    'wages rise by half': (0.0, 1.5),
}


def last_period(r, n, advantage, error=0.0):
    """Growth between the second and third dates: balanced, with means equal to the planner's assumptions."""
    legacy, dest = markets.draws(r, n, advantage, legacy_error=error)
    target = markets.draws(r, 2, advantage, legacy_error=error)
    ratio = lambda x: x[2] / x[1]
    mean = lambda x: x[2].mean(0) / x[1].mean(0)
    a, b = ratio(legacy), ratio(dest)
    return a * mean(target[0]) / a.mean(0), b * mean(target[1]) / b.mean()


def extend(legacy, dest, growth):
    """Each path to the second date, continued by every growth factor. Returns paths ordered by (path, factor)."""
    a, b = growth
    many, one = np.repeat(legacy[:2], len(b), 1), np.repeat(dest[:2], len(b), 1)
    n = dest.shape[1]
    return (
        np.concatenate([many, many[1:] * np.tile(a, (n, 1))[None]]),
        np.concatenate([one, one[1:] * np.tile(b, n)[None]]),
    )


def expected_values(case, tax, schedules, legacy, dest, growth):
    """Mean value of each schedule from each path's position at the second date. Array (schedules, paths)."""
    n, out = len(growth[1]), []
    for i in range(0, dest.shape[1], CHUNK):
        paths = extend(legacy[:, i : i + CHUNK], dest[:, i : i + CHUNK], growth)
        v = s.evaluate(case, tax, schedules, *paths)['deadline']
        out.append(v.reshape(len(schedules), -1, n).mean(2))
    return np.concatenate(out, 1)


def replan(case, tax, first, legacy, dest, growth):
    """Sale dates, shape (1, lots, paths). `first` marks lots sold on the first date. Later dates are chosen after
    prices on the second date are known. Prices on the last date are not used."""
    options = EVERY[((EVERY == 0) == first).all(1)]
    best = expected_values(case, tax, options, legacy, dest, growth).argmax(0)
    return options[best].T[None]


def anticipate(case, tax, plan, growth):
    """Lots to sell on the first date, when the rest is known to be re-planned on the second."""
    values = expected_values(case, tax, EVERY, *plan, growth)
    code = (EVERY == 0) @ (1 << np.arange(pf.LOTS))
    worth = {c: values[code == c].max(0).mean() for c in np.unique(code)}
    best = max(worth, key=worth.get)
    return (best >> np.arange(pf.LOTS)) % 2 == 1


def one(job):
    status, seed, wage, gain, short, advantage = job
    case, rows = pf.portfolio(seed, gain, short), []
    test = markets.draws(rng(ONE, seed, 2), 400, advantage)
    for name, (error, later) in SETTINGS.items():
        believed = Household(wage, status)
        actual = Household([wage, max(10000, wage * later), max(10000, wage * later)], status)
        plan = markets.draws(rng(ONE, seed, 1), PATHS, advantage, legacy_error=error)
        growth = last_period(rng(STREAM, seed, 1), PATHS, advantage, error)
        ahead = last_period(rng(STREAM, seed, 2), PATHS, advantage, error)
        taxes = [(believed, actual)]
        if name == 'main':
            flat = s.matched_flat(case, believed, *markets.expected(advantage))
            taxes.append((flat, flat))
        for before, after in taxes:
            fixed = s.optimal(case, before, plan)
            first = {'re-planned': fixed[0] == 0, 'anticipating': anticipate(case, before, plan, ahead)}
            for sample, paths in (('simulated', test), ('historical', markets.history())):
                value = lambda x: s.evaluate(case, after, x, *paths)['deadline'][0]
                base = value(s.timing_rule(case))
                chosen = {'fixed': fixed} | {
                    k: replan(case, after, f, *paths, growth) for k, f in first.items()
                }
                for k, x in chosen.items():
                    d = value(x) - base
                    changed = (x != (fixed[..., None] if x.ndim == 3 else fixed)).any(1).mean()
                    rows.append(
                        (*job, name, after.name, sample, k, d.mean(), d.std(), (d < -0.01).mean(), changed)
                    )
    return rows


def run(workers):
    rows = parallel(one, cases(24), workers, 2)
    save(rows, 'replanning.csv.gz', KEY + 'setting tax sample planner improvement sd behind changed')
