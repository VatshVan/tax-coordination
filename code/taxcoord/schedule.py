"""Value of schedules, the simple rules, the exact optimizer and the matched flat tax.

L lots, K trade dates, P price paths, S schedules. A schedule gives each lot's sale date, as an array (S, L), or
(1, L, P) for a rule that reacts to prices. Legacy growth is (K, P, assets) and destination growth (K, P).
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .dates import CAL
from .tax import Flat

CASH = 1.02  # yearly growth of tax paid from other funds


@dataclass
class Case:
    value: np.ndarray  # market value of each lot today
    basis: np.ndarray
    lt_from: np.ndarray  # first date on which a sale is long-term
    asset: np.ndarray  # legacy asset of each lot
    spread: float = 0.0  # proportional cost of a trade


def long_held(bought, sold):
    """Whether a purchase has been held for more than one year: the sale comes after the anniversary."""
    try:
        anniversary = bought.replace(year=bought.year + 1)
    except ValueError:  # bought on 29 February
        anniversary = bought.replace(year=bought.year + 1, day=28)
    return sold > anniversary


def evaluate(case, tax, sched, legacy, dest, dividend=0.0):
    """Returns (S, P) arrays: value at the deadline, value if the destination is then sold, total tax, realized
    short- and long-term gains, and dividends. Growth includes dividends at the yearly yield `dividend`."""
    K, years, t = CAL.K, CAL.years, CAL.t
    keep = 1 - case.spread
    sc = sched[:, :, None] if sched.ndim == 2 else sched
    P = dest.shape[1]
    drag = (1 + dividend) ** -t
    zero = np.zeros((sc.shape[0], P))
    units, external, cash, paid, carry = (zero.copy() for _ in range(5))
    bought = []
    S = N = Q = 0.0
    for k in range(K):
        gross = legacy[k][:, case.asset].T * case.value[:, None] * drag[k]
        price = dest[k] * drag[k]
        proceeds = gross * keep
        gain = proceeds - case.basis[:, None]
        long = (case.lt_from <= k)[:, None]
        on = np.broadcast_to(sc == k, sc.shape[:2] + (P,)).astype(float)
        total = lambda z, m=on: np.einsum('slp,lp->sp', m, z)
        amount, s, n = total(proceeds), total(gain * ~long), total(gain * long)
        due, out = tax.tax(years[k], s, n, carry)
        withheld = np.clip(due, 0, amount)
        external = external * (CASH ** (t[k] - t[k - 1]) if k else 1) + due - withheld
        spend = amount - withheld + cash
        units = units + spend * keep / price
        bought.append((spend, spend * keep / price))
        q = 0.0
        if dividend and k < K - 1:
            held = np.broadcast_to(sc > k, sc.shape[:2] + (P,)).astype(float)
            q = ((1 + dividend) ** (t[k + 1] - t[k]) - 1) * (total(gross, held) + units * price)
        more = tax.tax(years[k], s, n, carry, q)[0] - due if dividend else 0.0
        cash = q - more
        external = external + tax.premium(years[k], s, n, carry, q)
        paid += due + more
        S, N, Q = S + s, N + n, Q + q
        if k < K - 1:
            carry = out
    deadline = units * price - external
    # Selling the destination at the deadline, on top of that year's other items
    late_s = late_n = receipts = 0.0
    for k, (cost, u) in enumerate(bought):
        r = u * price * keep
        receipts = receipts + r
        if long_held(CAL.days[k], CAL.days[-1]):
            late_n = late_n + r - cost
        else:
            late_s = late_s + r - cost
    extra = tax.tax(years[-1], s + late_s, n + late_n, carry)[0] - due
    return dict(
        deadline=deadline,
        liquid=receipts - extra - external,
        tax=paid,
        short=S,
        long=N,
        dividends=Q,
        carry=out,
        units=units,
        bought=bought,
    )


def value_if_held(case, tax, sched, legacy, dest, years, growth=1.08, surprise=1.0, character='anniversary'):
    """Destination sold in one year, `years` after the deadline, in deadline dollars. `surprise` multiplies its growth.

    `character` sets which purchases are long-term: by the rule on the exact anniversary of the deadline
    ('anniversary'), all of them, as just after it ('after'), or as on the deadline itself ('deadline')."""
    o = evaluate(case, tax, sched, legacy, dest)
    if years == 0:
        return o['liquid']
    v = o['units'] * dest[-1]
    g = growth**years
    received = dest[-1] * g * surprise * (1 - case.spread)
    last = CAL.days[-1]
    sold = last if character == 'deadline' else last.replace(year=last.year + years)
    gains = [
        (u * received - cost, character == 'after' or long_held(d, sold))
        for d, (cost, u) in zip(CAL.days, o['bought'])
    ]
    short, long = (sum([x for x, is_long in gains if is_long == kind], 0.0 * v) for kind in (False, True))
    due = tax.tax(last.year + years, short, long, o['carry'])[0]
    return (v * g * surprise * (1 - case.spread) - due) / g - (v - o['deadline'])


def all_schedules(lots):
    return np.array(list(product(range(CAL.K), repeat=lots)), dtype=np.int8)


def optimal(case, tax, plan, metric='deadline', dividend=0.0):
    """The best of all schedules on the planning paths `plan` = (legacy, dest)."""
    every = all_schedules(len(case.value))
    return every[int(np.argmax(evaluate(case, tax, every, *plan, dividend)[metric].mean(1)))][None]


# ------------------------------------------------------------------------------------------------ simple rules
def sell_now(case):
    return np.zeros((1, len(case.value)), int)


def sell_at_deadline(case):
    return np.full((1, len(case.value)), CAL.K - 1)


def timing_rule(case):
    return case.lt_from[None].clip(0, CAL.K - 1)


def fill_step(gain, value, is_long, k, carried, tax, spill=True):
    """Lots to sell this year under bracket fill. `carried` is the total loss carried in.

    Lots at a loss are sold. Long-term lots follow in order of gain per dollar while they fit beneath the next step.
    With `spill`, so does any long-term gain that cannot fit beneath a later year's step.
    """
    lots = range(len(gain))
    sell = [i for i in lots if gain[i] <= 0]
    net = carried + sum(gain[i] for i in sell)
    room = lambda y: (tax.thresholds(y) or [0.0])[0]
    order = sorted((i for i in lots if gain[i] > 0 and is_long[i]), key=lambda i: gain[i] / value[i])
    for i in order:
        if net + gain[i] <= room(CAL.years[k]):
            net += gain[i]
            sell.append(i)
    if spill:
        later = sum(room(CAL.years[j]) for j in range(k + 1, CAL.K)) - sum(
            gain[i] for i in lots if gain[i] > 0 and not is_long[i]
        )
        for i in reversed([i for i in order if i not in sell]):
            if gain[i] <= later:
                later -= gain[i]
            else:
                sell.append(i)
    return sell


def even_step(gain, value, is_long, k):
    """Lots to sell this year when the remaining gain is divided equally over the remaining years."""
    lots = range(len(gain))
    sell = [i for i in lots if gain[i] <= 0]
    budget, net = max(0.0, gain.sum()) / (CAL.K - k), sum(gain[i] for i in sell)
    for i in sorted((i for i in lots if gain[i] > 0 and is_long[i]), key=lambda i: gain[i] / value[i]):
        if net + gain[i] / 2 <= budget:
            net += gain[i]
            sell.append(i)
    return sell


def _yearly(case, legacy, step, tax=None):
    P, L = legacy.shape[1], len(case.value)
    out = np.full((1, L, P), CAL.K - 1)
    for p in range(P):
        left, carried, losses = np.arange(L), 0.0, 0.0
        for k in range(CAL.K - 1):
            v = legacy[k, p, case.asset[left]] * case.value[left] * (1 - case.spread)
            g = v - case.basis[left]
            pick = step(g, v, case.lt_from[left] <= k, k, carried)
            out[0, left[pick], p] = k
            if tax is not None and (carried < 0 or g[pick].sum() < 0):
                long = case.lt_from[left[pick]] <= k
                gains = g[pick][~long].sum(), g[pick][long].sum()
                losses = tax.tax(CAL.years[k], *gains, losses)[1]
                carried = float(sum(losses))
            left = np.delete(left, pick)
    return out


def bracket_fill(case, tax, legacy, spill=True):
    return _yearly(case, legacy, lambda g, v, l, k, c: fill_step(g, v, l, k, c, tax, spill), tax)


def even_split(case, legacy):
    return _yearly(case, legacy, lambda g, v, l, k, c: even_step(g, v, l, k))


def matched_flat(case, household, legacy, dest, dividend=0.0):
    """Flat rates under which the timing rule and selling now each pay the household's total tax on the first path. If
    all lots are long-term the short rate is not identified and is set to the long rate. If the timing rule itself
    realizes short-term gains, because a lot does not qualify by the deadline, both rates are solved together. Dividends
    depend slightly on tax already paid, so the match is iterated."""
    run = lambda tax, sc: {
        k: float(np.asarray(v)[0, 0])
        for k, v in evaluate(case, tax, sc, legacy[:, :1], dest[:, :1], dividend).items()
        if k in ('tax', 'short', 'long')
    } | {
        'q': float(
            np.asarray(evaluate(case, tax, sc, legacy[:, :1], dest[:, :1], dividend)['dividends']).reshape(
                -1
            )[0]
        )
    }
    rule, now = timing_rule(case), sell_now(case)
    t, t0 = run(household, rule)['tax'], run(household, now)['tax']
    flat = household
    for _ in range(6 if dividend else 1):
        a, b = run(flat, rule), run(flat, now)
        if a['short'] > 1:
            short, long = np.linalg.solve([[x['short'], x['long'] + x['q']] for x in (a, b)], [t, t0])
            flat = Flat(short, long)
            continue
        long = t / (a['long'] + a['q'])
        flat = Flat((t0 - long * (b['long'] + b['q'])) / b['short'] if b['short'] > 1 else long, long)
    return flat


def largest_saving(household, gain, years=3, year=2026):
    """Proposition 2: most tax that spreading a long-term gain over `years` equal years can save."""
    return sum(d * min((years - 1) * m, max(gain - m, 0)) for d, m in household.steps(year))
