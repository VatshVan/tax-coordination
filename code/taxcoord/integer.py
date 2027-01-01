"""Schedules by integer programming, for lots of any holding period, with gains and losses.

The program maximizes mean value at the deadline over a set of paths. It models the netting of short- and long-term
results, the deduction of net losses and their carryover with binary variables for each year and path. Two features
are relaxed in the household's favor: the part of a net loss that is carried as short-term may be chosen up to the
short-term loss, and the extra tax on short-term gains is replaced by its largest convex minorant. The optimal value of
the program is therefore an upper bound for every schedule. The schedule it finds is valued with the exact tax.
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from .dates import CAL
from .schedule import CASH, evaluate
from .tax import INDEXATION, STATE


def _kinks(household, year):
    """Amounts of short-term gain at which the household's tax changes slope."""
    r, f, w = household.rules, INDEXATION ** (year - 2026), household.wage(year)
    top = [c * f + r['deduction'] * f - w for c in (0.0, *r['brackets'], r['zero_rate'], r['fifteen'])]
    return sorted(x for x in top if x > 0)


def _minorant(x, y):
    """Lines (slope, intercept) of the largest convex function below the points."""
    hull = []
    for p in zip(x, y):
        while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-1][0]) >= (p[1] - hull[-1][1]) * (
            hull[-1][0] - hull[-2][0]
        ):
            hull.pop()
        hull.append(p)
    return [
        ((b[1] - a[1]) / (b[0] - a[0]), a[1] - a[0] * (b[1] - a[1]) / (b[0] - a[0]))
        for a, b in zip(hull, hull[1:])
    ]


class _Program:
    def __init__(self):
        self.cost, self.low, self.high, self.integer = [], [], [], []
        self.rows, self.cols, self.data, self.least, self.most = [], [], [], [], []

    def variable(self, cost=0.0, high=np.inf, integer=False, low=0.0):
        self.cost.append(cost), self.low.append(low), self.high.append(high), self.integer.append(integer)
        return len(self.cost) - 1

    def constraint(self, terms, least=-np.inf, most=np.inf):
        for column, value in terms:
            self.rows.append(len(self.least)), self.cols.append(column), self.data.append(value)
        self.least.append(least), self.most.append(most)

    def solve(self, limit, gap):
        A = csr_matrix((self.data, (self.rows, self.cols)), (len(self.least), len(self.cost)))
        return milp(
            self.cost,
            integrality=np.array(self.integer, int),
            bounds=Bounds(self.low, self.high),
            constraints=LinearConstraint(A, self.least, self.most),
            options=dict(time_limit=limit, mip_rel_gap=gap),
        )


def solve(case, household, legacy, dest, together=None, limit=60.0, gap=1e-5):
    """Returns sale dates, their mean value under the exact tax, and a proven upper bound for every schedule.

    Lots with equal `together` are sold on one date. `limit` is in seconds. If no schedule is found in time, the dates
    and value are None."""
    K, P, keep, t = CAL.K, dest.shape[1], 1 - case.spread, CAL.t
    L = len(case.value)
    group = np.arange(L) if together is None else np.unique(together, return_inverse=True)[1]
    n = group.max() + 1
    proceeds = keep * case.value[:, None, None] * legacy[:, :, case.asset].transpose(2, 0, 1)
    gain = proceeds - case.basis[:, None, None]
    short = (case.lt_from[:, None] > np.arange(K))[..., None] * gain
    add = lambda x: np.array([x[group == g].sum(0) for g in range(n)])
    total, brief, cash = add(gain), add(short), add(proceeds)
    weight = keep * dest[-1] / dest / P
    m = _Program()
    z = np.array([[m.variable(-(weight[k] * cash[g, k]).sum(), 1, True) for k in range(K)] for g in range(n)])
    for g in range(n):
        m.constraint([(z[g, k], 1.0) for k in range(K)], 1, 1)
    carried, most = {}, np.zeros(P)  # carry variables (short, long) by path, and the largest loss carried
    for k, year in enumerate(CAL.years):
        same = k == 0  # prices today are the same on every path
        blocks = [0] if same else range(P)
        tax = lambda s, l: float(household.tax(year, s, l, 0.0)[0])
        steps, next_carry, next_most = household.steps(year), {}, np.zeros(P)
        for p in blocks:
            g, b = total[:, k, p], brief[:, k, p]
            w = weight[k].sum() if same else weight[k, p]
            credit = CASH ** (t[-1] - t[k]) * (1.0 if same else 1 / P)
            old = carried.get(p)
            up, down = np.maximum(gain[:, k, p], 0).sum(), np.maximum(-gain[:, k, p], 0).sum() + most[p]
            s_up = np.maximum(short[:, k, p], 0).sum()
            s_down = np.maximum(-short[:, k, p], 0).sum() + most[p]
            # Net result: plus - minus
            plus, minus = m.variable(w * STATE, up), m.variable(0.0, down)
            into = [(c, 1.0) for c in old] if old else []
            terms = [(z[j, k], -g[j]) for j in range(n)]
            m.constraint([(plus, 1.0), (minus, -1.0), *terms, *into], 0, 0)
            if down > 0:
                sign = m.variable(0.0, 1, True)
                m.constraint([(plus, 1.0), (sign, -up)], most=0)
                m.constraint([(minus, 1.0), (sign, down)], most=down)
            for rate, room in steps:
                over = m.variable(w * rate)
                m.constraint([(over, 1.0), (plus, -1.0)], least=-room)
            # Short-term result
            if s_up > 0 or s_down > 0:
                s_plus, s_minus = m.variable(0.0, s_up), m.variable(0.0, s_down)
                into = [(old[0], 1.0)] if old else []
                terms = [(z[j, k], -b[j]) for j in range(n) if b[j]]
                m.constraint([(s_plus, 1.0), (s_minus, -1.0), *terms, *into], 0, 0)
                if s_up > 0 and s_down > 0:
                    sign = m.variable(0.0, 1, True)
                    m.constraint([(s_plus, 1.0), (sign, -s_up)], most=0)
                    m.constraint([(s_minus, 1.0), (sign, s_down)], most=s_down)
            if s_up > 0:  # the smaller of the two results is taxed at ordinary rates
                ordinary, which = m.variable(0.0, s_up), m.variable(0.0, 1, True)
                m.constraint([(ordinary, 1.0), (plus, -1.0), (which, up)], least=0)
                m.constraint([(ordinary, 1.0), (s_plus, -1.0), (which, -s_up)], least=-s_up)
                x = [0.0, *[c for c in _kinks(household, year) if c < s_up], s_up]
                extra = m.variable(w)
                for slope, start in _minorant(x, [tax(c, 0.0) - tax(0.0, c) for c in x]):
                    m.constraint([(extra, 1.0), (ordinary, -slope)], least=start)
            # Deduction of up to $3,000 and carryover
            if down > 0:
                r = household.rules
                f, wage = INDEXATION ** (year - 2026), household.wage(year)
                usable = min(
                    3000.0, max(0.0, wage - f * r['deduction'])
                )  # the rest does not reduce the carryover
                x = sorted({0.0, usable, 3000.0} | {wage - f * (r['deduction'] + c) for c in r['brackets']})
                x = [c for c in x if 0 <= c <= 3000]
                every, used = [], []
                for lo, hi in zip(x, x[1:]):
                    saved = (tax(0.0, -lo) - tax(0.0, -hi)) / (hi - lo)
                    every.append((m.variable(-credit * saved, hi - lo), 1.0))
                    if hi <= usable:
                        used.append(every[-1])
                left = m.variable(0.0, down)  # carried as long-term
                brought = m.variable(0.0, s_down)  # carried as short-term
                m.constraint([*every, (minus, -1.0)], most=0)
                m.constraint([(left, 1.0), (brought, 1.0), *used, (minus, -1.0)], 0, 0)
                if s_down > 0:
                    m.constraint([(brought, 1.0), (s_minus, -1.0)], most=0)
                for q in range(P) if same else [p]:
                    next_carry[q], next_most[q] = (brought, left), down
        carried, most = next_carry, next_most
    r = m.solve(limit, gap)
    bound = -r.mip_dual_bound if r.mip_dual_bound is not None else np.inf
    if r.x is None:
        return None, None, bound
    dates = r.x[z.ravel()].reshape(n, K).argmax(1)[group]
    return dates, evaluate(case, household, dates[None], legacy, dest)['deadline'].mean(), bound
