"""Stylized 2026 tax rules for wages, capital gains and qualified dividends, and the flat taxes used for comparison.

Every tax object has
    tax(year, short, long, carry, dividends=0) -> (additional tax, carry to next year)
    premium(year, short, long, carry, dividends) -> additional Medicare premium
    thresholds(year) -> long-term gains at which the household's rate steps up
A carry is a pair (short, long) of nonpositive amounts. A plain zero means no carry.
Sources: Rev. Proc. 2025-32; 26 U.S.C. 1211, 1212, 1222, 1411; 35 ILCS 5/201; Federal Register, 19 November 2025.
"""

import numpy as np

INDEXATION = 1.024  # yearly growth of indexed thresholds after 2026
STATE = 0.0495  # Illinois
RULES = {
    'single': dict(
        deduction=16100,
        zero_rate=49450,
        fifteen=545500,
        surtax=200000,
        brackets=[12400, 50400, 105700, 201775, 256225, 640600],
        part_b=[109000, 137000, 171000, 205000, 500000],
        enrollees=1,
    ),
    'joint': dict(
        deduction=32200,
        zero_rate=98900,
        fifteen=613700,
        surtax=250000,
        brackets=[24800, 100800, 211400, 403550, 512450, 768700],
        part_b=[218000, 274000, 342000, 410000, 750000],
        enrollees=2,
    ),
}
INCREMENTS = [
    0.02,
    0.10,
    0.02,
    0.08,
    0.03,
    0.02,
]  # steps of the ordinary schedule above its first rate of 10%
PART_B = [0, 81.20, 202.90, 324.60, 446.30, 487.00]  # extra monthly premium by tier, per enrollee


def positive(x):
    return np.maximum(x, 0.0)


def split(carry):
    return carry if isinstance(carry, tuple) else (0.0 * np.asarray(carry, float),) * 2


def carryover(short, long, taxable_income):
    """Losses left after netting, by character (Schedule D carryover worksheet). `short` and `long` already include the
    carry into the year. The $3,000 deduction counts as used only up to taxable income, short-term losses first.
    """
    used = np.minimum(np.minimum(3000.0, positive(-(short + long))), max(0.0, taxable_income))
    return (
        -positive(positive(-short) - used - positive(long)),
        -positive(positive(-long) - positive(short) - positive(used - positive(-short))),
    )


class Household:
    """wages: one amount, or one for each year of the calendar. Later years use the last."""

    name = 'household'

    def __init__(self, wages, status='single', medicare=False):
        self.wages = [float(w) for w in np.atleast_1d(wages)]
        if min(self.wages) < 10000:
            raise ValueError('wages below $10,000 are not modeled')
        self.rules, self.medicare = RULES[status], medicare

    def wage(self, year):
        return self.wages[min(year - 2026, len(self.wages) - 1)]

    def tax(self, year, short, long, carry, dividends=0.0):
        r, f, w, q = self.rules, INDEXATION ** (year - 2026), self.wage(year), dividends
        a, b = split(carry)
        s, n = short + a, long + b  # net within each character, then together
        g = s + n
        ded = r['deduction'] * f
        ordinary = np.minimum(positive(g), positive(s))
        net = np.maximum(g, -3000)
        change = ordinary + np.minimum(g, 0).clip(-3000)
        regular = lambda x: 0.10 * x + sum(positive(x - f * c) * d for c, d in zip(r['brackets'], INCREMENTS))
        gains = lambda x: 0.15 * positive(x - f * r['zero_rate']) + 0.05 * positive(x - f * r['fifteen'])
        before, after = positive(w - ded), positive(w + change - ded)
        total = positive(w + change + positive(g - ordinary) + q - ded)
        surtax = 0.038 * positive(np.minimum(positive(net) + q, w + net + q - r['surtax']))
        tax = regular(after) - regular(before) + gains(total) - gains(after) + surtax + STATE * (net + q)
        return tax, carryover(s, n, w - ded)

    def premium(self, year, short, long, carry, dividends):
        if not self.medicare:
            return 0.0 * (short + long)
        f = INDEXATION ** (year - 2026)
        cut = np.array(self.rules['part_b']) * f
        cost = np.array(PART_B) * f * 12 * self.rules['enrollees']
        tier = lambda m: cost[np.where(m >= cut[4], 5, sum((m > c).astype(int) for c in cut[:4]))]
        w = self.wage(year)
        return tier(w + np.maximum(short + long + sum(split(carry)), -3000) + dividends) - tier(np.array(w))

    def steps(self, year=2026):
        """(rate increase, room beneath it) for long-term gains."""
        r, f, w = self.rules, INDEXATION ** (year - 2026), self.wage(year)
        ded = r['deduction'] * f
        return [
            (0.15, max(0, r['zero_rate'] * f + ded - w)),
            (0.038, max(0, r['surtax'] - w)),
            (0.05, max(0, r['fifteen'] * f + ded - w)),
        ]

    def thresholds(self, year):
        return sorted(room for _, room in self.steps(year) if room > 0)


class Flat:
    """Constant rates. Losses carry forward by character, with no deduction from wages."""

    name = 'flat'

    def __init__(self, short, long):
        self.short, self.long = float(short), float(long)

    def tax(self, year, short, long, carry, dividends=0.0):
        a, b = split(carry)
        s, n = short + a, long + b
        g = s + n
        ordinary = np.minimum(positive(g), positive(s))
        return self.short * ordinary + self.long * (positive(g - ordinary) + dividends), carryover(s, n, 0.0)

    def premium(self, year, short, long, carry, dividends):
        return 0.0 * (short + long)

    def thresholds(self, year):
        return []


class FlatHouseholdLosses(Flat):
    """Flat rates on net gains. A net loss is worth, and carries, what it does under the household's own rules."""

    def __init__(self, short, long, household):
        super().__init__(short, long)
        self.household = household

    def tax(self, year, short, long, carry, dividends=0.0):
        t, out = self.household.tax(year, short, long, carry)
        a, b = split(carry)
        return np.where(short + a + long + b >= 0, super().tax(year, short, long, carry)[0], t), out
