"""Tax rules against a line-by-line return and published 2026 thresholds."""

import numpy as np
import pytest

from taxcoord.tax import Flat, Household, RULES


def schedule_d(wages, deduction, short, long, carried_short, carried_long):
    """Schedule D and its carryover worksheet, with losses carried in as positive amounts. Returns the gain taxed at ordinary
    rates, the gain taxed at long-term rates, the deduction, and the short and long losses carried out."""
    line7, line15 = short - carried_short, long - carried_long
    line16 = line7 + line15
    if line16 >= 0:
        preferred = min(line16, line15) if line15 > 0 else 0.0
        return line16 - preferred, preferred, 0.0, 0.0, 0.0
    line21 = min(3000.0, -line16)
    w3 = max(wages - line21 - deduction + line21, 0.0)
    w4 = min(line21, w3)
    w5 = max(-line7, 0.0)
    w8 = max(-line7 - (w4 + max(line15, 0.0)), 0.0) if line7 < 0 else 0.0
    w11 = max(w4 - w5, 0.0)
    return 0.0, 0.0, line21, w8, max(-line15 - (max(line7, 0.0) + w11), 0.0) if line15 < 0 else 0.0


@pytest.mark.parametrize('status', ['single', 'joint'])
def test_three_year_sequences(status):
    r = np.random.default_rng(5)
    for _ in range(1500):
        w = float(r.choice([15000, 20000, 34000, 90000, 185000, 250000]))
        h = Household(w, status)
        carry, cs, cl = 0.0, 0.0, 0.0
        for y in (2026, 2027, 2028):
            a, b = r.normal(0, 25000, 2)
            tax, carry = h.tax(y, a, b, carry)
            o, p, d, cs, cl = schedule_d(w, RULES[status]['deduction'] * 1.024 ** (y - 2026), a, b, cs, cl)
            assert (
                abs(tax - h.tax(y, o - d, p, 0.0)[0]) < 0.01
                and abs(carry[0] + cs) < 1e-6
                and abs(carry[1] + cl) < 1e-6
            )


def bracket_tax(x, table):
    """Tax from a bracket table of (upper limit, rate)."""
    tax = low = 0.0
    for top, rate in table:
        tax += rate * max(0.0, min(x, top) - low)
        low = top
    return tax


ORDINARY = {
    'single': [
        (12400, 0.10),
        (50400, 0.12),
        (105700, 0.22),
        (201775, 0.24),
        (256225, 0.32),
        (640600, 0.35),
        (1e12, 0.37),
    ],
    'joint': [
        (24800, 0.10),
        (100800, 0.12),
        (211400, 0.22),
        (403550, 0.24),
        (512450, 0.32),
        (768700, 0.35),
        (1e12, 0.37),
    ],
}
GAINS = {
    'single': [(49450, 0.0), (545500, 0.15), (1e12, 0.20)],
    'joint': [(98900, 0.0), (613700, 0.15), (1e12, 0.20)],
}


@pytest.mark.parametrize('status', ['single', 'joint'])
def test_2026_return(status):
    """Positive gains and dividends, from published bracket tables (Rev. Proc. 2025-32)."""
    r, ded, limit = np.random.default_rng(2), RULES[status]['deduction'], RULES[status]['surtax']

    def whole(w, s, n):
        ordinary, total = max(0.0, w + s - ded), max(0.0, w + s + n - ded)
        return (
            bracket_tax(ordinary, ORDINARY[status])
            + bracket_tax(total, GAINS[status])
            - bracket_tax(ordinary, GAINS[status])
            + 0.038 * max(0.0, min(s + n, w + s + n - limit))
            + 0.0495 * (w + s + n)
        )

    for _ in range(3000):
        w, s, n, q = r.uniform(10000, 700000), *(r.uniform(0, 400000, 3) * r.integers(0, 2, 3))
        assert (
            abs(Household(w, status).tax(2026, s, n, 0.0, q)[0] - (whole(w, s, n + q) - whole(w, 0.0, 0.0)))
            < 0.01
        )


def test_carried_loss_keeps_its_character():
    """$10,000 of short-term loss carried in, $10,000 of short- and of long-term gain: 15% of $10,000 remains."""
    for h in (Household(90000), Flat(0.3, 0.15)):
        assert (
            abs(
                h.tax(2026, 1e4, 1e4, (np.array(-1e4), np.array(0.0)))[0]
                - (0.0495 * 1e4 if h.name == 'household' else 0)
                - 1500
            )
            < 0.01
        )


def test_medicare_tiers():
    h = Household(100000, 'single', medicare=True)
    f = lambda g: float(h.premium(2026, 0.0, g, 0.0, 0.0))
    assert f(9000.0) == 0 and abs(f(9001.0) - 81.2 * 12) < 1e-6 and abs(f(400000.0) - 487 * 12) < 1e-6
