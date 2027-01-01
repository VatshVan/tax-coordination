"""Random six-lot portfolios and the levels of the main design."""

import numpy as np

from .schedule import Case

MAIN = 20270101  # random stream of the main design
WAGES, GAINS = (20000, 55000, 90000, 130000, 185000, 250000), (30000, 75000, 150000, 225000)
SHORT_TERM, ADVANTAGE, VALUE, LOTS, SPREAD = (0, 2, 4), (0.0, 0.02), 300000, 6, 0.0005


def portfolio(seed, gain, short_term, stream=MAIN, value=VALUE):
    """Six lots, two in each of three funds. The same seed gives the same sizes and shape at every level of gain."""
    r = np.random.default_rng([stream, seed])
    v = r.uniform(0.5, 1.5, LOTS)
    v *= value / v.sum()
    g = r.uniform(0.4, 1.6, LOTS) * v
    share = np.minimum(g * gain / g.sum() / v, 0.95)
    for _ in range(50):  # gains are capped at 95% of value; the rest take up the difference
        free = share < 0.95
        short = gain - (share * v).sum()
        if abs(short) < 0.01:
            break
        share[free] += short / v[free].sum()
        share = np.minimum(share, 0.95)
    assert abs((share * v).sum() - gain) < 1 and (share > 0).all()
    lt = np.zeros(LOTS, int)
    lt[r.permutation(LOTS)[:short_term]] = [1, 2, 1, 2, 1, 2][:short_term]
    return Case(v, v * (1 - share), lt, np.arange(LOTS) % 3, SPREAD)
