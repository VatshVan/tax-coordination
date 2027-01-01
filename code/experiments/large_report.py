"""Test the predictions in protocols/large_portfolios.md. Usage: python -m experiments.large_report"""

import numpy as np
import pandas as pd

from .common import RESULTS

INDEX = ['seed', 'holdings', 'accounts', 'path']


def difference(d, a, b, staggered=False, historical=False, metric='deadline'):
    """Method a less method b in basis points of starting wealth: mean, 95% range over seeds, number of seeds."""
    q = d[((d.holdings == 12) == staggered) & ((d.path >= 64) == historical) & d.method.isin([a, b])]
    q = q.assign(points=1e4 * q[metric] / q.initial).pivot(index=INDEX, columns='method', values='points')
    s = (q[a] - q[b]).groupby('seed').mean().to_numpy()
    resampled = s[np.random.default_rng(5).integers(len(s), size=(10000, len(s)))].mean(1)
    return s.mean(), *np.quantile(resampled, [0.025, 0.975]), len(s)


def report(name):
    d = pd.read_csv(f'{RESULTS}/{name}.csv.gz')
    show = lambda x: f'{x[0]:7.1f}  [{x[1]:.1f}, {x[2]:.1f}]  {x[3]} seeds'
    one = difference(d, 'balanced', 'timing')
    two = difference(d, 'balanced', 'independent')
    three = difference(d, 'balanced', 'fill')
    four = difference(d, 'balanced', 'fill', staggered=True)
    five = difference(d, 'balanced', 'timing', historical=True)
    print(name)
    print('1 beats the timing rule              ', show(one), one[1] > 0)
    print('2 beats independent planning paths   ', show(two), two[1] > 0)
    print('3 within 5 points of bracket fill    ', show(three), abs(three[0]) <= 5)
    print('4 staggered: 15 points over fill     ', show(four), four[0] >= 15)
    print('5 replays: within 10 points of timing', show(five), abs(five[0]) <= 10)


if __name__ == '__main__':
    for name in ('large_development', 'large_test'):
        report(name)
