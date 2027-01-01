"""Test the predictions in protocols/integer.md. Usage: python -m experiments.integer_report"""

import pandas as pd

from .common import RESULTS
from .replanning_report import interval

KEY = ['seed', 'holdings', 'accounts', 'path']


def paired(part, method, metric='deadline'):
    """Integer program less another method in basis points, by path, for parts A and B."""
    a = pd.read_csv(RESULTS + '/integer.csv.gz').query('part == @part')
    b = pd.read_csv(RESULTS + '/large_test.csv.gz').query('method == @method')
    d = a.merge(b, on=KEY, suffixes=('', '_other'))
    assert len(d) == len(a)
    return d.assign(points=1e4 * (d[metric] - d[metric + '_other']) / d.initial, historical=d.path >= 64)


def by_size():
    """Part C: both methods over the timing rule in basis points, by portfolio."""
    new = pd.read_csv(RESULTS + '/integer_size.csv')
    old = pd.read_csv(RESULTS + '/scale_size.csv').query("planner == 'algorithm'")
    return new.merge(old[['seed', 'lots', 'sample', 'gain']].rename(columns={'gain': 'algorithm'}))


def main():
    show = lambda x: f'{x[0]:7.1f} [{x[1]:.1f}, {x[2]:.1f}]'
    d = pd.read_csv(RESULTS + '/integer.csv.gz').drop_duplicates(['part', 'seed', 'holdings', 'accounts'])
    fast, gap = (d.seconds < 60).mean(), d.groupby('part').gap.mean()
    print(f'1 within 60 s: {100 * fast:.1f}%, gap', gap.round(2).to_dict(), fast >= 0.95 and gap.max() < 2)
    for part in 'AB':
        q = paired(part, 'balanced')
        new, old = interval(q[~q.historical].points, q[~q.historical].seed), interval(
            q[q.historical].points, q[q.historical].seed
        )
        print(f'2 {part}: over Algorithm 1 ', show(new), new[1] > 0)
        print(f'4 {part}: in the replays   ', show(old), old[0] > -5)
    c = by_size().query("sample == 'simulated'")
    for lots in (32, 64, 128, 256):
        q = c[c.lots == lots]
        x = interval(q.integer - q.algorithm, q.seed)
        print(f'3 C, {lots} lots: over Algorithm 1', show(x), x[0] > 0 if lots > 64 else '(no prediction)')
    q = paired('A', 'fill').query('not historical')
    x = interval(q.points, q.seed)
    print('5 A: over bracket fill  ', show(x), x[0] <= 10)


if __name__ == '__main__':
    main()
