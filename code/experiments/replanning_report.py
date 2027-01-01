"""Test the predictions in protocols/replanning.md. Usage: python -m experiments.replanning_report"""

import numpy as np
import pandas as pd

from .common import RESULTS

CASE = ['status', 'seed', 'wage', 'gain', 'short_term', 'advantage']


def table():
    """Improvement over the timing rule by case, with one column for each planner."""
    d = pd.read_csv(RESULTS + '/replanning.csv.gz')
    return d.pivot(
        index=CASE + ['setting', 'tax', 'sample'], columns='planner', values='improvement'
    ).reset_index()


def interval(x, seeds):
    """Mean and 95% range from resampling the random portfolios."""
    m = x.groupby(seeds.to_numpy()).mean().to_numpy()
    b = m[np.random.default_rng(5).integers(len(m), size=(10000, len(m)))].mean(1)
    return x.mean(), *np.quantile(b, [0.025, 0.975])


def main():
    t = table()
    show = lambda x: f'{x[0]:8.0f} [{x[1]:.0f}, {x[2]:.0f}]'
    for status in ('single', 'joint'):
        get = lambda setting, sample='simulated', tax='household': t[
            (t.status == status) & (t.setting == setting) & (t['sample'] == sample) & (t.tax == tax)
        ]
        q, half = get('main'), get('wages halve')
        step = lambda a: interval(a['re-planned'] - a['fixed'], a.seed)
        extra = interval(q['anticipating'] - q['re-planned'], q.seed)
        ratio = step(q)[0] / q['fixed'].mean()
        print(status)
        print(f'1 gain from re-planning {show(step(q))}, {100 * ratio:.1f}%', step(q)[1] > 0 and ratio < 0.1)
        print(f'2 more from anticipating {show(extra)}', extra[0] < 0.02 * q['fixed'].mean())
        print(f'3 when wages halve {show(step(half))}', step(half)[0] > step(q)[0])
        high = get('forecast too high')
        line = f"4 forecast too high: fixed {high['fixed'].mean():.0f}, re-planned {high['re-planned'].mean():.0f}"
        print(line, high['re-planned'].mean() < 0 if status == 'single' else '(single filers only)')


if __name__ == '__main__':
    main()
