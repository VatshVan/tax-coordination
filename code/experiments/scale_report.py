"""Test the predictions in protocols/scale.md. Usage: python -m experiments.scale_report"""

import pandas as pd

from .common import RESULTS
from .replanning_report import interval


def main():
    size, source = (pd.read_csv(f'{RESULTS}/scale_{k}.csv') for k in ('size', 'sources'))
    wide = lambda d, sample: d[d['sample'] == sample].pivot(
        index=['lots', 'seed'], columns='planner', values='gain'
    )
    show = lambda x: f'{x[0]:7.1f} [{x[1]:.1f}, {x[2]:.1f}]'
    largest = size[(size.lots == 256) & (size.planner == 'algorithm')].total
    print(
        f'1 seconds at 256 lots: mean {largest.mean():.0f}, largest {largest.max():.0f}', largest.max() < 180
    )
    for lots in (32, 64, 128, 256):
        a = wide(size, 'simulated').loc[lots]
        seeds = a.index.to_series()
        lead = interval(a['algorithm'], seeds)
        fill = interval(a['algorithm'] - a['fill'], seeds)
        b = wide(source, 'selection').loc[lots]
        grouping = interval(b['exact, lots'] - b['exact, groups'], seeds)
        rest = interval(b['exact, groups'] - b['algorithm'], seeds)
        print(f'{lots} lots')
        if lots > 64:
            print('2 over the timing rule   ', show(lead), lead[0] > 0)
            print('3 over bracket fill      ', show(fill), abs(fill[0]) < 5)
        print('4 grouping, remaining    ', show(grouping), show(rest), grouping[0] > rest[0])
    gain = interval(b['algorithm, no limit'] - b['algorithm'], seeds)
    print('5 removing the limit     ', show(gain), gain[0] < 5)


if __name__ == '__main__':
    main()
