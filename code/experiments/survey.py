"""The bound of Proposition 2 for US households (Survey of Consumer Finances 2025). See protocols/survey.md."""

import os
import zipfile

import numpy as np
import pandas as pd

from taxcoord.markets import DATA
from taxcoord.tax import INDEXATION, RULES

from .common import save

FOLDER = os.path.join(DATA, 'scf')
IMPLICATES, REPLICATES = 5, 999
SOCIAL_SECURITY_TIMES = {4: 12, 5: 4, 6: 1, 12: 6}  # payments a year by frequency code
AGE_DEDUCTION = {'single': 2050, 'joint': 1650}
LEVELS = (500, 1000, 5000)
INCOME = (0, 50000, 100000, 200000, 400000, 1000000, np.inf)


def _open(name, **options):
    with zipfile.ZipFile(os.path.join(FOLDER, name)) as z, z.open(z.namelist()[0]) as f:
        return pd.read_csv(f, **options) if name.endswith('excel.zip') else pd.read_stata(f, **options)


def households():
    """One row for each household and implicate, in 2026 dollars."""
    extract = _open('scfp2025excel.zip')
    extract.columns = extract.columns.str.lower()
    names = 'y1 x5306 x5307 x5311 x5312 x5708 x5710 x5716 x5722 x5744 x5746 x8023 x104'.split()
    d = extract.merge(_open('scf2025s.zip', columns=names), on='y1', validate='one_to_one')
    assert len(d) == len(extract)
    amount = lambda x: x.where((x >= 0) | (x < -9), 0)  # codes -1 to -9 mark missing signs, not dollars
    lag = (d.ssretinc - d.penacctwd)[d.x5722 > 0].sum() / d.x5722[
        d.x5722 > 0
    ].sum()  # price adjustment of income
    monthly = sum(
        amount(d[a]) * d[b].map(SOCIAL_SECURITY_TIMES).fillna(0)
        for a, b in (('x5306', 'x5307'), ('x5311', 'x5312'))
    )
    security = np.minimum(monthly, amount(d.x5722)) * lag
    f = INDEXATION
    out = pd.DataFrame(
        dict(
            id=d.yy1,
            implicate=d.y1 - 10 * d.yy1,
            weight=d.wgt,
            joint=(d.x5746 == 1) | ((d.x5744 == 5) & (d.x8023 <= 2)),
            older=(d.age >= 65).astype(int) + ((d.x104 >= 65) & (d.x8023 <= 2)).astype(int),
            wages=f * amount(d.wageinc),
            other=f
            * (
                amount(d.bussefarminc)
                + lag * (amount(d.x5708) + amount(d.x5710) + amount(d.x5716))
                + d.ssretinc
                - security
            ),
            security=f * security,
            realized=f * amount(d.kginc),
            portfolio=f * (d.stocks + d.nmmf),
            gain=f * np.maximum(d.kgstmf, 0),
        )
    )
    return out.sort_values(['implicate', 'id']).reset_index(drop=True), lag


def room(d, income, extra_deduction=0.0):
    """(rate increase, room beneath it) for each household."""
    rule = lambda k: np.where(d.joint, RULES['joint'][k], RULES['single'][k])
    deduction = rule('deduction') + extra_deduction
    return [
        (0.15, np.maximum(rule('zero_rate') + deduction - income, 0)),
        (0.038, np.maximum(rule('surtax') - income, 0)),
        (0.05, np.maximum(rule('fifteen') + deduction - income, 0)),
    ]


def bound(d, years=3, share=1.0, security=0.85, wages_only=False, realized=False, age=False):
    """Proposition 2 for each household."""
    income = d.wages if wages_only else d.wages + d.other + security * d.security + realized * d.realized
    single = np.minimum(d.older, 1) * AGE_DEDUCTION['single']
    extra = age * np.where(d.joint, d.older * AGE_DEDUCTION['joint'], single)
    g = share * d.gain.to_numpy()
    steps = room(d, np.maximum(income, 0).to_numpy(), extra)
    return sum(r * np.minimum((years - 1) * m, np.maximum(g - m, 0)) for r, m in steps)


def groups(d):
    return {
        'All households': np.ones(len(d), bool),
        'With a gain': (d.gain > 0).to_numpy(),
        'With a gain and \\$100,000': ((d.gain > 0) & (d.portfolio >= 100000)).to_numpy(),
    }


def weighted_median(x, w):
    o = np.argsort(x)
    return x[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)]


def replicate_weights(d):
    """Weights of the first implicate's households in each of the 999 replicates."""
    w = _open('scf2025rw1s.zip').set_index('yy1').reindex(d.id[d.implicate == 1])
    k = range(1, REPLICATES + 1)
    return np.nan_to_num(
        w[[f'wt1b{i}' for i in k]].to_numpy(float) * w[[f'mm{i}' for i in k]].to_numpy(float)
    )


def estimate(d, x, keep, replicates):
    """Weighted mean of x among the households in `keep`, with its standard error."""
    x, w = np.asarray(x, float), d.weight.to_numpy()
    one = [
        (x * w * keep)[q].sum() / (w * keep)[q].sum()
        for q in ((d.implicate == i).to_numpy() for i in range(1, 6))
    ]
    first = (d.implicate == 1).to_numpy()
    k = keep[first][:, None] * replicates
    sampling = ((x[first][:, None] * k).sum(0) / k.sum(0)).var(ddof=1)
    return np.mean(one), np.sqrt(1.2 * np.var(one, ddof=1) + sampling)


CASES = {
    'Main': {},
    'Two years': dict(years=2),
    'Four years': dict(years=4),
    'Half of the gain': dict(share=0.5),
    'Wages as the only income': dict(wages_only=True),
    'Realized gains added to income': dict(realized=True),
    'Social Security fully taxed': dict(security=1.0),
    'Social Security untaxed': dict(security=0.0),
    'Additional deduction at age 65': dict(age=True),
}


def run(workers=1):
    d, _ = households()
    replicates, rows = replicate_weights(d), []
    for name, options in CASES.items():
        b = bound(d, **options)
        for group, keep in groups(d).items():
            stats = {'mean': b, 'none': b == 0} | {f'at least {v}': b >= v for v in LEVELS}
            rows += [(name, group, k, *estimate(d, v, keep, replicates)) for k, v in stats.items()]
            rows.append((name, group, 'median', weighted_median(b[keep], d.weight.to_numpy()[keep]), np.nan))
    w = d.weight.to_numpy()
    for group, keep in groups(d).items():
        rows.append(('Main', group, 'millions', (w * keep).sum() / 1e6, np.nan))
        rows.append(('Main', group, 'sample', keep.sum() / IMPLICATES, np.nan))
        rows.append(('Main', group, 'median gain', weighted_median(d.gain.to_numpy()[keep], w[keep]), np.nan))
        rows.append(
            (
                'Main',
                group,
                'median portfolio',
                weighted_median(d.portfolio.to_numpy()[keep], w[keep]),
                np.nan,
            )
        )
    # Who can save: by income, age and filing status, among households with a gain
    b, gain = bound(d), groups(d)['With a gain']
    income = np.maximum(d.wages + d.other + 0.85 * d.security, 0).to_numpy()
    older, joint = (d.older > 0).to_numpy(), d.joint.to_numpy()
    parts = {f'income {lo:.0f}': (income >= lo) & (income < hi) for lo, hi in zip(INCOME, INCOME[1:])}
    parts |= {'65 or older': older, 'under 65': ~older, 'joint': joint, 'single': ~joint}
    for name, part in parts.items():
        keep = gain & part
        rows.append(('Main', name, 'at least 1000', *estimate(d, b >= 1000, keep, replicates)))
        rows.append(('Main', name, 'mean', *estimate(d, b, keep, replicates)))
        rows.append(('Main', name, 'sample', keep.sum() / IMPLICATES, np.nan))
    no_step = np.all([m == 0 for _, m in room(d, income)], 0)
    rows.append(('Main', 'With a gain', 'no step left', *estimate(d, no_step, gain, replicates)))
    large = b >= 1000
    rows.append(('Main', 'At least 1000', 'millions', w[large].sum() / 1e6, np.nan))
    rows.append(('Main', 'At least 1000', 'sample', large.sum() / IMPLICATES, np.nan))
    rows.append(('Main', 'At least 1000', '65 or older', *estimate(d, older, large, replicates)))
    rows.append(('Main', 'At least 1000', 'median income', weighted_median(income[large], w[large]), np.nan))
    rows.append(
        ('Main', 'At least 1000', 'median gain', weighted_median(d.gain.to_numpy()[large], w[large]), np.nan)
    )
    return save(rows, 'survey.csv', 'case group statistic value error')
