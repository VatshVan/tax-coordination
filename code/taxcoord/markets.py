"""Return paths. Legacy assets are three funds, the destination one. Growth is jointly lognormal, or historical."""

import os
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from .dates import CAL

SCALE_CAP = 4.0  # largest multiple of normal volatility under fat tails
DEST_RETURN, VOL, CORR = 0.08, (0.21, 0.18, 0.22, 0.16), 0.65
FUNDS = ('IWM', 'EFA', 'EEM', 'SPY')  # three legacy funds, destination
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def _shocks(rng, n, kind, df):
    k = CAL.K - 1
    m = n // 2 if kind in ('antithetic', 'balanced') else n
    if kind == 'sobol':
        u = np.clip(stats.qmc.Sobol(4 * k, seed=rng).random(n), 1e-9, 1 - 1e-9)
        z = stats.norm.ppf(u).reshape(n, k, 4).transpose(1, 0, 2)
    else:
        z = rng.standard_normal((k, m, 4))
    if df:
        # The scale is capped, because the exponential of an unbounded Student t has no finite mean
        scale = lambda c: np.minimum(np.sqrt((df - 2) / c), SCALE_CAP)
        grid = stats.chi2.ppf((np.arange(200000) + 0.5) / 200000, df)
        z = z * scale(rng.chisquare(df, (k, m, 1))) / np.sqrt((scale(grid) ** 2).mean())
    return np.concatenate([z, -z], 1) if m < n else z


def draws(rng, n, advantage, kind='balanced', corr=CORR, vol_scale=1.0, df=None, legacy_error=0.0):
    """n paths. `advantage` is the destination's extra expected return and `legacy_error` is added to the legacy return.
    kind: independent, antithetic (shocks in opposite pairs), matched (means rescaled to their assumed values), balanced
    (both) or sobol. df: degrees of freedom of Student t shocks, whose scale is capped."""
    mu = np.array([DEST_RETURN - advantage + legacy_error] * 3 + [DEST_RETURN])
    vol = np.array(VOL) * vol_scale
    s2 = np.log(1 + (vol / (1 + mu)) ** 2)
    dt = np.diff(CAL.t)[:, None, None]
    z = _shocks(rng, n, kind, df) @ np.linalg.cholesky(corr + (1 - corr) * np.eye(4)).T
    x = np.cumsum((np.log(1 + mu) - s2 / 2) * dt + z * np.sqrt(s2) * np.sqrt(dt), 0)
    x = np.exp(np.concatenate([np.zeros((1, n, 4)), x]))
    if kind in ('balanced', 'matched'):
        x *= ((1 + mu) ** CAL.t[:, None])[:, None] / x.mean(1, keepdims=True)
    return x[..., :3], x[..., 3]


def expected(advantage):
    """The single path of expected growth."""
    x = np.array([1 + DEST_RETURN - advantage] * 3 + [1 + DEST_RETURN]) ** CAL.t[:, None]
    return x[:, None, :3], x[:, None, 3]


def prices(fund):
    return pd.read_csv(
        os.path.join(DATA, fund + '.csv'), index_col='Date', parse_dates=['Date']
    ).close.sort_index()


@lru_cache(None)
def history():
    """19 windows starting each August from 2005 to 2023, on the last trading day on or before each date."""
    p = [prices(f) for f in FUNDS]
    at = lambda d, y: pd.Timestamp(d.replace(year=y + d.year - 2026))
    x = np.array([[[s.asof(at(d, y)) for s in p] for y in range(2005, 2024)] for d in CAL.days])
    x = x / x[:1]
    assert np.isfinite(x).all()
    return x[..., :3], x[..., 3]


def resampled_history(rng, n=1000, block=6):
    """Seventeen-month paths made of six-month blocks of monthly returns."""
    x = pd.concat([prices(f).rename(f) for f in FUNDS], axis=1).resample('ME').last().dropna()
    r = np.log(x).diff().dropna().to_numpy()
    start = rng.integers(0, len(r) - block + 1, (n, 3))
    m = np.concatenate([np.stack([r[i : i + block] for i in start[:, j]]) for j in range(3)], 1)[:, :17]
    c = np.exp(np.cumsum(m, 1))
    x = np.stack([np.ones((n, 4)), c[:, 4], c[:, 16]])
    return x[..., :3], x[..., 3]
