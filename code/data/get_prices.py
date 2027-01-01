"""Download the daily closes, adjusted for dividends and splits, used in the historical replays (needs yfinance).

The files are not part of the repository because they may not be redistributed. Yahoo revises adjusted prices, so a new
download can differ slightly from the one behind the paper. Compare with checksums.txt."""

import os

import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
for fund in ('IWM', 'EFA', 'EEM', 'VNQ', 'SPY'):
    x = yf.download(fund, start='2000-01-01', auto_adjust=True, progress=False)['Close'].squeeze().dropna()
    x.index.name = 'Date'
    x.rename('close').to_csv(os.path.join(HERE, fund + '.csv'))
