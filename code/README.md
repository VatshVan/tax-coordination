# Code

Python 3.12.

```bash
pip install -r requirements.txt
python -m pytest                   # tests, a few seconds
python figures.py                  # every table, figure and number in the paper, from the saved results
```

`figures.py` writes LaTeX tables and PDF figures to `output/`.

## Layout

| Path | Contents |
|---|---|
| `taxcoord/tax.py` | Household tax (single or joint, wages by year, dividends, Medicare premiums) and flat taxes |
| `taxcoord/schedule.py` | Value of a schedule, simple rules, exact optimizer, matched flat tax |
| `taxcoord/markets.py`, `portfolios.py`, `dates.py` | Return paths, random portfolios, trade dates |
| `taxcoord/integer.py` | The method for large portfolios: an integer program with a proven bound |
| `lotsearch/` | The heuristic that weighs risk (Algorithm 1, Appendix A). `optimizer.py` is the entry point |
| `experiments/` | One module for each group of experiments |
| `protocols/` | Designs and predictions written before the runs |
| `results/` | Saved results |
| `tests/` | Tests |

## Rerunning the experiments

The historical replays need daily prices, which may not be redistributed. Download them first with `pip install yfinance` and `python data/get_prices.py`. Yahoo revises adjusted prices, so results that use them can differ slightly from the saved ones. Simulated results do not depend on them.

```bash
python run.py single 11            # one experiment, with 11 worker processes
python run.py all 11               # everything, about two hours
```

| Experiment | Contents |
|---|---|
| `single`, `joint`, `random`, `paths` | Main design, and the distribution of its outcomes |
| `sampling` | Number and kind of planning paths; objective after liquidation |
| `horizon` | Two, three or four tax years |
| `features` | Dividends, changing wages, Medicare premiums |
| `robustness` | Other flat taxes, planning methods, a problem with a known solution, wrong forecasts, other markets, risk aversion, later sale, resampled history, portfolio size, parts of lots |
| `accuracy` | Algorithm 1 against exact solutions, and checks of the propositions |
| `large_development`, `large_test` | Portfolios of 32 to 64 lots: development set and untouched test set |
| `examples` | Two explanatory figures |
| `survey` | The tax-saving bound for US households. Run `python data/get_survey.py` first (36 MB) |
| `replanning` | A schedule fixed at the start against one chosen again each year (about 30 minutes) |
| `scale` | Algorithm 1 at 32 to 256 lots: run time, performance, and errors against an integer program (about 25 minutes) |
| `integer` | The integer program against Algorithm 1 on the same portfolios (about 2 minutes) |
| `sensitivity` | Other modeling choices: matching on wealth, independent evaluation paths, the state tax on losses, rates at liquidation (about 2 minutes) |

`python -m experiments.large_report` tests the recorded predictions about large portfolios, and `python -m experiments.replanning_report` those about re-planning, and `python -m experiments.scale_report` those about size, and `python -m experiments.integer_report` those about the integer program.

Random draws use NumPy's PCG64 generator seeded with `[stream, seed, purpose]`, so every case can be regenerated alone. `tests/test_results.py` does this for two cases.

## Example

```python
import numpy as np
from taxcoord import markets, schedule
from taxcoord.portfolios import portfolio
from taxcoord.tax import Household

case = portfolio(seed=0, gain=150_000, short_term=2)          # six lots worth $300,000
household = Household(wages=20_000, status='single')
plan = markets.draws(np.random.default_rng(1), 32, advantage=0.02)
test = markets.draws(np.random.default_rng(2), 1000, advantage=0.02)

best = schedule.optimal(case, household, plan)                # date of sale of each lot: 0, 1 or 2
gain = (schedule.evaluate(case, household, best, *test)['deadline']
        - schedule.evaluate(case, household, schedule.timing_rule(case), *test)['deadline'])
print(best[0], gain.mean())
```

Enumeration is limited to a few lots. For larger portfolios use the integer program, which also returns an upper bound on the mean value of every schedule:

```python
from taxcoord import integer

dates, value, bound = integer.solve(case, household, *plan)
```
