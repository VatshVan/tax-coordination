# Protocol, fixed before the confirmation cases were generated

Written 31 December 2026, after a pilot (stream 20261231, seeds 0–23). The pilot chose everything below, so its numbers are exploratory. The confirmation uses a new random stream. The files and settings are hashed in `frozen.sha256`.

**Question.** When does coordinating sales across a household's tax bill beat simply waiting until each lot is long-term?

**Baseline.** Sell each lot on the first trade date it is long-term.

**Primary outcome.** Mean value at the deadline over the baseline, on unseen simulated paths. Value after liquidating the destination, and the historical replays, are always reported beside it.

**Policies.** Optimizer (all 729 whole-lot schedules, chosen on 32 balanced draws), bracket fill with spill, even split, strict bracket fill, sell now, sell at the deadline.

**Bracket value.** Optimizer's gain under household tax less its gain under a flat tax. The flat rates make both "sell when long-term" and "sell now" cost exactly the same total tax as under household rules.

**Expected from the pilot.**
1. Bracket value is positive on average.
2. It falls as wages rise and is near zero at $250,000.
3. It rises with the size of the embedded gain.
4. Bracket fill captures part of the optimizer's gain, roughly 40% to 65%, and does not match it.
5. Planning on 16 unbalanced draws costs over $1,000 a household against balanced draws.
6. After liquidation, bracket value is not reliably positive except at the lowest wage.

**Confirmation samples.** Grid: 48 new seeds on the same factor levels. Random: 48 seeds of 24 cases with continuous factor values over wider ranges. No setting changes after this point. Any later test is labelled exploratory.
