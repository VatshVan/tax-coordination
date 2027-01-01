# Run time, size and sources of error: method and predictions

Written 1 January 2027, after a pilot on development seeds 0 to 3. The pilot measured the run time of Algorithm 1 (6, 10, 23 and 69 seconds for 32, 64, 128 and 256 lots) and tried the integer program below. It did not measure any loss of Algorithm 1. The test uses 24 new seeds, 2000 to 2023, at 32, 64, 128 and 256 lots, in one taxable account. The value of a portfolio grows with its number of lots.

**A. Size and time.** Portfolios of Panel A (four lots a holding: two old gains, one gain that becomes long-term, one loss). Algorithm 1, bracket fill and the timing rule, on 64 simulated paths and 19 replays. Algorithm 1 searches at most 20 groups. Up to 128 lots we also run it without this limit. Times are for one process on one core of a desktop computer, with six running at once.

**B. Sources of error.** The same portfolios with every lot long-term and at a gain. Choosing the schedule with the highest mean value on the 16 selection paths is then an integer program, solved to a proven gap of about one millionth of portfolio value. It is solved for lots and for groups. Algorithm 1 runs without its penalties for risk and uneven tax payments, so that both maximize the same mean. On the selection paths the shortfall divides into
- *grouping*: best schedule of lots less best schedule of groups,
- *remaining*: best schedule of groups less the schedule chosen by Algorithm 1,

and we report how much the best rounded plan loses before local search. All schedules are also compared on 256 other simulated paths.

**Predictions** (basis points of starting wealth).
1. Algorithm 1 takes less than three minutes at 256 lots.
2. A: it beats the timing rule on average at 128 and at 256 lots, on simulated paths.
3. A: it is within 5 points of bracket fill at 128 and at 256 lots.
4. B: grouping is the larger part of the shortfall at every size.
5. B: removing the limit of 20 groups gains less than 5 points at 256 lots.
