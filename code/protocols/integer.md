# The integer program for all lots: method and predictions

Written 1 January 2027. The program in `taxcoord/integer.py` was checked against enumeration on 1,500 random six-lot cases and tried on 12 development portfolios (seeds 0, 1 and 3), on planning paths only. The results of Algorithm 1 on the portfolios below were already known. The program had not been run on any of them.

**Portfolios.** (A) The 100 test seeds of `large_portfolios.md`: 32 and 64 lots in one or three accounts. (B) The same seeds, 48 lots with staggered short-term losses in three accounts. (C) The 24 seeds of `scale.md` with mixed lots, 32 to 256 lots in one account.

**Comparison.** The program maximizes mean value at the deadline on the 16 paths that Algorithm 1 uses to select its schedule. Time limit 60 seconds, relative gap one in 100,000. All lots in taxable accounts are scheduled together. Roth accounts are sold at once. Schedules are valued by the same simulator on the same simulated paths and replays as before. Algorithm 1 also weighs risk, so we report the standard deviation as well.

**Predictions** (value at the deadline, basis points of starting wealth).
1. The program finishes within 60 seconds in at least 95% of cases, and the mean distance to its proven bound is below 2 in A, B and C.
2. On simulated paths it beats Algorithm 1 in A and in B (95% range above zero).
3. On simulated paths it beats Algorithm 1 on average at 128 and at 256 lots in C.
4. In the replays it is not more than 5 behind Algorithm 1 in A and in B.
5. It does not beat bracket fill by more than 10 in A.
