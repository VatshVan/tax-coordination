# Re-planning each year: method and predictions, written before any run

Written 1 January 2027.

**Question.** How much is gained by choosing the schedule again at each trade date, instead of fixing it at the start?

**Cases.** The 1,152 six-lot cases of the robustness tables (24 random portfolios, both filing statuses, wages of $20,000, $55,000 and $130,000, gains of $75,000 and $225,000, zero or two short-term lots, return advantage of 0 or 2 points). Planning and evaluation paths are the same, so the fixed schedule reproduces the earlier results.

**Planners.**
- *Fixed*: the optimizer of the main design. 32 balanced paths, one schedule for all dates.
- *Re-planned*: sells on the first date what the fixed schedule sells. On the second date it sees prices, tax paid and losses carried, and chooses again among all schedules for the remaining lots, on 32 new balanced paths for the last period.
- *Anticipating*: also chooses the first date's sales knowing that it will re-plan (32 paths to the second date, 32 onward from each).

**Settings.** (1) Main assumptions. (2, 3) The planner's expected legacy return is wrong by +5 or -5 points at every date. (4, 5) Wages unexpectedly halve, or rise by half, from the second year. The fixed schedule and the first date's decision assume constant wages. Re-planning uses the actual wages.

**Outcome.** Mean value at the deadline over the timing rule, on 400 simulated paths and in the 19 replays. In setting 1 also under the matched flat tax.

**Predictions** (simulated paths, each filing status).
1. Main assumptions: re-planning raises the average gain, by less than 10%.
2. Anticipating adds less than 2% of the fixed gain to re-planning.
3. Re-planning adds more dollars when wages halve unexpectedly than under the main assumptions.
4. With a forecast 5 points too high, re-planning does not turn the single filers' average loss into a gain.
