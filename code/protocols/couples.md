# Married couples: predictions fixed before any case was run

Written 31 December 2026, after the single-filer results were known. No couple's case had been evaluated. Design, policies, seeds, price paths and analysis are those of the single-filer grid (`settings.json`, stream 20270101, seeds 0–47). Only the tax schedule changes, to 2026 joint filing. Wages are the couple's combined wages. Files are hashed in `frozen_couples.sha256`.

Proposition 2 gives the largest saving from splitting a gain over three years. For couples it moves the value away from the lowest wage, because $20,000 of joint wages leaves room for $111,100 of gain at the 0% rate.

Primary outcome: bracket value at the deadline, simulated paths, 6,912 cases.

1. Bracket value is positive on average.
2. It is highest at $55,000 or $90,000 of wages, not at $20,000 as for single filers.
3. At a gain of $75,000 it is near zero (mean within $150 of zero) for wages of $20,000 and of $55,000. For single filers these cells were $1,892 and $800.
4. It is near zero (within $100) at $250,000 of wages.
5. Bracket fill with spill captures 40% to 65% of the optimizer's gain.
6. Planning on 16 unbalanced paths costs over $1,000 relative to 32 balanced paths.

No directional prediction is made for the outcome after liquidation or for the replays. Both will be reported.
