# Large portfolios: untouched test set, fixed before any case was generated

Written 31 December 2026. The 24 and 16 portfolios reported so far were also used while the heuristic was developed. This test uses 100 new random portfolios (seeds 1000 to 1099) for each of five configurations: 32 and 64 lots, each in one account and in three accounts, and 48 lots with staggered short-term losses in three accounts. The algorithm, settings, tax rules, evaluation paths (64 simulated, 19 historical) and measures are unchanged. Files are hashed in `frozen_panel.sha256`.

Outcome: value at the deadline over the timing rule, basis points of starting wealth, simulated paths.

1. Main configurations: the optimizer with balanced planning paths beats the timing rule on average (95% range above zero).
2. Main configurations: it beats the same optimizer with independent planning paths.
3. Main configurations: it does not differ from bracket fill by more than 5 basis points.
4. Staggered losses: it beats bracket fill by at least 15 basis points.
5. Historical replays, main configurations: the optimizer's average is within 10 basis points of the timing rule.
