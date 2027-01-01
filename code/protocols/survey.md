# Survey households: method fixed before any saving was computed

Written 1 January 2027, after reading the codebook and before computing any result. No prediction is made.

**Question.** For how many US households could spreading a full replacement of their taxable stocks and funds over three tax years save a material amount of federal tax?

**Data.** Survey of Consumer Finances 2025, public files of the Federal Reserve Board: summary extract, full data set and replicate weights.

**Measure.** The bound of Proposition 2 with three years and the 2026 rules of the paper, applied to each household. It is the largest saving from dividing a long-term gain and not a forecast of what a household would gain.

- *Gain*: net unrealized gain on directly held stocks and mutual funds (`KGSTMF`). Retirement accounts, housing, businesses, trusts and managed accounts are excluded. A net loss gives zero.
- *Income beneath the gain*: wages, business, farm and rental income, taxable interest, dividends, unemployment benefits, pensions, retirement account withdrawals, and 85% of Social Security. Tax-exempt interest, other transfers and realized capital gains are excluded. A negative total is set to zero.
- *Filing status*: joint if the couple reports filing jointly, or is a couple that does not file. All others are treated as single.
- *Dollars*: 2025 dollars of the extract, raised by the 2.4% a year used in the paper.

**Groups.** All households; households with a positive gain; households with a positive gain and at least $100,000 in directly held stocks and funds.

**Reported.** Mean and median, and the share of households with a bound of zero, and of at least $500, $1,000 and $5,000. Standard errors combine the variance across the 999 replicate weights and 6/5 of the variance across the five implicates, as the codebook prescribes.

**Sensitivity.** Two and four years. Half of the gain. Wages as the only income. Realized gains added to income. Social Security fully taxed and untaxed. The additional standard deduction at age 65 ($2,050 single, $1,650 for each spouse).
