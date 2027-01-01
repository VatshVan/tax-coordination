# Protocols

Each file states a design and predictions, and was written before the cases it describes were generated. They are kept as written, so they use the file names of that time and refer to hash files that fixed that earlier version of the code. The code in this repository is a reorganization of it.

- `main_design.md`: single filers
- `couples.md`: married couples
- `large_portfolios.md`: the 100-portfolio test set of the method for many lots
- `replanning.md`: choosing the schedule again each year
- `scale.md`: run time, size and sources of error
- `integer.md`: the integer program for all lots
- `survey.md`: US households in the Survey of Consumer Finances. The breakdowns by income, age and filing status were added after the main results were seen.

The first two were run with one balance for carried losses. The rules now keep short- and long-term losses apart, as the law does, and the saved results use the corrected rules. Main averages moved by at most about $1.
