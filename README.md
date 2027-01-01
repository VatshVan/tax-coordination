# When does coordinating sales across a household's tax bill pay?

Code, results and machine-checked proofs for the working paper *When Does Coordinating Sales Across a Household's Tax Bill Pay? Tax Brackets and Planning Noise in Taxable Portfolio Transitions* by Vatsh Van (2027).

An investor who replaces an appreciated portfolio must realize its gains. Selling everything at once can push the gains through several tax brackets. Spreading the sales over a few tax years can avoid this, but keeps the investor in the old portfolio for longer. The study measures how much of the value of spreading comes from the brackets, who can benefit, and how close simple rules come to an optimizer.

![Value of brackets by household wages and embedded gain](docs/bracket_value.png)

*Mean value of tax brackets in thousands of dollars for a $300,000 portfolio, by wages and embedded gain.*

## Main findings

- **A bound that needs only income and gain** gives the most tax that spreading a fixed gain can save. It explains where the value arises.
- **Brackets are worth about $1,000 on average for single filers and $1,900 for couples** on a $300,000 portfolio in the main design, if the new portfolio is kept. The value is concentrated in households with large gains and room left beneath a tax step.
- **Most US families with gains have nothing to save by spreading them.** In the 2025 Survey of Consumer Finances the bound is zero for 73% of households with unrealized gains on stocks and funds, and at least $1,000 for 22%.
- **Sampling error can exceed the tax at stake.** An optimizer that plans on a few independent paths can do worse than a simple rule. Matching the mean of the paths removes most of the problem. Errors in the return forecast matter more, and can reverse the gain.
- **An integer program schedules up to 256 lots in seconds**, with a proven bound on what any other schedule could add on the planning paths.

## Contents

| Folder | Contents |
|---|---|
| [`code`](code) | Tax rules, simulator, optimizers, experiments, tests and saved results (Python) |
| [`proofs`](proofs) | Propositions and lemmas (Lean 4 with Mathlib) |

The two are independent, and each has its own instructions.

## Quick start

With Python 3.12:

```bash
git clone https://github.com/VatshVan/tax-coordination.git
cd tax-coordination/code
pip install -r requirements.txt
python -m pytest        # tests
python figures.py       # every table and figure of the paper, from the saved results
```

Nothing needs to be downloaded for this. Two tests need price data and are skipped without it. To rerun the experiments, see [`code/README.md`](code/README.md).

## Reproducibility

- Every random draw is seeded, so each case can be regenerated alone.
- Predictions for the main experiments were written down before the runs they concern, and are kept in [`code/protocols`](code/protocols). They were private records and not a public registration.
- Price and survey files are not included. Scripts download them from their sources.

## Citation

```bibtex
@unpublished{van2027coordinating,
  author = {Van, Vatsh},
  title  = {When Does Coordinating Sales Across a Household's Tax Bill Pay?
            Tax Brackets and Planning Noise in Taxable Portfolio Transitions},
  year   = {2027},
  note   = {Working paper}
}
```

## License

Copyright 2027 Vatsh Van. Licensed under the [Apache License 2.0](LICENSE). Price and survey data are not part of this repository and remain under the terms of their providers.

## Disclaimer

The tax rules are a stylized model of US federal rules for 2026 and one flat state tax. They are for research and are not tax or investment advice.
