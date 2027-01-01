# Coordinating capital gains across tax years

Code and machine-checked proofs for a study of when to sell the tax lots of an appreciated portfolio that is being replaced by another. Selling everything at once can push a household's gains through several tax brackets. Spreading sales over years can avoid this, but exposes the household to the old portfolio for longer. The study measures how much of the value of spreading comes from the brackets, and how close simple rules come to an optimizer. It also applies a bound on the tax saving to US households in the 2025 Survey of Consumer Finances.

| Folder | Contents |
|---|---|
| [`code`](code) | Tax rules, simulator, optimizer, experiments, tests and saved results (Python) |
| [`proofs`](proofs) | Propositions and lemmas (Lean 4 with Mathlib) |

The two are independent and each has its own instructions.

The tax rules are a stylized model of US federal rules for 2026 and one flat state tax. They are for research and are not tax or investment advice.
