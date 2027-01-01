# Proofs

`TransitionProofs.lean` holds 22 results in Lean 4. Propositions 1, 2, 6, 7 and 8 of the paper and all its lemmas are proved in full. For Propositions 3, 4, 5 and 9 the file proves the mathematical core, and the paper supplies the remaining steps. The comment at the top of the file says what each theorem states.

Install [elan](https://github.com/leanprover/elan), then run the following here. Versions are pinned. Mathlib needs about 8 GB of disk.

```bash
lake exe cache get
lake build
```

The build prints the axioms behind each theorem. They should be only `propext`, `Classical.choice` and `Quot.sound`. `sorryAx` would mean an unfinished proof.
