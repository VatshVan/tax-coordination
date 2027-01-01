"""The integer program against enumeration of all schedules, with short-term lots, losses and carryovers."""

import pytest

from experiments.integer_program import random_case
from taxcoord import integer, schedule as s


@pytest.mark.parametrize('seed', range(40))
def test_against_enumeration(seed):
    case, tax, paths = random_case(seed)
    best = s.evaluate(case, tax, s.all_schedules(6), *paths)['deadline'].mean(1).max()
    dates, value, bound = integer.solve(case, tax, *paths)
    assert bound > best - 0.02  # never below the true optimum
    assert value > best - 0.01 * abs(best - case.value.sum()) - 60, (best - value, bound - best)
