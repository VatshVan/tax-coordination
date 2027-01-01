"""Local search on the exact score.

Decision: the sale node of every lot group (LotPolicy). Scored by the exact simulator with the after-tax objective on a
fixed in-sample scenario set (common random numbers: expected path only in deterministic mode). Coordinate descent: for one
group at a time, try every node (the last node = leave it to the terminal rule), keep a change only if it improves
the score by more than `tol`; repeat until a sweep changes nothing. Several starts (the rounded QP plan, "all on
day 1", "all at T"); the best is returned. Memoized, so revisiting a schedule is free.

Scale: with many groups only the "cliff" groups are searched (a long-term date inside the window, or the
largest embedded gains); the others keep their start node.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .lots import LotPolicy
from .objective import LAM, path_value


@dataclass
class PolishResult:
    node: list
    value: float
    start: str
    evals: int
    seconds: float
    trace: list


def polish(
    sim,
    groups: list,
    starts: dict,
    paths: list,
    gamma: float,
    W0: float,
    lam: float = LAM,
    fallback=None,
    tol: float = 1.0,
    max_sweeps: int = 4,
    max_groups: int = 20,
    free: list | None = None,
    start: tuple | None = None,
    buyer=None,
    log=None,
) -> PolishResult:
    """free: indexes of the groups to search (default all); start = (k0, state): score from a mid-window state
    (re-planning), searching nodes k0..M only. log: optional callable(str) for progress lines."""
    t0 = time.time()
    M = len(sim.nodes) - 1
    memo = {}

    def score(node):
        key = tuple(node)
        if key not in memo:
            pol = LotPolicy(groups, node, fallback, buyer=buyer)
            memo[key] = path_value([sim.run(pol, p, start=start) for p in paths], gamma, W0, lam)
        return memo[key]

    k0 = start[0] if start is not None else 0
    free = list(range(len(groups))) if free is None else list(free)
    if len(free) > max_groups:
        cliff = [i for i in free if groups[i].step is not None]
        rest = sorted((i for i in free if i not in cliff), key=lambda i: -abs(groups[i].gain))
        free = sorted(cliff + rest[: max(0, max_groups - len(cliff))])
    best_overall, trace = None, []
    for name, node0 in starts.items():
        node, val = list(node0), score(node0)
        for sweep in range(max_sweeps):
            changed = False
            for i in free:
                for m in range(k0, M + 1):
                    if m == node[i]:
                        continue
                    cand = list(node)
                    cand[i] = m
                    v = score(cand)
                    if v > val + tol:
                        node, val, changed = cand, v, True
            if log:
                log(f"start '{name}' sweep {sweep + 1}: J {val:,.0f}, {len(memo)} schedules evaluated")
            if not changed:
                break
        trace.append((name, round(score(node0), 2), round(val, 2)))
        if best_overall is None or val > best_overall[1]:
            best_overall = (node, val, name)
    node, val, name = best_overall
    return PolishResult(node, val, name, len(memo), time.time() - t0, trace)
