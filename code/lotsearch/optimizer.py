"""Algorithm 1: relax, round, improve, select."""

from __future__ import annotations

import time

from .lots import LotPolicy, build_groups, round_plan
from .objective import FRONTIER, lump_weights, score_paths
from .policies import DirectNow, DirectT, OpenLoop
from .polish import polish
from .simulator import Simulator
from .surrogate import Surrogate
from .taxes import CachedTax


def expected_returns(sim, market):
    """Expected return of cash, of today's portfolio and of the target."""
    p = sim.p
    r = lambda a: float(market.arith[market.idx(a)])
    held = [h for h in p.holdings if h.value > 0]
    goal = {h for w in p.targets.values() for h in w}
    b = {h: v for h, v in sim.bench_start().items() if h in goal}
    mean = lambda pairs: sum(v * x for v, x in pairs) / sum(v for v, _ in pairs)
    return (
        r(p.cash_asset),
        mean([(h.value, r(h.asset)) for h in held]),
        mean([(v, r(sim.H[h].asset)) for h, v in b.items()]),
    )


def optimize(
    problem,
    tax,
    market,
    dates,
    n_search=4,
    n_select=16,
    search_seed=11,
    select_seed=7,
    balanced=True,
    weights=FRONTIER,
    max_groups=20,
    penalties=True,
):
    """Returns the chosen policy, its name, every candidate's score, the lot groups and seconds spent in each step.

    `max_groups` limits the groups that are searched. Without `penalties` the objective is expected value alone.
    """
    clock, seconds = time.perf_counter(), dict(relax=0.0, improve=0.0, select=0.0)
    sim, fast = Simulator(problem, dates, tax), Simulator(problem, dates, CachedTax(tax, 0))
    cash, now, goal = expected_returns(sim, market)
    lump = lump_weights(dates[0], dates[-1], cash, max(now, goal))
    if not penalties:
        lump = {q: 0.0 for q in lump}
    for s in (sim, fast):
        s.liquidate, s.lump_weights = False, lump
    gamma = problem.household.gamma if penalties else 0.0
    wealth, last = sim.total_wealth(sim.initial_state()), len(dates) - 1
    search = market.simulate(dates, n_search, seed=search_seed, balanced=balanced)
    select = market.simulate(dates, n_select, seed=select_seed, balanced=balanced)
    groups = build_groups(sim)
    at_once = {i for i, g in enumerate(groups) if g.sign == 'n/a' or abs(g.gain) < 1.0}
    free = [i for i in range(len(groups)) if i not in at_once]
    fix = lambda dates_: [0 if i in at_once else d for i, d in enumerate(dates_)]
    candidates, plans = {'sell now': DirectNow(), 'sell at deadline': DirectT()}, {}
    for w in sorted(weights):
        started = time.perf_counter()
        plan = Surrogate(
            sim, sim.initial_state(), market, gamma, objective="after_tax", tax_weight=w
        ).solve()  # relax
        if not plan.status.startswith('optimal'):
            continue
        plans[w] = plan
        other = OpenLoop(plan)
        seconds['relax'] += time.perf_counter() - started
        rounded = fix(round_plan(plan, groups, last))  # round
        candidates[f'rounded {w:g}'] = LotPolicy(groups, rounded, other)
        starts = {'rounded': rounded, 'now': [0] * len(groups), 'deadline': fix([last] * len(groups))}
        started = time.perf_counter()
        best = polish(
            fast, groups, starts, search, gamma, wealth, w, other, max_groups=max_groups, free=free
        )  # improve
        seconds['improve'] += time.perf_counter() - started
        candidates[f'improved {w:g}'] = LotPolicy(groups, best.node, other)
    started = time.perf_counter()
    scores = {
        n: score_paths([sim.run(c, p) for p in select], gamma, wealth, 1.0).J for n, c in candidates.items()
    }  # select
    name = max(scores, key=scores.get)
    seconds['select'] = time.perf_counter() - started
    seconds['total'] = time.perf_counter() - clock
    return dict(
        seconds=seconds,
        policy=candidates[name],
        name=name,
        scores=scores,
        groups=groups,
        plans=plans,
        candidates=candidates,
    )
