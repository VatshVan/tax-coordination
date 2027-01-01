"""Whole-lot sales.

A legacy holding's lots are grouped by the two things that make waiting worth anything:
  step   the date the lot's tax rate steps down inside the window (short-term -> long-term), or None
  sign   gain or loss
Each group is sold IN FULL on one node; different groups of one holding may sell on different nodes (sell the
long-term lots now, the short-term lot after it turns long-term). When a holding's last group sells, the whole
holding goes (its reinvested-dividend lots and any leftovers included). A group left to the last node is sold
by the terminal rule.

Grouped: legacy holdings (no target weight in their account) that are not part of an account transfer. Everything
else (trims of target holdings, transfer sources such as Roth conversions, annuities) follows a fallback plan's
fractions, because there the amount, not the lot, is the decision.
Buys: the account's missing asset exposure toward the target (Simulator.exposure_alloc), or a buyer.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import TAXABLE, is_long_term
from .simulator import EPS, Orders


@dataclass
class LotGroup:
    hid: str
    lot_ids: frozenset  # stable identifiers scoped to hid
    step: object  # date the lots turn long-term inside the window, or None
    sign: str  # gain | loss | n/a (non-taxable)
    units: float  # units at t0
    gain: float  # embedded gain at t0
    label: str


def build_groups(sim) -> list:
    st, p = sim.initial_state(), sim.p
    T = sim.nodes[-1]
    srcs = {t.src for t in p.transfers}
    out = []
    for hid, hs in st.hold.items():
        aid = sim.acct[hid]
        if aid in srcs or hid in p.targets.get(aid, {}) or sim.units(st, hid) <= EPS:
            continue
        if sim.wrap[hid] != TAXABLE:
            if sim.H[hid].exit_schedule:  # annuity with a surrender clock: not a lot decision
                continue
            u = sim.units(st, hid)
            out.append(LotGroup(hid, frozenset(l.lot_id for l in hs.lots), None, "n/a", u, 0.0, f"{hid}:all"))
            continue
        keyed = {}
        for l in hs.lots:
            step = None
            if not is_long_term(l.acquired, sim.nodes[0]):
                d = next((n for n in sim.nodes if is_long_term(l.acquired, n)), None)
                step = d if d is not None and d <= T else None
            g = l.units * st.price[hid] - l.basis
            keyed.setdefault((step, "loss" if g < 0 else "gain"), []).append(l)
        for (step, sign), ls in sorted(
            keyed.items(), key=lambda kv: (kv[0][0] is not None, kv[0][0] or T, kv[0][1])
        ):
            u = sum(l.units for l in ls)
            g = sum(l.units * st.price[hid] - l.basis for l in ls)
            tag = "LT" if step is None else f"ST->LT {step.isoformat()}"
            out.append(
                LotGroup(hid, frozenset(l.lot_id for l in ls), step, sign, u, g, f"{hid}:{tag}:{sign}")
            )
    return out


class LotPolicy:
    """node[i] = node index where group i is sold in full (len(sim.nodes) - 1 or None: left to the terminal rule).
    fallback: a policy whose orders are used for the holdings that are not grouped (e.g. OpenLoop(qp plan)).
    """

    def __init__(self, groups: list, node: list, fallback=None, name: str = "lots", buyer=None):
        """buyer: an object with alloc(sim, st, aid, sell_frac); None = gap filling."""
        self.groups, self.node, self.fallback, self.name, self.buyer = (
            groups,
            list(node),
            fallback,
            name,
            buyer,
        )
        self.grouped = {g.hid for g in groups}

    def orders(self, sim, st):
        k = st.k
        sell_frac, sell_lots = {}, {}
        for i, g in enumerate(self.groups):
            if self.node[i] != k or sim.units(st, g.hid) <= EPS:
                continue
            last = all(
                self.node[j] is not None and self.node[j] <= k
                for j, h in enumerate(self.groups)
                if h.hid == g.hid
            )
            if last:
                sell_frac[g.hid] = 1.0
                sell_lots.pop(g.hid, None)
            elif g.hid not in sell_frac:
                sell_lots[g.hid] = sell_lots.get(g.hid, frozenset()) | g.lot_ids
        if self.fallback is not None:
            fo = self.fallback.orders(sim, st)
            for h, f in fo.sell_frac.items():
                if h not in self.grouped and f > EPS:
                    sell_frac[h] = f
        if not sell_frac and not sell_lots:
            return Orders()
        frac = dict(sell_frac)
        for h, ds in sell_lots.items():
            u = sim.units(st, h)
            frac[h] = sum(l.units for l in st.hold[h].lots if l.lot_id in ds) / u if u > EPS else 0.0
        if self.buyer is not None:
            alloc = {aid: self.buyer.alloc(sim, st, aid, frac) for aid in sim.p.targets}
        else:
            alloc = {aid: sim.exposure_alloc(st, aid, frac) for aid in sim.p.targets}
        return Orders(sell_frac, alloc, sell_lots=sell_lots)


def round_plan(plan, groups: list, M: int) -> list:
    """Whole-lot rounding of a QP plan: each group is sold at the first node where the QP has sold at least half
    of the group's units; never -> M (the terminal rule)."""
    out = []
    for g in groups:
        rows = [u for d, u in plan.lot_sells.get(g.hid, []) if d in g.lot_ids]
        node = M
        if rows and g.units > EPS:
            cum = 0.0
            for m in range(len(rows[0])):
                cum += sum(r[m] for r in rows)
                if cum >= 0.5 * g.units:
                    node = m
                    break
        out.append(node)
    return out
