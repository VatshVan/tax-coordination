"""The two extreme schedules and the continuous plan, as policies for the simulator."""

from __future__ import annotations

from .simulator import EPS, Orders


class DirectNow:
    name = "direct_0"

    def orders(self, sim, st):
        return Orders(align=True) if st.k == 0 else Orders()


class DirectT:
    name = "direct_T"

    def orders(self, sim, st):
        return Orders()


class OpenLoop:
    name = "optimized_open_loop"

    def __init__(self, plan, name: str | None = None):
        self.plan = plan
        if name:
            self.name = name

    def orders(self, sim, st):
        k = st.k
        if k >= len(self.plan.sells):
            return Orders()
        sells = {
            h: min(1.0, u / max(self.plan.pre_units[k].get(h, 0.0), EPS))
            for h, u in self.plan.sells[k].items()
        }
        return Orders(sells, self.plan.buys[k] or None)
