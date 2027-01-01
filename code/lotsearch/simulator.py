"""Exact replay of a transition policy on one market path: the scorer every candidate is judged by.

Per node (in this order):
  1. prices move to the node date (total-return index of each holding's asset); household cash earns the cash
     asset's return
  2. dividends of the period (taxable holdings) are booked as qualified dividends and reinvested (basis +)
  3. advisory fees of the period are billed from household cash (fee x period length x value: in arrears)
  4. the policy's orders are executed: sells (tax-aware lots, exit / surrender charge with the annuity free
     corridor, spread), transfers between accounts (conversion = ordinary income, cash-out = ordinary + early
     penalty), buys (spread; a new lot at the node date). At the LAST node the terminal rule x_T = b is enforced
     exactly inside every account, whatever the policy says.
  5. tax: pay-as-you-go. The tax a node's sales add is paid out of the taxable accounts' sale proceeds BEFORE they
     buy, so it is not reinvested. What the proceeds
     cannot cover (dividends, conversions, sales outside taxable) goes to the tax bucket at the node. The year's
     loss carryforward is chained.
After the last node, the score is the after-tax LIQUIDATION value at T: every holding sold at T (exit charges,
spread, its tax in T's tax year) + household cash. "Net of taxes and every cost."

Benchmark: b is the target portfolio bought at t0 with no frictions and held. Every account with
targets is switched at t0 into its target weights (incoming transfer sources included: no tax, no charges, no spread),
then the units drift with the market; dividends are reinvested untaxed; the target's own advisory fees are paid from
the benchmark's cash. B_T is that portfolio's value at T. The terminal rule enforced at the last node is
x_T = b_T, the benchmark's DRIFTED weights inside each account (terminal="drifted", the default), or the static
target weights (terminal="static", the earlier rule).
Implementation shortfall IS = B_T - W_T splits exactly into
    cost     = taxes (paid + liquidation) + fees + exit charges + spread (incl. liquidation) - benchmark fees
    tracking = IS - cost   (return difference of the held portfolio vs the benchmark, plus cash-timing effects)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date

from .model import (
    ANN_NQ,
    ANNUITIES,
    ORDINARY_ON_EXIT,
    TAXABLE,
    TRANSFER_KINDS,
    Lot,
    Problem,
    age_at,
    tax_free_move,
    completed_years,
    exit_rate,
    is_long_term,
    years_between,
)
from .taxes import TaxItems, TaxModel

EPS = 1e-9


@dataclass
class HState:
    lots: list  # [Lot] (units, basis, acquired); annuities: one lot per purchase
    issue_date: date | None
    cy: int = -1  # contract year the free corridor refers to
    free_base: float = 0.0
    free_used: float = 0.0
    next_lot: int = 0

    def add_lot(self, acquired, units, basis):
        # Monotone sequence survives sales and continuation simulations.
        self.next_lot += 1
        self.lots.append(Lot(acquired, units, basis, f"@trade:{self.next_lot}"))


@dataclass
class Orders:
    sell_frac: dict = field(default_factory=dict)  # hid -> fraction of current units to sell
    buy_alloc: dict | None = None  # aid -> {hid: weight} for the account's cash this node
    align: bool = False  # do the terminal alignment now (direct switch)
    sell_lots: dict = field(default_factory=dict)  # hid -> set of lot IDs sold in full


@dataclass
class SimState:
    k: int
    date: date
    price: dict  # hid -> price per unit
    hold: dict  # hid -> HState
    cash: float
    year: int
    ytd: TaxItems
    tax_paid_ytd: float
    carry_in: float
    ledger: dict
    log: list
    bench: dict = field(default_factory=dict)  # hid -> benchmark dollars at the current node
    tax_by_year: dict = field(
        default_factory=dict
    )  # tax year -> the transition's tax for that year (to date)
    external_payments: list = field(default_factory=list)
    tax_payments: list = field(default_factory=list)  # [(node date, tax paid at that node)], every node


@dataclass
class SimResult:
    score: float  # after-tax wealth at T, liquidated if enabled
    gross_value: float  # market value of holdings + cash at T (no liquidation)
    ledger: dict
    log: list
    final_state: SimState
    alignment_error: float
    bench_T: float = 0.0  # frictionless drifted-target benchmark at T
    bench_fees: float = 0.0
    shortfall: float = 0.0  # B_T - score
    cost: float = 0.0  # controllable part of the shortfall
    tracking: float = 0.0  # shortfall - cost (market luck vs the benchmark)
    tax_by_year: dict = field(default_factory=dict)  # tax year -> tax the investor paid for it
    peak_tax: float = 0.0  # largest single-year tax bill in the window (reported only)
    tax_payments: list = field(default_factory=list)  # [(node date, tax paid at that node)]
    lump_w: dict | None = None  # {due date: beta} the run is scored with (None: BETA)

    @property
    def continuing_wealth(self) -> float:
        """Holdings already reflect internal payments. Only external financing remains."""
        return self.gross_value - self.ledger["tax_fv"]


class Simulator:
    def __init__(self, problem: Problem, nodes: list, tax: TaxModel, terminal: str = "drifted"):
        problem.validate()
        assert terminal in ("drifted", "static")
        self.p, self.nodes, self.tax, self.terminal = problem, nodes, tax, terminal
        self._bench = None
        self.liquidate = True  # False: no hypothetical sale at T, saves one tax call
        self.lump_weights = None  # {due date: beta} for the lumpiness term (None: BETA)
        # Price indexes are TOTAL return (adjusted closes, CMA returns). A holding's dividends are part of that
        # return, not on top of it: reinvesting multiplies units by (1 + y dt) and the per-unit price is the
        # index divided by the same cumulative factor, so the value follows the index exactly; the dividend only
        # creates taxable income and basis.
        self._divfac = {}
        for h in problem.holdings:
            f = [1.0]
            for k in range(1, len(nodes)):
                f.append(f[-1] * (1 + h.dividend_yield * years_between(nodes[k - 1], nodes[k])))
            self._divfac[h.hid] = f
        self.acct = {h.hid: h.account for h in problem.holdings}
        self.wrap = {h.hid: problem.accounts[h.account].wrapper for h in problem.holdings}
        self.H = {h.hid: h for h in problem.holdings}

    # ---------------------------------------------------------------------------------------- state
    def initial_state(self) -> SimState:
        p = self.p
        hold = {}
        for h in p.holdings:
            lots = (
                [Lot(l.acquired, l.units, l.basis, l.lot_id) for l in h.lots]
                if h.lots
                else ([Lot(p.start, h.value, h.value)] if h.value > 0 else [])
            )
            tot = sum(l.units for l in lots)
            if h.value > 0 and abs(tot - h.value) > 1e-6 * max(1.0, h.value):  # lots given as fractions
                lots = [Lot(l.acquired, l.units / tot * h.value, l.basis, l.lot_id) for l in lots]
            seen = set()
            for i, lot in enumerate(lots):
                key = str(lot.lot_id) if lot.lot_id is not None else f"@initial:{i}"
                if not key.strip() or key.startswith("@trade:") or key in seen:
                    raise ValueError(f"{h.hid}: invalid or duplicate lot_id {key!r}")
                lot.lot_id = key
                seen.add(key)
            hold[h.hid] = HState(lots, h.issue_date)
        ledger = {
            k: 0.0
            for k in (
                "tax",
                "fees",
                "exit_charges",
                "spread",
                "dividends",
                "conversion_income",
                "early_penalty_base",
                "turnover",
                "tax_fv",
                "tax_internal",
                "tax_external",
            )
        }
        # tax_internal is withheld from proceeds. tax_external includes refunds
        # and shortfalls. Only that signed external balance compounds in tax_fv.
        return SimState(
            0,
            p.start,
            {hid: 1.0 for hid in hold},
            hold,
            p.cash,
            p.start.year,
            TaxItems(),
            0.0,
            0.0,
            ledger,
            [],
            dict(self.bench_start()),
        )

    def units(self, st: SimState, hid: str) -> float:
        return sum(l.units for l in st.hold[hid].lots)

    def value(self, st: SimState, hid: str) -> float:
        return self.units(st, hid) * st.price[hid]

    def total_wealth(self, st: SimState) -> float:
        return sum(self.value(st, h) for h in st.hold) + st.cash

    def account_value(self, st: SimState, aid: str) -> float:
        return sum(self.value(st, h) for h in st.hold if self.acct[h] == aid)

    def age(self, d: date) -> float:
        return age_at(self.p.household.birth_date, d)

    # ---------------------------------------------------------------------------------------- run
    # ---------------------------------------------------------------------------------------- benchmark
    def bench_start(self) -> dict:
        """hid -> benchmark dollars at t0: each account with targets holds its target weights of (its own value +
        the value of every account transferring into it); other accounts keep their current holdings."""
        p = self.p
        val = {h.hid: h.value for h in p.holdings}
        acc_v = {aid: sum(v for h, v in val.items() if self.acct[h] == aid) for aid in p.accounts}
        out = {}
        for aid in p.accounts:
            if aid in p.targets:
                V = acc_v[aid] + sum(acc_v[t.src] for t in p.transfers if t.dst == aid)
                for j, w in p.targets[aid].items():
                    out[j] = w * V
            elif p.transfer_from(aid) is None:
                out.update({h: v for h, v in val.items() if self.acct[h] == aid and v > 0})
        return out

    def benchmark(self, path) -> dict:
        """Frictionless buy-and-hold target on `path`: per-node dollars per holding, cash, fees, B_T."""
        units = dict(self.bench_start())  # price 1.0 at t0
        cash, fees = self.p.cash, 0.0
        values, cash_path = [dict(units)], [cash]
        for k in range(1, len(self.nodes)):
            dt = years_between(self.nodes[k - 1], self.nodes[k])
            cash *= path.at(self.p.cash_asset, k) / path.at(self.p.cash_asset, k - 1)
            v = {}
            for h in units:  # total-return index: dividends reinvested, untaxed
                hh = self.H[h]
                v[h] = units[h] * path.at(hh.asset, k) / path.at(hh.asset, 0)
            f = sum(self.H[h].advisory_fee * dt * v[h] for h in v)
            fees += f
            cash -= f
            values.append(v)
            cash_path.append(cash)
        return {
            "values": values,
            "cash": cash,
            "cash_path": cash_path,
            "fees": fees,
            "B_T": sum(values[-1].values()) + cash,
        }

    def prepare(self, path) -> None:
        """Benchmark along the path (needed by the drifted terminal rule and the shortfall surrogate)."""
        self._bench = self.benchmark(path)

    def terminal_targets(self, st: SimState) -> dict:
        """aid -> {hid: weight} enforced at T: the benchmark's drifted weights, or the static targets."""
        if self.terminal == "static" or not st.bench:
            return self.p.targets
        out = {}
        for aid, tw in self.p.targets.items():
            tot = sum(st.bench.get(j, 0.0) for j in tw)
            out[aid] = {j: st.bench.get(j, 0.0) / tot for j in tw} if tot > EPS else dict(tw)
        return out

    def run(self, policy, path, record: bool = False, start: tuple | None = None) -> SimResult:
        """path: PricePath on self.nodes (index 1.0 at nodes[0]).
        start = (k0, state): continue from a copy of `state`, taken at node k0 after prices moved but BEFORE that
        node's trades (what a policy sees in orders()); the path must agree with the history up to k0."""
        self.prepare(path)
        if start is None:
            k0, st = 0, self.initial_state()
        else:
            k0, st = start[0], copy.deepcopy(start[1])
            st.bench = self._bench["values"][k0]
        for k, d in enumerate(self.nodes):
            if k < k0:
                continue
            if k > k0 or start is None:
                self._advance(st, k, d, path)
            last = k == len(self.nodes) - 1
            if last:
                orders = Orders(align=True)
            else:
                orders = policy.orders(self, st) if policy is not None else Orders()
            self.execute(st, orders)
            self._pay_tax(st)
            if record:
                st.log.append(
                    {
                        "k": k,
                        "date": d.isoformat(),
                        "wealth": round(self.total_wealth(st), 2),
                        "portfolio": round(self.total_wealth(st), 2),
                        "tax_bucket": round(st.ledger["tax_fv"], 2),
                        "tax_paid": round(st.ledger["tax"], 2),
                        "cash": round(st.cash, 2),
                        "values": {h: round(self.value(st, h), 2) for h in st.hold},
                    }
                )
        gross = self.total_wealth(st)
        score, liq = (
            self.liquidation_value(st)
            if self.liquidate
            else (gross - st.ledger["tax_fv"], {"tax": 0.0, "costs": 0.0})
        )
        st.ledger["liquidation_tax"] = liq["tax"]
        st.ledger["liquidation_costs"] = liq["costs"]
        L = st.ledger
        bT, bf = self._bench["B_T"], self._bench["fees"]
        cost = (
            L["tax"]
            + L["liquidation_tax"]
            + L["fees"]
            + L["exit_charges"]
            + L["spread"]
            + L["liquidation_costs"]
            - bf
        )
        tby = dict(st.tax_by_year)
        return SimResult(
            score,
            gross,
            dict(L),
            st.log,
            st,
            self.alignment_error(st),
            bT,
            bf,
            bT - score,
            cost,
            bT - score - cost,
            tby,
            max(tby.values(), default=0.0),
            list(st.tax_payments),
            self.lump_weights,
        )

    def _advance(self, st: SimState, k: int, d: date, path) -> None:
        if self._bench is not None:
            st.bench = self._bench["values"][k]
        if k == 0:
            st.k, st.date = 0, d
            return
        dt = years_between(st.date, d)
        new_year = d.year != st.year
        # prices
        old_val = {h: self.value(st, h) for h in st.hold}
        for hid, h in self.H.items():
            st.price[hid] = path.at(h.asset, k) / path.at(h.asset, 0) / self._divfac[hid][k]
        g = path.at(self.p.cash_asset, k) / path.at(self.p.cash_asset, k - 1)
        st.cash *= g
        st.ledger["tax_fv"] *= g
        if new_year:  # the previous year closed at the previous node: chain carryforward
            out = self.tax.year_tax(st.year, st.ytd, st.carry_in, self.age(date(st.year, 12, 31)))
            st.carry_in = out.carry_out
            st.year, st.ytd, st.tax_paid_ytd = d.year, TaxItems(), 0.0
        # dividends (taxable), reinvested as a new lot at the new price
        for hid, h in self.H.items():
            if h.dividend_yield > 0 and self.wrap[hid] == TAXABLE:
                v = self.value(st, hid)
                dv = h.dividend_yield * dt * v
                if dv > 0 and v > 0:
                    # each reinvestment is a NEW lot bought today (own basis and holding period), as at a broker
                    st.hold[hid].add_lot(d, dv / st.price[hid], dv)
                    st.ytd = st.ytd.plus(qdiv=dv)
                    st.ledger["dividends"] += dv
        # advisory fees on the value at the node (billed in arrears for the period)
        fee = sum(self.H[h].advisory_fee * dt * self.value(st, h) for h in st.hold)
        st.cash -= fee
        st.ledger["fees"] += fee
        st.k, st.date = k, d

    # ---------------------------------------------------------------------------------------- trading
    def _rate(self, hid: str, d: date, lot: Lot | None = None) -> float:
        h = self.H[hid]
        issue = h.issue_date
        if self.wrap[hid] in ANNUITIES and lot is not None and issue is None:
            issue = lot.acquired
        return exit_rate(h.exit_schedule, issue, d)

    def sell(self, st: SimState, hid: str, frac: float, only: set | None = None) -> tuple:
        """Sell `frac` of the holding's units. Returns (net proceeds, TaxItems).
        only (whole lots, taxable holdings): sell exactly the lots specified by ID, in full."""
        frac = min(max(frac, 0.0), 1.0)
        hs, h, w, d = st.hold[hid], self.H[hid], self.wrap[hid], st.date
        u_tot = self.units(st, hid)
        if frac <= EPS or u_tot <= EPS:
            return 0.0, TaxItems()
        if only is not None and w == TAXABLE:
            if not only.issubset({l.lot_id for l in hs.lots}):
                raise ValueError(f"{hid}: unknown or already sold lot_id")
            return self._sell_lots(st, hid, only)
        full = frac >= 1.0 - 1e-6
        price = st.price[hid]
        it = TaxItems()
        if w in ANNUITIES:
            return self._sell_annuity(st, hid, frac, full)
        to_sell = u_tot * (1.0 if full else frac)
        gross = to_sell * price
        rate = self._rate(hid, d)
        cost_exit, cost_spread = rate * gross, h.spread * gross
        net = gross - cost_exit - cost_spread
        if w == TAXABLE:
            # min-tax lot relief: lowest estimated tax per dollar sold first (losses first; approximate marginal
            # rates 40% short-term, 24% long-term incl. NIIT), so a recent high-basis lot can go before an old
            # low-basis one
            def tax_per_dollar(l):
                g = 1.0 - l.basis / max(l.units * price, EPS)
                return g * (0.24 if is_long_term(l.acquired, d) else 0.40)

            lots = sorted(hs.lots, key=tax_per_dollar)
            rem = to_sell
            for l in lots:
                if rem <= EPS:
                    break
                q = min(l.units, rem)
                b = l.basis * q / l.units
                g = q * price * (net / gross) - b
                if is_long_term(l.acquired, d):
                    it = it.plus(lt_gain=g)
                else:
                    it = it.plus(st_gain=g, nii_ord=g)
                l.basis -= b
                l.units -= q
                rem -= q
            hs.lots = [l for l in hs.lots if l.units > EPS]
        else:
            for l in hs.lots:
                q = l.units * to_sell / u_tot
                l.basis -= l.basis * q / l.units
                l.units -= q
            hs.lots = [l for l in hs.lots if l.units > EPS]
        st.ledger["exit_charges"] += cost_exit
        st.ledger["spread"] += cost_spread
        st.ledger["turnover"] += gross
        return net, it

    def _sell_lots(self, st, hid, only: set) -> tuple:
        """Sell the taxable lots specified by IDs in `only`, in full."""
        hs, h, d, price = st.hold[hid], self.H[hid], st.date, st.price[hid]
        sel = [l for l in hs.lots if l.lot_id in only]
        gross = sum(l.units for l in sel) * price
        rate = self._rate(hid, d)
        cost_exit, cost_spread = rate * gross, h.spread * gross
        keep = (gross - cost_exit - cost_spread) / gross if gross > EPS else 0.0
        it = TaxItems()
        for l in sel:
            g = l.units * price * keep - l.basis
            it = it.plus(lt_gain=g) if is_long_term(l.acquired, d) else it.plus(st_gain=g, nii_ord=g)
        hs.lots = [l for l in hs.lots if l.lot_id not in only]
        st.ledger["exit_charges"] += cost_exit
        st.ledger["spread"] += cost_spread
        st.ledger["turnover"] += gross
        return gross * keep, it

    def _sell_annuity(self, st, hid, frac, full):
        hs, h, d = st.hold[hid], self.H[hid], st.date
        price, u_tot = st.price[hid], self.units(st, hid)
        it = TaxItems()
        net_total = 0.0
        for l in list(hs.lots):  # each purchase is its own contract (own surrender clock)
            issue = h.issue_date or l.acquired
            cy = completed_years(issue, d)
            v = l.units * price
            if hs.cy != cy:  # new contract year: the free corridor resets on today's value
                hs.cy, hs.free_base, hs.free_used = cy, self.value(st, hid), 0.0
            w = v * (1.0 if full else frac)
            rate = exit_rate(h.exit_schedule, issue, d)
            free = 0.0 if full else max(0.0, h.free_withdrawal_pct / 100 * hs.free_base - hs.free_used)
            charged = max(0.0, w - free)
            hs.free_used += min(w, free)
            cost = rate * charged + h.spread * w
            net = w - cost
            if self.wrap[hid] == ANN_NQ:  # gain comes out first (LIFO, IRC 72(e))
                gain = max(0.0, v - l.basis)
                taxable = min(net, gain) if not full else max(0.0, net - l.basis)
                it = it.plus(nii_ord=taxable)
                if self.age(d) < 59.5:  # IRC 72(q): 10% additional tax on the taxable part
                    it = it.plus(early=taxable)
                l.basis -= max(0.0, net - taxable) if not full else l.basis
            else:
                l.basis -= l.basis * w / v if v > 0 else 0.0
            l.units -= w / price
            st.ledger["exit_charges"] += rate * charged
            st.ledger["spread"] += h.spread * w
            st.ledger["turnover"] += w
            net_total += net
        hs.lots = [l for l in hs.lots if l.units > EPS]
        return net_total, it

    def buy(self, st: SimState, hid: str, dollars: float, basis: float | None = None) -> None:
        if dollars <= EPS:
            return
        h = self.H[hid]
        cost = h.spread * dollars
        units = (dollars - cost) / st.price[hid]
        st.hold[hid].add_lot(st.date, units, dollars if basis is None else basis)
        if self.wrap[hid] in ANNUITIES and st.hold[hid].issue_date is None and h.issue_date is None:
            pass  # each purchase lot carries its own clock (lot.acquired)
        st.ledger["spread"] += cost
        st.ledger["turnover"] += dollars

    # ---------------------------------------------------------------------------------------- orders
    def target_weights(self, st: SimState, aid: str) -> dict:
        """Weights the policies steer toward during the window: the benchmark's current (drifted) weights."""
        return self.terminal_targets(st).get(aid, {})

    def targets_value_estimate(self, st: SimState, aid: str) -> float:
        """Account value once everything flowing into it has arrived (incoming transfer sources included)."""
        v = self.account_value(st, aid)
        for t in self.p.transfers:
            if t.dst == aid:
                v += self.account_value(st, t.src)
        return v

    def default_alloc(self, st: SimState, aid: str) -> dict:
        tw = self.target_weights(st, aid)
        V = self.targets_value_estimate(st, aid)
        gaps = {j: max(0.0, w * V - self.value(st, j)) for j, w in tw.items()}
        s = sum(gaps.values())
        return {j: g / s for j, g in gaps.items()} if s > EPS else dict(tw)

    def exposure_alloc(self, st: SimState, aid: str, sell_frac: dict) -> dict:
        """Buy weights for account `aid` that fill the gaps in ASSET exposure (target asset dollars - dollars
        already held in that asset, by any holding of the account or of an account transferring into it, after
        this node's sells). A current holding in the same asset as a target holding counts as that exposure, so its
        proceeds go to the assets that are missing. Falls back to the holding gaps."""
        tw = self.target_weights(st, aid)
        srcs = {aid} | {t.src for t in self.p.transfers if t.dst == aid}
        have, V = {}, 0.0
        for h in st.hold:
            if self.acct[h] in srcs:
                v = self.value(st, h) * (1.0 - sell_frac.get(h, 0.0))
                have[self.H[h].asset] = have.get(self.H[h].asset, 0.0) + v
                V += self.value(st, h)
        want = {}
        for j, w in tw.items():
            want[self.H[j].asset] = want.get(self.H[j].asset, 0.0) + w * V
        gap = {a: max(0.0, x - have.get(a, 0.0)) for a, x in want.items()}
        out = {}
        for j, w in tw.items():
            a = self.H[j].asset
            tot = sum(tw[i] for i in tw if self.H[i].asset == a)
            if gap[a] > 0 and tot > 0:
                out[j] = gap[a] * w / tot
        s = sum(out.values())
        return {j: v / s for j, v in out.items()} if s > EPS else self.default_alloc(st, aid)

    def _sell_to_pool(self, st, hid, frac, pool, bpool, only: set | None = None) -> TaxItems:
        """Sell into the account's cash pool. A tax-free move (1035 exchange, rollover) realizes nothing: the
        holding's basis leaves pro rata and is carried to the destination's purchase."""
        aid = self.acct[hid]
        t = self.p.transfer_from(aid)
        free_move = t is not None and tax_free_move(t.kind)
        if free_move:
            hs = st.hold[hid]
            b0, u0 = sum(l.basis for l in hs.lots), self.units(st, hid)
        net, it = self.sell(st, hid, frac, only)
        pool[aid] += net
        if not free_move:
            return it
        u1 = self.units(st, hid)
        keep = b0 * (u1 / u0) if u0 > EPS else 0.0
        for l in st.hold[hid].lots:
            l.basis = keep * l.units / u1 if u1 > EPS else 0.0
        bpool[t.dst] = bpool.get(t.dst, 0.0) + (b0 - keep)
        return TaxItems()

    def _spend_pool(self, st, aid, cash, alloc, bpool) -> None:
        s = sum(alloc.values()) or 1.0
        carried = bpool.pop(aid, None)
        for j, w in alloc.items():
            d = cash * w / s
            self.buy(st, j, d, None if carried is None else carried * d / cash)

    def execute(self, st: SimState, orders: Orders) -> None:
        if orders.align:
            self._align(st)
            return
        pool = {aid: 0.0 for aid in self.p.accounts}
        bpool = {}
        items = TaxItems()
        for hid, f in orders.sell_frac.items():
            if f > EPS:
                items = items.add(self._sell_to_pool(st, hid, f, pool, bpool))
        for hid, ids in orders.sell_lots.items():
            if ids and self.units(st, hid) > EPS:
                items = items.add(self._sell_to_pool(st, hid, 1.0, pool, bpool, set(ids)))
        items = items.add(self._move_transfers(st, pool))
        self._pay_tax_from_pool(st, items, pool)
        for aid, cash in pool.items():
            if cash <= EPS:
                continue
            alloc = (orders.buy_alloc or {}).get(aid) or self.default_alloc(st, aid)
            self._spend_pool(st, aid, cash, alloc, bpool)
            pool[aid] = 0.0
        st.ytd = st.ytd.add(items)

    def _move_transfers(self, st, pool) -> TaxItems:
        it = TaxItems()
        for t in self.p.transfers:
            amt = pool.get(t.src, 0.0)
            if amt <= EPS:
                continue
            kind = TRANSFER_KINDS[t.kind]
            if kind["ordinary"]:
                it = it.plus(ira_ord=amt)
                st.ledger["conversion_income"] += amt
            if kind["early_penalty"] and self.age(st.date) < 59.5:
                it = it.plus(early=amt)
                st.ledger["early_penalty_base"] += amt
            pool[t.dst] = pool.get(t.dst, 0.0) + amt
            pool[t.src] = 0.0
        return it

    def _align(self, st: SimState) -> None:
        """Terminal rule x_T = b inside every account (direct switch when called at node 0)."""
        p = self.p
        pool = {aid: 0.0 for aid in p.accounts}
        bpool = {}
        items = TaxItems()
        for hid in st.hold:  # holdings with no target: sell out
            aid = self.acct[hid]
            if hid not in p.targets.get(aid, {}) and self.units(st, hid) > EPS:
                items = items.add(self._sell_to_pool(st, hid, 1.0, pool, bpool))
        items = items.add(self._move_transfers(st, pool))
        targets = self.terminal_targets(st)
        # A trim reduces the reinvestable pool through its tax. This can require
        # another trim. Estimate all accounts together before committing the bill,
        # so a loss in another account offsets a gain at the same node.
        # When every available dollar is already withheld, cap internal
        # funding at proceeds raised by the initial rebalance. Otherwise a
        # conversion bill can force repeated additional sales just to raise
        # more cash to pay that same bill. Any balance is externally funded.
        cap = None
        for trial in range(128):
            withheld = self._withholding(st, items, pool, cap) if trial else {}
            if (
                trial
                and cap is None
                and withheld
                and all(pool[a] - payment <= EPS for a, payment in withheld.items())
            ):
                cap = sum(withheld.values())
            changed = False
            for aid, tw in targets.items():
                cash = pool[aid] - withheld.get(aid, 0.0)
                V = self._aligned_value(st, tw, cash)
                for j, w in tw.items():
                    v = self.value(st, j)
                    over = v - w * V
                    if over > 1e-10 * max(V, 1.0) and v > EPS:
                        net, it = self.sell(st, j, over / v)
                        pool[aid] += net
                        items = items.add(it)
                        changed |= net > EPS
            if not changed:
                if not trial and any(pool.values()):
                    # Check again with taxes before buying retained targets.
                    if any(self.value(st, j) > EPS for tw in targets.values() for j in tw):
                        continue
                break
        else:
            raise ArithmeticError("tax-funded terminal trim did not converge")
        self._pay_tax_from_pool(st, items, pool, cap)
        for aid, tw in targets.items():
            if pool[aid] <= EPS:
                continue
            V = self._aligned_value(st, tw, pool[aid])
            gaps = {j: max(0.0, w * V - self.value(st, j)) / (1.0 - self.H[j].spread) for j, w in tw.items()}
            self._spend_pool(st, aid, pool[aid], gaps if sum(gaps.values()) else tw, bpool)
        st.ytd = st.ytd.add(items)

    def _aligned_value(self, st, tw, cash):
        """Solve sum((w_j V - v_j)/(1-spread_j)) = available cash for V."""
        if all(self.H[j].spread == 0 for j in tw):
            return sum(self.value(st, j) for j in tw) + cash
        total, scale = cash, 0.0
        for j, w in tw.items():
            keep = 1.0 - self.H[j].spread
            if not 0 < keep <= 1.0:
                raise ValueError(f"{j}: invalid purchase spread")
            total += self.value(st, j) / keep
            scale += w / keep
        return total / scale

    def alignment_error(self, st: SimState) -> float:
        """Largest |weight - target| over every account with targets (should be ~0 after the last node)."""
        err = 0.0
        for aid, tw in self.terminal_targets(st).items():
            V = sum(self.value(st, j) for j in st.hold if self.acct[j] == aid)
            if V <= EPS:
                continue
            for j in st.hold:
                if self.acct[j] == aid:
                    err = max(err, abs(self.value(st, j) / V - tw.get(j, 0.0)))
        return err

    # ---------------------------------------------------------------------------------------- tax
    def _pay_tax_from_pool(self, st: SimState, items: TaxItems, pool: dict, cap=None) -> None:
        """Pay the tax due so far this year (including this node's sales `items`, not yet in st.ytd) out of the
        taxable accounts' cash pools, pro rata to their proceeds. Not added to the tax bucket: the money leaves the
        portfolio. _pay_tax then books only what the pools could not cover."""
        payments = self._withholding(st, items, pool, cap)
        if not payments:
            return
        paid = sum(payments.values())
        for a, payment in payments.items():
            pool[a] -= payment
        st.tax_paid_ytd += paid
        st.tax_payments.append((st.date, paid))
        st.ledger["tax"] += paid
        st.ledger["tax_internal"] += paid

    def _withholding(self, st, items, pool, cap=None):
        """Pro-rata internal funding, without changing balances during trim iteration."""
        aids = [a for a, c in pool.items() if c > EPS and self.p.accounts[a].wrapper == TAXABLE]
        avail = sum(pool[a] for a in aids)
        if avail <= EPS:
            return {}
        out = self.tax.year_tax(st.year, st.ytd.add(items), st.carry_in, self.age(st.date))
        due = out.total - st.tax_paid_ytd
        if due <= EPS:
            return {}
        paid = min(due, avail, cap if cap is not None else avail)
        return {a: paid * (pool[a] / avail) for a in aids}

    def _pay_tax(self, st: SimState) -> None:
        out = self.tax.year_tax(st.year, st.ytd, st.carry_in, self.age(st.date))
        due = out.total - st.tax_paid_ytd
        st.tax_paid_ytd = out.total
        st.tax_by_year[st.year] = out.total
        st.tax_payments.append((st.date, due))
        st.ledger["tax"] += due
        st.external_payments.append((st.date, due))
        st.ledger["tax_external"] += due
        st.ledger["tax_fv"] += due

    def liquidation_value(self, st: SimState) -> tuple:
        """After-tax value if every holding were sold at T (in T's tax year, on top of the year's items)."""
        if not self.p.terminal_liquidation:
            return self.total_wealth(st) - st.ledger["tax_fv"], {"tax": 0.0, "costs": 0.0}
        s2 = copy.deepcopy(st)
        net_total, items, costs0 = 0.0, TaxItems(), s2.ledger["exit_charges"] + s2.ledger["spread"]
        for hid in s2.hold:
            if self.units(s2, hid) <= EPS:
                continue
            net, it = self.sell(s2, hid, 1.0)
            w = self.wrap[hid]
            if w in ORDINARY_ON_EXIT:
                it = it.plus(ira_ord=net)
                if self.age(s2.date) < 59.5:
                    it = it.plus(early=net)
            net_total += net
            items = items.add(it)
        tot = self.tax.year_tax(s2.year, s2.ytd.add(items), s2.carry_in, self.age(s2.date)).total
        tax = tot - s2.tax_paid_ytd
        costs = s2.ledger["exit_charges"] + s2.ledger["spread"] - costs0
        return net_total + st.cash - tax - st.ledger["tax_fv"], {"tax": tax, "costs": costs}
