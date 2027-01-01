"""Convex multi-period surrogate of the transition problem, built from any simulator state (MPC-ready).

Decision variables over the remaining nodes m = 0..M (m = 0 is "now"):
  q[h][lot][m] >= 0   units sold of each lot (holdings leaving the target, or above their target)
  a[h][m]      >= 0   dollars spent buying a target holding (inside its own account; self-financing per account)
  e[h][m]      >= 0   surrender charge of an annuity (free-corridor epigraph per contract year)
  tax[y]              epigraph of the sampled max-affine tax fit (a heuristic, no global bound)

Monotone (no round trips): a holding going down is only sold before the last node, a holding going
up is only bought; the last node may trade both ways so the hard terminal rule x_T = b is always feasible.
Expected values use the market's arithmetic return. Two objectives:
  objective="absolute"   (the original)  max E[W_T] - gamma/2 * sum_m dt_m v_m' Sigma v_m / W0
  objective="shortfall"  (new)           max E[W_T - B_T] - gamma/2 * sum_m dt_m (v_m - b_m)' Sigma (v_m - b_m) / W0
     b_m = the frictionless drifted-target benchmark's dollars per holding (tracking-error risk, Fadeev). Pass a
     mu-neutral market (CMA.neutral) so the plan cannot buy expected return by timing the switch.
E[B_T] does not depend on the plan, so the shortfall objective only changes the risk term (and the market).
  objective="after_tax"  max E[V_T] - lam * Tax
                                                 - gamma/2 * sum_m dt_m (v_m - b_m)' Sigma (v_m - b_m) / W0
                                                 - max_q beta_q * (pay_q - Tax/Q)
     V_T = holdings + cash at T with no liquidation; Tax = nominal tax of the window's years (tax_weight = lam);
     pay_q = tax due on IRS estimated-tax date q (each node's items x the year's marginal rates, refreshed at
     each refinement).
Terminal rule: x_T = the benchmark's drifted weights (projected with the market's expected returns) when the
simulator uses terminal="drifted", else the static targets.
Everything is scaled by the current wealth W0 for the solver.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

from .market import CMA
from .model import (
    ANN_NQ,
    ANNUITIES,
    ORDINARY_ON_EXIT,
    TAXABLE,
    TRANSFER_KINDS,
    age_at,
    completed_years,
    tax_free_move,
    exit_rate,
    is_long_term,
    years_between,
)
from .taxes import DIMS, TaxItems, build_surrogate

EPS = 1e-9


@dataclass
class Plan:
    status: str
    objective: float  # predicted (scaled back to $) E[W_T] - risk
    expected_wt: float
    risk_penalty: float
    dates: list
    sells: list  # per node: {hid: units}
    buys: list  # per node: {aid: {hid: dollars}}
    pre_units: list  # per node: {hid: units before that node's trades}
    tax_by_year: dict
    x_by_year: dict
    kelley_iters: int
    probes: int
    notes: list = field(default_factory=list)
    lot_sells: dict = field(default_factory=dict)  # hid -> [(lot ID, [units sold per node])]


class Surrogate:
    def __init__(
        self,
        sim,
        st,
        market: CMA,
        gamma: float,
        kelley_iters: int = 6,
        kelley_tol: float = 25.0,
        objective: str = "absolute",
        tax_weight: float = 1.0,
    ):
        assert objective in ("absolute", "shortfall", "pretax", "after_tax")
        self.tax_weight = tax_weight  # A in the pretax objective; lambda in after_tax
        self._rates = None  # {year: {dim: marginal rate}} for the payment-lumpiness term
        self.sim, self.st, self.mk, self.gamma, self.objective = sim, st, market, gamma, objective
        self.p = sim.p
        self.D = sim.nodes[st.k :]
        self.M = len(self.D) - 1
        self.t = np.array([years_between(self.D[0], d) for d in self.D])
        self.dt = np.diff(self.t)
        self.kelley_iters, self.kelley_tol = kelley_iters, kelley_tol
        self.W0 = max(sim.total_wealth(st), 1.0)
        self.years = sorted({d.year for d in self.D})
        self._classify()
        self._tax_models()

    # ------------------------------------------------------------------------------ setup
    def _P(self, hid, m):
        h = self.sim.H[hid]
        fb = getattr(self.mk, "factor_between", None)  # perfect-foresight market
        if fb is not None:
            return self.st.price[hid] * fb(h.asset, self.D[0], self.D[m])
        return self.st.price[hid] * self.mk.expected_factor(h.asset, self.t[m])

    def _B(self, hid, m) -> float:
        """Benchmark dollars (/W0) of a holding at node m, projected from the current node with the market."""
        b = self.st.bench.get(hid, 0.0)
        if b <= 0:
            return 0.0
        h = self.sim.H[hid]
        return b / self.W0 * self._P(hid, m) / self.st.price[hid]

    def _terminal_weights(self) -> dict:
        if self.sim.terminal == "static" or not self.st.bench:
            return self.p.targets
        out = {}
        for aid, tw in self.p.targets.items():
            bt = {j: self._B(j, self.M) for j in tw}
            tot = sum(bt.values())
            out[aid] = {j: v / tot for j, v in bt.items()} if tot > 0 else dict(tw)
        return out

    def _classify(self):
        sim, st, p = self.sim, self.st, self.p
        self.cls = {}
        for hid in st.hold:
            aid = sim.acct[hid]
            w = sim.target_weights(st, aid).get(hid)
            u = sim.units(st, hid)
            if w is None:
                if u > EPS:
                    self.cls[hid] = "exit"
            else:
                V = sim.targets_value_estimate(st, aid)
                self.cls[hid] = "down" if (u > EPS and sim.value(st, hid) > w * V + 1e-9) else "up"

    def _tax_models(self):
        sim, st, p = self.sim, self.st, self.p
        tax_val = sum(sim.value(st, h) for h in st.hold if sim.wrap[h] == TAXABLE)
        gains = losses = st_gains = 0.0
        for h in st.hold:
            if sim.wrap[h] == TAXABLE:
                for l in st.hold[h].lots:
                    g = l.units * st.price[h] - l.basis
                    gains += max(g, 0.0)
                    losses += max(-g, 0.0)
                    if not is_long_term(l.acquired, self.D[0]):
                        st_gains += abs(g)
        ann_gain = sum(
            max(0.0, sim.value(st, h) - sum(l.basis for l in st.hold[h].lots))
            for h in st.hold
            if sim.wrap[h] == ANN_NQ
        )
        ira_val = sum(sim.value(st, h) for h in st.hold if sim.wrap[h] in ORDINARY_ON_EXIT)
        grow = (1.10) ** max(self.t[-1], 0.25)
        any_ord_transfer = any(TRANSFER_KINDS[t.kind]["ordinary"] for t in p.transfers)
        ira_up = (
            ira_val * grow * 1.2 if (any_ord_transfer or (p.terminal_liquidation and ira_val > 0)) else 0.0
        )
        nii_up = 1.5 * (st_gains + ann_gain) * grow + (0.25 * tax_val if p.terminal_liquidation else 0.0)
        pref_up = (1.5 * gains + 0.5 * tax_val) * grow
        # Artificial, unreachable losses can distort every positive-gain slope through
        # cross-netting. Only sample the negative region when a loss is plausible.
        has_downside = any(
            sim.wrap[h] == TAXABLE
            and (
                sim.H[h].spread
                or getattr(sim.H[h], "buy_cost", 0)
                or sim.H[h].exit_schedule
                or any(self._P(h, m + 1) < self._P(h, m) for m in range(self.M))
            )
            for h in self.cls
        )
        low = -(1.2 * losses + (0.1 * tax_val if has_downside else 0.0))
        ranges = {
            "x_ira": (0.0, ira_up),
            "x_nii": (low if tax_val > 0 else 0.0, nii_up),
            "x_pref": (low if tax_val > 0 else 0.0, pref_up),
        }
        self.tax_sur = {}
        for y in self.years:
            base = st.ytd if y == st.year else TaxItems()
            carry = st.carry_in if y == st.year else 0.0
            age = age_at(p.household.birth_date, self.D[-1] if y == self.D[-1].year else self.D[0])
            self.tax_sur[y] = build_surrogate(sim.tax, y, base, carry, age, ranges)

    def _free_move(self, hid) -> bool:
        t = self.p.transfer_from(self.sim.acct[hid])
        return t is not None and tax_free_move(t.kind)

    def _carried_basis_ratio(self, aid) -> float:
        """Basis per dollar bought in `aid` when it is fed by a tax-free move (1035): the source's basis / value."""
        sim, st = self.sim, self.st
        for t in self.p.transfers:
            if t.dst == aid and tax_free_move(t.kind):
                hs = [h for h in st.hold if sim.acct[h] == t.src]
                v = sum(sim.value(st, h) for h in hs)
                b = sum(l.basis for h in hs for l in st.hold[h].lots)
                if v > EPS:
                    return b / v
        return 1.0

    # ------------------------------------------------------------------------------ program
    def _build(self):
        sim, st, p, M, W0 = self.sim, self.st, self.p, self.M, self.W0
        D, dt = self.D, self.dt
        cons = []
        self._L = np.tril(np.ones((M + 1, M + 1)))  # cumulative sum (cp.cumsum fails in some chains)
        q, a, e = {}, {}, {}
        lots = {hid: st.hold[hid].lots for hid in self.cls}
        holds = list(self.cls)
        # variables -------------------------------------------------------------
        for hid in holds:
            c = self.cls[hid]
            if lots[hid] and c in ("exit", "down", "up"):
                q[hid] = [cp.Variable(M + 1, nonneg=True) for _ in lots[hid]]
                if c == "up":  # only the last node may sell a holding going up
                    for v in q[hid]:
                        if M > 0:
                            cons.append(v[:M] == 0)
            if c in ("up", "down"):
                a[hid] = cp.Variable(M + 1, nonneg=True)
                if c == "down" and M > 0:
                    cons.append(a[hid][:M] == 0)
        u0 = {hid: [l.units / W0 for l in lots[hid]] for hid in holds}
        b0 = {hid: [l.basis / max(l.units, EPS) for l in lots[hid]] for hid in holds}  # basis per unit ($)
        P = {hid: np.array([self._P(hid, m) for m in range(M + 1)]) for hid in holds}
        H = sim.H
        # remaining units per lot after node m, and their non-negativity --------------------------------
        R = {}
        for hid in q:
            R[hid] = []
            for k, v in enumerate(q[hid]):
                cum = self._L @ v
                R[hid].append(u0[hid][k] - cum)
                cons.append(cum <= u0[hid][k])
        # gross, exit, net per node --------------------------------------------------------------------
        gross, exitc, net = {}, {}, {}
        for hid in q:
            h = H[hid]
            gross[hid] = sum(cp.multiply(P[hid], v) for v in q[hid])
            if sim.wrap[hid] in ANNUITIES and h.issue_date is not None and h.exit_schedule:
                ev = cp.Variable(M + 1, nonneg=True)
                e[hid] = ev
                rates = np.array([exit_rate(h.exit_schedule, h.issue_date, d) for d in D])
                cons.append(ev <= cp.multiply(rates, gross[hid]))
                cys = [completed_years(h.issue_date, d) for d in D]
                groups = {}
                for m in range(M):  # last node: full surrender, no free amount
                    groups.setdefault(cys[m], []).append(m)
                cons.append(ev[M] >= rates[M] * gross[hid][M])
                hs = st.hold[hid]
                for g, ms in groups.items():
                    m0 = ms[0]
                    if m0 == 0:
                        if hs.cy == g:
                            free = max(0.0, h.free_withdrawal_pct / 100 * hs.free_base - hs.free_used) / W0
                        else:
                            free = h.free_withdrawal_pct / 100 * sim.value(st, hid) / W0
                    else:
                        rem = sum(Rk[m0 - 1] for Rk in R[hid])
                        free = h.free_withdrawal_pct / 100 * P[hid][m0] * rem
                    r = rates[m0]
                    cons.append(sum(ev[m] for m in ms) >= r * (sum(gross[hid][m] for m in ms) - free))
                exitc[hid] = ev + h.spread * gross[hid]
            else:
                ex = 0
                for k, v in enumerate(q[hid]):
                    issue = h.issue_date
                    rates = np.array([exit_rate(h.exit_schedule, issue, d) for d in D])
                    ex = ex + cp.multiply(rates * P[hid], v)
                exitc[hid] = ex + h.spread * gross[hid]
            net[hid] = gross[hid] - exitc[hid]
        # account flows -----------------------------------------------------------------------------
        transfer = {}
        for t in p.transfers:
            transfer[t.src] = sum((net[h] for h in q if sim.acct[h] == t.src), cp.Constant(np.zeros(M + 1)))
        for aid in p.targets:
            inflow = sum((net[h] for h in q if sim.acct[h] == aid), cp.Constant(np.zeros(M + 1)))
            for t in p.transfers:
                if t.dst == aid:
                    inflow = inflow + transfer[t.src]
            spend = sum((a[h] for h in a if sim.acct[h] == aid), cp.Constant(np.zeros(M + 1)))
            cons.append(spend == inflow)
        # holdings' values after trades at node m (dollars / W0) -------------------------------------------
        V = {}
        for hid in holds:
            h = H[hid]
            v = 0
            if hid in q:
                v = v + sum(cp.multiply(P[hid], Rk) for Rk in R[hid])
            else:
                v = v + P[hid] * sum(u0[hid])
            if hid in a:
                # dollars bought at r (net of spread) grow with the asset to m: cumulative sum of a_r / P_r
                units_bought = self._L @ cp.multiply((1 - h.spread) / P[hid], a[hid])
                v = v + cp.multiply(P[hid], units_bought)
            V[hid] = v
        # tax items per year --------------------------------------------------------------------------
        X = {y: {d: 0 for d in DIMS} for y in self.years}
        early = {y: 0 for y in self.years}
        Xn = [{d: 0 for d in DIMS} for _ in range(M + 1)]  # the same items per node
        early_n = [0] * (M + 1)
        yr = [d.year for d in D]
        young = [age_at(p.household.birth_date, d) < 59.5 for d in D]
        for hid in q:
            h, w = H[hid], sim.wrap[hid]
            if w == TAXABLE:
                for k, v in enumerate(q[hid]):
                    lot = lots[hid][k]
                    rates = np.array([exit_rate(h.exit_schedule, h.issue_date, d) for d in D])
                    gpu = P[hid] * (1 - h.spread - rates) - b0[hid][k]  # gain per unit sold
                    for m in range(M + 1):
                        key = "x_pref" if is_long_term(lot.acquired, D[m]) else "x_nii"
                        X[yr[m]][key] = X[yr[m]][key] + gpu[m] * v[m]
                        Xn[m][key] = Xn[m][key] + gpu[m] * v[m]
            elif w == ANN_NQ and not self._free_move(hid):  # a 1035 exchange realizes nothing
                for m in range(M + 1):
                    ordm = sum((P[hid][m] - b0[hid][k]) * v[m] for k, v in enumerate(q[hid])) - (
                        exitc[hid][m]
                    )
                    X[yr[m]]["x_nii"] = X[yr[m]]["x_nii"] + ordm
                    Xn[m]["x_nii"] = Xn[m]["x_nii"] + ordm
        for t in p.transfers:
            kind = TRANSFER_KINDS[t.kind]
            for m in range(M + 1):
                if kind["ordinary"]:
                    X[yr[m]]["x_ira"] = X[yr[m]]["x_ira"] + transfer[t.src][m]
                    Xn[m]["x_ira"] = Xn[m]["x_ira"] + transfer[t.src][m]
                if kind["early_penalty"] and young[m]:
                    early[yr[m]] = early[yr[m]] + transfer[t.src][m]
                    early_n[m] = early_n[m] + transfer[t.src][m]
        # dividends of each period (taxable), booked in the year the period ends
        fees_at = [0] * (M + 1)
        for m in range(M):
            for hid in holds:
                h = H[hid]
                grow = P[hid][m + 1] / P[hid][m]
                vend = V[hid][m] * grow
                fees_at[m + 1] = fees_at[m + 1] + h.advisory_fee * dt[m] * vend
                if h.dividend_yield > 0 and sim.wrap[hid] == TAXABLE:
                    X[yr[m + 1]]["x_pref"] = X[yr[m + 1]]["x_pref"] + h.dividend_yield * dt[m] * vend
                    Xn[m + 1]["x_pref"] = Xn[m + 1]["x_pref"] + h.dividend_yield * dt[m] * vend
        # terminal liquidation at node M ----------------------------------------------------------------
        liq = 0
        yM = yr[M]
        pretax = self.objective in ("pretax", "after_tax")  # no hypothetical liquidation at T
        for hid in (holds if p.terminal_liquidation and not pretax else []):
            h, w = H[hid], sim.wrap[hid]
            rateM = exit_rate(h.exit_schedule, h.issue_date, D[M])
            if hid in q:
                for k, Rk in enumerate(R[hid]):
                    lot = lots[hid][k]
                    r_l = exit_rate(
                        h.exit_schedule, h.issue_date or (lot.acquired if w in ANNUITIES else None), D[M]
                    )
                    pr = (1 - h.spread - r_l) * P[hid][M] * Rk[M]
                    liq = liq + pr
                    if w == TAXABLE:
                        key = "x_pref" if is_long_term(lot.acquired, D[M]) else "x_nii"
                        X[yM][key] = X[yM][key] + pr - b0[hid][k] * Rk[M]
                    elif w == ANN_NQ:
                        X[yM]["x_nii"] = X[yM]["x_nii"] + pr - b0[hid][k] * Rk[M]
                    elif w in ORDINARY_ON_EXIT:
                        X[yM]["x_ira"] = X[yM]["x_ira"] + pr
                        if young[M]:
                            early[yM] = early[yM] + pr
            elif sum(u0[hid]) > 0:
                pr = (1 - h.spread - rateM) * P[hid][M] * sum(u0[hid])
                liq = liq + pr
                bas = sum(l.basis for l in lots[hid]) / W0
                if w == TAXABLE:
                    X[yM]["x_pref"] = X[yM]["x_pref"] + pr - bas
                elif w == ANN_NQ:
                    X[yM]["x_nii"] = X[yM]["x_nii"] + pr - bas
                elif w in ORDINARY_ON_EXIT:
                    X[yM]["x_ira"] = X[yM]["x_ira"] + pr
            if hid in a:
                for r in range(M + 1):
                    clock = (h.issue_date or D[r]) if w in ANNUITIES else h.issue_date
                    r_t = exit_rate(h.exit_schedule, clock, D[M])
                    f = (1 - h.spread) * P[hid][M] / P[hid][r] * (1 - h.spread - r_t)
                    pr = f * a[hid][r]
                    liq = liq + pr
                    if w == TAXABLE:
                        key = "x_pref" if is_long_term(D[r], D[M]) else "x_nii"
                        X[yM][key] = X[yM][key] + pr - a[hid][r]
                    elif w == ANN_NQ:
                        X[yM]["x_nii"] = (
                            X[yM]["x_nii"] + pr - self._carried_basis_ratio(sim.acct[hid]) * a[hid][r]
                        )
                    elif w in ORDINARY_ON_EXIT:
                        X[yM]["x_ira"] = X[yM]["x_ira"] + pr
                        if young[M]:
                            early[yM] = early[yM] + pr
        if not p.terminal_liquidation or pretax:
            liq = sum(V[h][M] for h in holds)
        # pro-rata buys of the missing target pieces (no cherry-picking high-return sleeves while waiting) ------
        if self.objective == "after_tax":
            tws = self._terminal_weights()
            for aid, tw in tws.items():
                srcs = {aid} | {t.src for t in p.transfers if t.dst == aid}
                legacy = {H[h].asset for h in self.cls if self.cls[h] == "exit" and sim.acct[h] in srcs}
                free = [
                    j
                    for j in tw
                    if j in a and self.cls.get(j) == "up" and H[j].asset not in legacy and tw[j] > 0
                ]
                if M > 0:  # the last node is the exact terminal alignment
                    for j, k in zip(free, free[1:]):
                        cons.append(a[j][:M] * tw[k] == a[k][:M] * tw[j])
        # terminal rule x_T = b ---------------------------------------------------------------------------
        for hid in q:
            if self.cls[hid] == "exit":
                for Rk in R[hid]:
                    cons.append(Rk[M] == 0)
        for aid, tw in self._terminal_weights().items():
            tot = sum(V[j][M] for j in tw if j in V)
            for j, wj in tw.items():
                if j in V:
                    cons.append(V[j][M] == wj * tot)
        # tax per year: epigraph of the max-affine surrogate ---------------------------------------------
        taxv = {y: cp.Variable() for y in self.years}
        for y in self.years:
            s = self.tax_sur[y]
            C = np.array([c for c, _ in s.planes]) / W0
            if s.dims:
                xv = cp.Variable(len(s.dims))  # the year's tax items (scaled), one var each
                for i, d in enumerate(s.dims):
                    cons.append(xv[i] == X[y][d])
                G = np.vstack([g for _, g in s.planes])  # planes x dims, $ of tax per $ of item
                cons.append(taxv[y] >= C + G @ xv)
            else:
                cons.append(taxv[y] >= C.max())
        pen = {y: 0.10 * early[y] for y in self.years}
        # cash ---------------------------------------------------------------------------------------------
        rc = self.mk.arith[self.mk.idx(p.cash_asset)]
        gc = lambda m: (1 + rc) ** (self.t[M] - self.t[m])
        last_node = {y: max(m for m in range(M + 1) if yr[m] == y) for y in self.years}
        cash_M = st.cash / W0 * gc(0)
        for m in range(1, M + 1):
            cash_M = cash_M - fees_at[m] * gc(m)
        # This relaxation reinvests gross proceeds. Approximate tax as externally paid once.
        # the bucket is carried at the cash rate to T and subtracted from the after-tax liquidation value there
        tax_bucket_M = st.ledger.get("tax_fv", 0.0) / W0 * gc(0)
        for y in self.years:
            paid = st.tax_paid_ytd / W0 if y == st.year else 0.0
            tax_bucket_M = tax_bucket_M + (taxv[y] + pen[y] - paid) * gc(last_node[y])
        A = self.tax_weight if pretax else 1.0
        if self.objective == "after_tax":
            # V_T - lam * (nominal tax paid in the window's years) - payment lumpiness, all / W0
            tax_nom = 0
            for y in self.years:
                paid = st.tax_paid_ytd / W0 if y == st.year else 0.0
                tax_nom = tax_nom + taxv[y] + pen[y] - paid
            wt = liq + cash_M - self.tax_weight * tax_nom - self._lumpiness(Xn, early_n)
        else:
            wt = liq + cash_M - A * tax_bucket_M
        # risk ------------------------------------------------------------------------------------------
        hids = holds
        Sig_a = self.mk.cov()
        Mmap = np.zeros((len(hids), len(self.mk.names)))
        for i, hid in enumerate(hids):
            Mmap[i, self.mk.idx(H[hid].asset)] = 1.0
        Sig = Mmap @ Sig_a @ Mmap.T
        Sig = 0.5 * (Sig + Sig.T) + 1e-12 * np.eye(len(hids))
        risk = 0
        for m in range(M):
            vm = cp.hstack(
                [
                    (
                        cp.reshape(V[hid][m], (1,), order="C")
                        if isinstance(V[hid], cp.Expression)
                        else cp.Constant(np.atleast_1d(V[hid][m]))
                    )
                    for hid in hids
                ]
            )
            if self.objective in ("shortfall", "after_tax"):  # tracking-error risk vs the drifted target
                vm = vm - np.array([self._B(hid, m) for hid in hids])
            risk = risk + dt[m] * cp.quad_form(vm, cp.psd_wrap(Sig))
        risk_pen = 0.5 * self.gamma * risk
        cons += getattr(self, "_lump_cons", [])
        self._lump_cons = []
        obj = cp.Maximize(wt - risk_pen)
        self._vars = dict(q=q, a=a, X=X, taxv=taxv, wt=wt, risk=risk_pen, R=R)
        return cp.Problem(obj, cons)

    def _marginal_rates(self, x_by_year=None) -> dict:
        """{year: {dim: marginal tax rate}} from the active plane of the tax surrogate at the plan point (or at
        zero extra items before the first solve)."""
        out = {}
        for y in self.years:
            s = self.tax_sur[y]
            x = np.array([(x_by_year or {}).get(y, {}).get(d, 0.0) for d in s.dims]) if s.dims else None
            if not s.dims:
                out[y] = {}
                continue
            vals = [c + float(np.dot(g, x)) for c, g in s.planes]
            g = s.planes[int(np.argmax(vals))][1]
            out[y] = {d: float(min(max(gi, 0.0), 0.6)) for d, gi in zip(s.dims, g)}
        return out

    def _lumpiness(self, Xn, early_n):
        """max_q beta_q (pay_q - total/Q) over the window's IRS due dates (all / W0), as an
        epigraph variable z >= beta_q (pay_q - mean), z >= 0 (beta_q from sim.lump_weights, else BETA). A node's tax is approximated by its items times the year's marginal
        rates (linear, so the term is convex); payments already made earlier in the window (MPC) enter as
        constants. The exact simulator scores the true payments."""
        from .objective import BETA, due_date, due_dates

        if self._rates is None:
            self._rates = self._marginal_rates()
        W0, D = self.W0, self.D
        qs = due_dates(self.sim.nodes[0], self.sim.nodes[-1])
        idx = {q: i for i, q in enumerate(qs)}
        pay = [0 for _ in qs]
        for d, x in self.st.tax_payments:
            pay[idx[due_date(d)]] = pay[idx[due_date(d)]] + x / W0
        for m in range(len(D)):
            r = self._rates.get(D[m].year, {})
            tm = sum(r.get(d, 0.0) * Xn[m][d] for d in DIMS if r.get(d, 0.0) > 0) + 0.10 * early_n[m]
            q = idx[due_date(D[m])]
            pay[q] = pay[q] + tm
        vec = cp.hstack(
            [
                (
                    cp.reshape(p, (1,), order="C")
                    if isinstance(p, cp.Expression)
                    else cp.Constant(np.atleast_1d(float(p)))
                )
                for p in pay
            ]
        )
        lw = getattr(self.sim, "lump_weights", None)
        beta = np.array([lw.get(q, 0.0) if lw is not None else BETA for q in qs])
        z = cp.Variable(nonneg=True)
        self._lump_cons = [z >= cp.multiply(beta, vec - cp.sum(vec) / len(qs))]
        return z

    def solve(self) -> Plan:
        notes = []
        it = 0
        prob = None
        for it in range(1, self.kelley_iters + 1):
            prob = self._build()
            try:
                prob.solve(solver=cp.CLARABEL)
            except Exception as ex:  # noqa
                notes.append(f"CLARABEL failed ({type(ex).__name__}); retrying with SCS")
                prob.solve(solver=cp.SCS, max_iters=20000)
            if prob.status not in ("optimal", "optimal_inaccurate"):
                break
            if self.objective == "after_tax":
                self._rates = self._marginal_rates(
                    {
                        y: {d: float(_val(self._vars["X"][y][d])) * self.W0 for d in self.tax_sur[y].dims}
                        for y in self.years
                    }
                )
            worst = 0.0
            for y in self.years:
                s = self.tax_sur[y]
                x = {d: float(_val(self._vars["X"][y][d])) * self.W0 for d in s.dims}
                gap = abs(s.true_tax(x) - s.value(x))
                worst = max(worst, gap)
                if gap > self.kelley_tol and it < self.kelley_iters:
                    s.add_cut(x, self.kelley_tol)
            if worst <= self.kelley_tol:
                break
        if prob.status not in ("optimal", "optimal_inaccurate"):
            return Plan(
                prob.status,
                float("nan"),
                float("nan"),
                float("nan"),
                self.D,
                [],
                [],
                [],
                {},
                {},
                it,
                sum(s.probes for s in self.tax_sur.values()),
                notes + [f"solver status {prob.status}"],
            )
        notes.append(f"Final maximum sampled tax-fit error at QP solution: ${worst:.4f}")
        if worst > self.kelley_tol:
            notes.append("Tax fit above tolerance. Treat plan as a proposal only.")
        return self._extract(prob, it, notes)

    def _extract(self, prob, it, notes) -> Plan:
        W0, M = self.W0, self.M
        q, a = self._vars["q"], self._vars["a"]
        sells, buys, pre = [], [], []
        for m in range(M + 1):
            sm, pm = {}, {}
            for hid, vs in q.items():
                u = sum(max(0.0, float(v.value[m])) for v in vs) * W0
                if m == 0:
                    before = sum(l.units for l in self.st.hold[hid].lots)
                else:
                    before = sum(max(0.0, float(Rk.value[m - 1])) for Rk in self._vars["R"][hid]) * W0
                pm[hid] = before
                if u > 1e-6 * W0:
                    sm[hid] = u
            bm = {}
            for hid, v in a.items():
                dol = max(0.0, float(v.value[m])) * W0
                if dol > 1e-6 * W0:
                    bm.setdefault(self.sim.acct[hid], {})[hid] = dol
            sells.append(sm)
            buys.append(bm)
            pre.append(pm)
        lot_sells = {
            hid: [
                (l.lot_id, [max(0.0, float(x)) * W0 for x in v.value])
                for l, v in zip(self.st.hold[hid].lots, vs)
            ]
            for hid, vs in q.items()
        }
        taxes = {y: float(v.value) * W0 for y, v in self._vars["taxv"].items()}
        xs = {y: {d: float(_val(self._vars["X"][y][d])) * W0 for d in DIMS} for y in self.years}
        return Plan(
            prob.status,
            float(prob.value) * W0,
            float(_val(self._vars["wt"])) * W0,
            float(_val(self._vars["risk"])) * W0,
            self.D,
            sells,
            buys,
            pre,
            taxes,
            xs,
            it,
            sum(s.probes for s in self.tax_sur.values()),
            notes,
            lot_sells,
        )


def _val(x):
    if isinstance(x, (int, float)):
        return x
    v = x.value
    return float(np.asarray(v).reshape(-1)[0]) if v is not None else 0.0
