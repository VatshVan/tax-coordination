"""Wealth already includes funded tax and external tax FV. Lambda=1 adds no
extra preference. Other lambda values tilt candidate generation by (lambda-1)
times nominal interim tax. Risk uses actual net wealth. Payment concentration
is a preference, never a cash shortfall. Use only sampled paths in sample means.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

LAM = 1.0  # default
FRONTIER = (0.5, 1.0, 2.0, 3.0)
BETA = 0.2  # used when no weights are given


def due_date(d: date) -> date:
    """Nominal period bucket for an income event. No holiday or safe-harbor adjustment."""
    if d.month <= 3:
        return date(d.year, 4, 15)
    if d.month <= 5:
        return date(d.year, 6, 15)
    if d.month <= 8:
        return date(d.year, 9, 15)
    return date(d.year + 1, 1, 15)


def due_dates(t0: date, T: date) -> list:
    first, last = due_date(t0), due_date(T)
    out = []
    for y in range(first.year, last.year + 1):
        for m, dd in ((1, 15), (4, 15), (6, 15), (9, 15)):
            q = date(y, m, dd)
            if first <= q <= last:
                out.append(q)
    return out


def quarterly(payments: list, t0: date, T: date) -> dict:
    qs = due_dates(t0, T)
    out = {q: 0.0 for q in qs}
    for d, x in payments:
        q = due_date(d)
        out[q] = out.get(q, 0.0) + x
    return out


def peak_excess(payments: list, t0: date, T: date) -> float:
    """max_q (pay_q - total / Q), dollars (>= 0): the largest due-date payment above the even spread."""
    pq = quarterly(payments, t0, T)
    x = np.array(list(pq.values()))
    return float(max(0.0, (x - x.sum() / len(x)).max())) if len(x) else 0.0


def lump_weights(t0: date, T: date, rm: float, rp: float) -> dict:
    """{due date q: beta_q = 1 - ((1 + rm) / (1 + rp)) ^ n_q}, n_q = years from t0 to q (>= 0)."""
    return {
        q: max(0.0, 1.0 - ((1.0 + rm) / (1.0 + rp)) ** max(0.0, (q - t0).days / 365.25))
        for q in due_dates(t0, T)
    }


def lump_cost(payments: list, t0: date, T: date, weights: dict | None = None) -> float:
    """(B) in dollars for one run: max_q beta_q * (pay_q - total / Q), >= 0 (beta_q = BETA without weights)."""
    pq = quarterly(payments, t0, T)
    if not pq:
        return 0.0
    mean = sum(pq.values()) / len(pq)
    w = weights or {}
    return float(
        max(0.0, max(w.get(q, BETA if weights is None else 0.0) * (x - mean) for q, x in pq.items()))
    )


@dataclass
class Score:
    J: float  # the objective (sample estimate)
    J_raw: float  # same with plain sample means
    ev: float  # mean net wealth
    ev_raw: float
    tax: float  # E[Tax]
    risk_net: float  # (A) in dollars
    risk_lump: float  # (B) in dollars: E[max_q beta_q * excess payment on q]
    net_sd: float  # sd(net wealth - benchmark)
    te_sd: float  # sd(V_T - B_T)
    peak: float  # E[largest calendar-year tax] (reported only)
    v_p05: float
    bench: float
    fees: float
    spread: float
    v_expected_path: float | None
    tax_by_year: dict  # E[tax] per calendar year
    tax_by_due: dict  # E[tax] per IRS due date


def _var(x: np.ndarray) -> float:
    return float(x.var(ddof=1)) if len(x) > 1 else 0.0


def score_paths(res: list, gamma: float, W0: float, lam: float = LAM) -> Score:
    """Score the selected valuation convention in SimResult.score once."""
    v = np.array([r.score for r in res])
    b = np.array([r.bench_T for r in res])
    tax = np.array([r.ledger["tax"] for r in res])
    t0, T = res[0].tax_payments[0][0], res[0].tax_payments[-1][0]
    lw = getattr(res[0], "lump_w", None)
    lump = np.array([lump_cost(r.tax_payments, t0, T, lw) for r in res])
    ev_raw = ev_cv = float(v.mean())
    price = gamma / (2 * W0)
    risk_net = price * _var(v - b)
    risk_lump = float(lump.mean())
    rest = (lam - 1.0) * float(tax.mean()) + risk_net + risk_lump
    years = sorted({y for r in res for y in r.tax_by_year})
    tby = {y: float(np.mean([r.tax_by_year.get(y, 0.0) for r in res])) for y in years}
    qs = [quarterly(r.tax_payments, t0, T) for r in res]
    tbq = {q.isoformat(): float(np.mean([x.get(q, 0.0) for x in qs])) for q in qs[0]}
    return Score(
        ev_cv - rest,
        ev_raw - rest,
        ev_cv,
        ev_raw,
        float(tax.mean()),
        risk_net,
        risk_lump,
        _var(v - b) ** 0.5,
        _var(v - b) ** 0.5,
        float(np.mean([r.peak_tax for r in res])),
        float(np.percentile(v, 5)),
        float(b.mean()),
        float(np.mean([r.ledger["fees"] for r in res])),
        float(np.mean([r.ledger["spread"] + r.ledger["exit_charges"] for r in res])),
        None,
        tby,
        tbq,
    )


def path_value(res: list, gamma: float, W0: float, lam: float = LAM, cv: bool = True) -> float:
    s = score_paths(res, gamma, W0, lam)
    return s.J if cv else s.J_raw


def reserve_shortfall(payments, initial=0.0, inflows=()):
    """Largest cumulative external tax funding deficit, cash available on receipt.
    Inflows and payments are dated and nominal. Negative bills represent refunds.
    """
    flows = {}
    for d, amount in payments:
        flows[d] = flows.get(d, 0.0) + amount
    for d, amount in inflows:
        flows[d] = flows.get(d, 0.0) - amount
    peak, deficit = 0.0, -initial
    for d in sorted(flows):
        deficit += flows[d]
        peak = max(peak, deficit)
    return peak
