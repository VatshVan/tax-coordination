"""Problem records for moving a current portfolio to a target portfolio.

Conventions: US dollars, nominal; rates as decimals; datetime.date.
Every holding starts at price 1.0 per unit on the problem start date, so units == dollars at t0.

Wrappers
  taxable          lot-level capital gains (ST <= 365 days, LT after)
  traditional_ira  no tax inside; leaving the wrapper (conversion / cash-out / liquidation) is ordinary income
  roth_ira         no tax
  annuity_nq       non-qualified annuity: gain taxed as ordinary on withdrawal; surrender schedule + free corridor
  annuity_q        annuity inside an IRA: no tax inside; liquidation is ordinary income
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

TAXABLE, TRAD, ROTH, ANN_NQ, ANN_Q = "taxable", "traditional_ira", "roth_ira", "annuity_nq", "annuity_q"
WRAPPERS = {TAXABLE, TRAD, ROTH, ANN_NQ, ANN_Q}
ORDINARY_ON_EXIT = {TRAD, ANN_Q}  # whole value is ordinary income when it leaves the wrapper
ANNUITIES = {ANN_NQ, ANN_Q}

# transfer kinds between accounts and their tax treatment
TRANSFER_KINDS = {
    "roth_conversion": {"ordinary": True, "early_penalty": False, "realizes": False},
    "cash_out": {"ordinary": True, "early_penalty": True, "realizes": False},
    "exchange_1035": {"ordinary": False, "early_penalty": False, "realizes": False},
    "rollover": {"ordinary": False, "early_penalty": False, "realizes": False},
    # non-qualified annuity surrendered into a taxable account: the sale itself is taxed (gain as ordinary income,
    # 10% additional tax under 59.5, IRC 72(q)); the move of the net cash is not a taxable event
    "surrender": {"ordinary": False, "early_penalty": False, "realizes": True},
}


def tax_free_move(kind: str) -> bool:
    """1035 exchange / rollover: nothing is realized and the basis is carried to the destination."""
    k = TRANSFER_KINDS[kind]
    return not k["ordinary"] and not k["realizes"]


@dataclass
class Lot:
    acquired: date
    units: float
    basis: float  # total cost basis of the lot, dollars
    lot_id: str | None = None  # stable within a holding; generated at initialization if absent


@dataclass
class Holding:
    hid: str
    account: str
    asset: str  # market asset key (a CMA 2027 asset name, or a custom key)
    value: float = 0.0  # market value at the problem start (0 for a holding only bought for the target)
    lots: list = field(
        default_factory=list
    )  # [Lot]; if empty and value > 0: one lot, basis = value, acquired = start
    advisory_fee: float = (
        0.0  # annual rate, billed at every rebalancing node, in arrears, from household cash
    )
    spread: float = 0.0  # one-way trading cost as a fraction of the trade
    exit_schedule: list = field(default_factory=list)  # [(completed_years_since_issue, pct)], pct in percent
    issue_date: date | None = None  # contract / purchase date the exit schedule counts from
    free_withdrawal_pct: float = (
        0.0  # annuity: % of the contract-year-start value withdrawable without charge
    )
    dividend_yield: float = 0.0  # taxable accounts: qualified dividends per year (reinvested, taxed)
    label: str = ""
    ticker: str = ""  # fund / ETF ticker; same ticker as a target holding in the same account = overlap


@dataclass
class Account:
    aid: str
    wrapper: str


@dataclass
class Transfer:
    src: str  # account that has no target targets; everything it sells moves to dst
    dst: str
    kind: str  # roth_conversion | cash_out | exchange_1035 | rollover


@dataclass
class Household:
    filing_status: str = "single"  # single | mfj | mfs | hoh
    state: str = "IL"
    wages: float = 0.0  # other ordinary income that sets the bracket (wages, pension, ...)
    birth_date: date = date(1976, 1, 1)
    gamma: float = 3.0  # mean-variance risk aversion (relative, on wealth)


@dataclass
class Problem:
    start: date
    end: date  # end of the transition window T: x_T = b holds here
    accounts: dict  # aid -> Account
    holdings: list  # [Holding]: current holdings and target-only holdings (value 0)
    targets: dict  # aid -> {hid: weight within the account}, weights sum to 1
    transfers: list = field(default_factory=list)  # [Transfer]
    household: Household = field(default_factory=Household)
    cash: float = 0.0  # household cash that pays taxes and fees (may go negative = outside money)
    cash_asset: str = "U.S. Cash"
    terminal_liquidation: bool = (
        True  # score = after-tax liquidation value at T (net of taxes and every cost)
    )
    label: str = ""

    def holding(self, hid: str) -> Holding:
        for h in self.holdings:
            if h.hid == hid:
                return h
        raise KeyError(hid)

    def validate(self) -> None:
        ids = [h.hid for h in self.holdings]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate holding ids")
        for a in self.accounts.values():
            if a.wrapper not in WRAPPERS:
                raise ValueError(f"{a.aid}: unknown wrapper {a.wrapper}")
        for h in self.holdings:
            if h.account not in self.accounts:
                raise ValueError(f"{h.hid}: unknown account {h.account}")
        for aid, tw in self.targets.items():
            if aid not in self.accounts:
                raise ValueError(f"targets for unknown account {aid}")
            s = sum(tw.values())
            if abs(s - 1.0) > 1e-6:
                raise ValueError(f"{aid}: target weights sum to {s}, not 1")
            for hid in tw:
                if self.holding(hid).account != aid:
                    raise ValueError(f"target {hid} is not in account {aid}")
        srcs = {}
        for t in self.transfers:
            if t.kind not in TRANSFER_KINDS:
                raise ValueError(f"unknown transfer kind {t.kind}")
            if t.src in self.targets:
                raise ValueError(
                    f"transfer source {t.src} has target targets (not supported: partial account moves)"
                )
            if t.dst not in self.targets:
                raise ValueError(f"transfer destination {t.dst} has no target targets")
            if t.src in srcs:
                raise ValueError(f"account {t.src} has two outgoing transfers")
            srcs[t.src] = t
        for aid in self.accounts:
            has_value = any(h.value > 0 for h in self.holdings if h.account == aid)
            if has_value and aid not in self.targets and aid not in srcs:
                raise ValueError(f"account {aid} has holdings but neither target targets nor a transfer out")
        if self.end <= self.start:
            raise ValueError("end must be after start")

    def transfer_from(self, aid: str):
        return next((t for t in self.transfers if t.src == aid), None)


def merge_overlaps(problem: Problem) -> Problem:
    """a current holding with the same ticker as a target holding in the SAME account is the same security. Its
    lots move into the target holding (one position), so nothing is sold to buy it back: only the excess over the
    target is trimmed, by the target trim rules (the QP fallback during the window, the terminal rule at T), both with
    lowest-tax-per-dollar lot relief; the rest stays in kind. The target sleeve's fee and spread apply. Cross-account
    overlap does not count (no merge). Returns a new Problem; the input is not changed. Idempotent."""
    from copy import deepcopy

    p = deepcopy(problem)
    pi = {}
    for aid, tw in p.targets.items():
        for hid in tw:
            h = p.holding(hid)
            if h.ticker:
                pi[(aid, h.ticker.upper())] = h
    keep, merged = [], []
    for h in p.holdings:
        tgt = pi.get((h.account, h.ticker.upper())) if h.ticker else None
        if tgt is None or tgt is h or h.hid in p.targets.get(h.account, {}) or h.value <= 0:
            keep.append(h)
            continue
        lots = (
            [Lot(l.acquired, l.units, l.basis, l.lot_id) for l in h.lots]
            if h.lots
            else [Lot(p.start, h.value, h.value)]
        )
        tot = sum(l.units for l in lots)
        if abs(tot - h.value) > 1e-6 * max(1.0, h.value):  # lots given as fractions
            lots = [Lot(l.acquired, l.units / tot * h.value, l.basis, l.lot_id) for l in lots]
        if tgt.value > 0 and not tgt.lots:
            tgt.lots = [Lot(p.start, tgt.value, tgt.value)]
        tgt.lots = list(tgt.lots) + lots
        tgt.value += h.value
        merged.append(h.hid)
    p.holdings = keep
    if merged:
        p.label = (p.label + f" [overlap merged: {', '.join(merged)}]").strip()
    return p


# ---------------------------------------------------------------------------------------------- helpers
def years_between(a: date, b: date) -> float:
    return (b - a).days / 365.25


def completed_years(issue: date | None, d: date) -> int:
    if issue is None:
        return 10**6
    return int(max(0.0, years_between(issue, d)) + 1e-9)


def exit_rate(schedule: list, issue: date | None, d: date) -> float:
    """Exit / surrender / CDSC rate (decimal) at date d by completed years since issue.
    Row (y, pct) applies when completed years == y; beyond the last row the charge is 0; a gap uses the nearest
    lower row."""
    if not schedule:
        return 0.0
    rows = sorted(schedule)
    if issue is None:  # no clock: a flat exit charge (e.g. a fund's 1% exit clause)
        return rows[0][1] / 100.0
    y = completed_years(issue, d)
    if y > rows[-1][0]:
        return 0.0
    pct = 0.0
    for yy, p in rows:
        if yy <= y:
            pct = p
    return pct / 100.0


def age_at(birth: date, d: date) -> float:
    return years_between(birth, d)


def is_long_term(acquired: date, sold: date) -> bool:
    """Held more than one year: sold AFTER the anniversary of the purchase (IRS Pub. 550; a lot bought on Jan 15
    and sold on the next Jan 15 is short-term even in a leap year). Same rule as dynatax's lot ledger."""
    try:
        ann = acquired.replace(year=acquired.year + 1)
    except ValueError:  # Feb 29 -> Mar 1
        ann = date(acquired.year + 1, 3, 1)
    return sold > ann
