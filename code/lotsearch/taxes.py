"""Interface for a household's tax, and the cutting-plane approximation used by the continuous plan."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TaxItems:
    ira_ord: float = 0.0  # conversions, IRA / qualified annuity distributions (ordinary, not NII)
    nii_ord: float = 0.0  # short-term gains, non-qualified annuity gains (ordinary, NII)
    st_gain: float = 0.0  # kept apart from nii_ord for engines that net ST / LT (losses)
    lt_gain: float = 0.0
    qdiv: float = 0.0
    early: float = 0.0  # base of the 10% additional tax on early distributions

    def plus(self, **kw) -> "TaxItems":
        d = dict(vars(self))
        for k, v in kw.items():
            d[k] = d[k] + v
        return TaxItems(**d)

    def add(self, o: "TaxItems") -> "TaxItems":
        return TaxItems(**{k: getattr(self, k) + getattr(o, k) for k in vars(self)})


@dataclass
class TaxOut:
    total: float
    carry_out: float = 0.0
    detail: dict = field(default_factory=dict)


class TaxModel:
    name = "abstract"

    def year_tax(self, year: int, items: TaxItems, carry_in: float = 0.0, age: float = 99.0) -> TaxOut:
        raise NotImplementedError


class CachedTax(TaxModel):
    """Cache exact calls by default. A positive quantum explicitly opts into rounding amounts.
    Rounding can cross a tax cliff, so never rely on a marginal-rate error bound."""

    def __init__(self, model: TaxModel, quantum: float = 0.0):
        self.model, self.quantum = model, quantum
        self.name = f"{getattr(model, 'name', type(model).__name__)}+cache{quantum}"
        self.cache, self.calls, self.hits = {}, 0, 0

    def _r(self, x):
        return round(x / self.quantum) * self.quantum if self.quantum > 0 else x

    def year_tax(self, year, items, carry_in=0.0, age=99.0):
        q = TaxItems(**{k: self._r(v) for k, v in vars(items).items()})
        a = age
        key = (year, self._r(carry_in), a) + tuple(vars(q).values())
        out = self.cache.get(key)
        if out is None:
            self.calls += 1
            out = self.model.year_tax(year, q, self._r(carry_in), a)
            self.cache[key] = out
        else:
            self.hits += 1
        return out


# ------------------------------------------------------------------------------------------- surrogate
DIMS = ("x_ira", "x_nii", "x_pref")


def items_from_x(base: TaxItems, x: dict) -> TaxItems:
    """Map surrogate coordinates to engine items on top of `base`. x_nii is booked as a short-term gain (NII,
    ordinary rate); x_pref as a long-term gain (losses allowed: the engine nets them)."""
    return base.plus(
        ira_ord=x.get("x_ira", 0.0),
        nii_ord=x.get("x_nii", 0.0),
        st_gain=x.get("x_nii", 0.0),
        lt_gain=x.get("x_pref", 0.0),
    )


@dataclass
class TaxSurrogate:
    """Convex proxy. Each plane is constrained at calibration knots only."""

    year: int
    dims: tuple  # active dims (subset of DIMS)
    planes: list  # [(c, np.array g)]
    base: TaxItems
    carry_in: float
    age: float
    model: TaxModel
    probes: int = 0
    knots: dict = field(default_factory=dict)

    def true_tax(self, x: dict) -> float:
        self.probes += 1
        return self.model.year_tax(self.year, items_from_x(self.base, x), self.carry_in, self.age).total

    def value(self, x: dict) -> float:
        v = np.array([x.get(d, 0.0) for d in self.dims])
        return max(c + float(g @ v) for c, g in self.planes)

    def _sample(self, x: dict, h: float = 1.0):
        """Add a local slope. A small increment avoids averaging over distant brackets."""
        key = tuple(float(x.get(d, 0)) for d in self.dims)
        if key not in self.knots:
            f = self.true_tax(x)
            slope = np.array([(self.true_tax({**x, d: z + h}) - f) / h for d, z in zip(self.dims, key)])
            self.knots[key] = f
            self.planes.append((f - float(slope @ key), slope))
        return self.knots[key]

    def _calibrate(self):
        """At fixed slope g the largest feasible intercept is min_i(f_i - g @ x_i).

        Preserve all earlier observations. An inconsistent local derivative may produce
        a slack plane, but cannot undo the constraints from prior refinements.
        """
        points = np.array(list(self.knots))
        taxes = np.array(list(self.knots.values()))
        self.planes = [(float(np.min(taxes - points @ g)), g) for _, g in self.planes]

    def add_cut(self, x: dict, tol: float = 25.0) -> float:
        """Retain x as a calibration knot. Return the absolute error before updating.
        The solver applies tol to decide whether to call this method.
        """
        old = self.value(x) if self.planes else -float("inf")
        f = self._sample(x)
        self._calibrate()
        return abs(f - old)


def _axis(upper: float, lower: float = 0.0) -> list:
    pts = {0.0}
    for a in (5e3, 2e4, 5e4, 1e5, 2e5, 4e5, 8e5):
        if a < upper:
            pts.add(a)
    pts.add(upper)
    if lower < 0:
        pts |= {lower, lower / 3}
    return sorted(pts)


def build_surrogate(
    model: TaxModel, year: int, base: TaxItems, carry_in: float, age: float, ranges: dict
) -> TaxSurrogate:
    """ranges: dim -> (lower, upper) of plausible extra amounts; dims with upper <= 0 and lower >= 0 are off."""
    dims = tuple(d for d in DIMS if d in ranges and (ranges[d][1] > 0 or ranges[d][0] < 0))
    s = TaxSurrogate(year, dims, [], base, carry_in, age, model)
    if not dims:
        c = s.true_tax({})
        s.planes = [(c, np.zeros(0))]
        return s
    axes = [_axis(ranges[d][1], ranges[d][0]) for d in dims]
    if len(dims) == 3:  # keep 3-D grids small
        axes = [
            a[:: max(1, len(a) // 5)] + ([a[-1]] if a[-1] not in a[:: max(1, len(a) // 5)] else [])
            for a in axes
        ]
    for pt in itertools.product(*axes):
        s._sample(dict(zip(dims, pt)))
    s._calibrate()
    return s
