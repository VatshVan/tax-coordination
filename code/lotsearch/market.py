"""Return assumptions and lognormal paths, independent or balanced."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CMA:
    names: list
    arith: np.ndarray  # decimal per year
    compound: np.ndarray
    vol: np.ndarray
    corr: np.ndarray
    source: str = ""

    def idx(self, name: str) -> int:
        return self.names.index(name)

    def cov(self) -> np.ndarray:
        """Arithmetic annual covariance, made PSD."""
        return _nearest_psd(self.corr * np.outer(self.vol, self.vol))

    def expected_factor(self, name: str, years: float) -> float:
        return (1.0 + self.arith[self.idx(name)]) ** years

    # ------------------------------------------------------------------ lognormal scenarios on node dates
    def simulate(self, dates: list, n_paths: int, seed: int = 0, balanced: bool = False) -> list:
        """Correlated lognormal index paths on the given dates (index = 1 on dates[0]). Returns [PricePath].
        balanced: for CHOOSING a plan. Path j + ceil(n/2) mirrors the shocks of path j, then every asset is rescaled so
        its sample mean equals expected_path on every date. A few independent draws misstate relative returns by more
        than the tax savings at stake, and an optimizer trades on that error. Keep False for evaluation: balanced
        paths are not independent, so the usual standard error does not apply to them."""
        if balanced:
            return self._balanced(dates, n_paths, seed)
        cv = self.vol / (1.0 + self.arith)
        sig = np.sqrt(np.log1p(cv**2))
        # Lognormal moment matching: log drift = ln(1 + arith) - sig^2/2, so E[index_t] = (1 + arith)^t, the same as
        # expected_path.
        mu = np.log1p(self.arith)
        n = len(self.names)
        rho = np.eye(n)
        for i in range(n):
            for j in range(n):
                if i != j and sig[i] > 0 and sig[j] > 0:
                    rho[i, j] = np.log1p(self.corr[i, j] * cv[i] * cv[j]) / (sig[i] * sig[j])
        cov_log = _nearest_psd(rho * np.outer(sig, sig))
        L = np.linalg.cholesky(cov_log + 1e-14 * np.eye(n))
        rng = np.random.default_rng(seed)
        dts = np.array([(dates[k + 1] - dates[k]).days / 365.25 for k in range(len(dates) - 1)])
        out = []
        for _ in range(n_paths):
            z = rng.standard_normal((len(dts), n)) @ L.T
            logret = (mu - 0.5 * sig**2) * dts[:, None] + z * np.sqrt(dts)[:, None]
            idx = np.vstack([np.zeros(n), np.cumsum(logret, axis=0)])
            out.append(PricePath(list(dates), {nm: np.exp(idx[:, i]) for i, nm in enumerate(self.names)}))
        return out

    def _balanced(self, dates: list, n_paths: int, seed: int) -> list:
        if n_paths <= 0:
            return []
        half = self.simulate(dates, (n_paths + 1) // 2, seed)
        t = np.array([(d - dates[0]).days / 365.25 for d in dates])
        out = [{} for _ in range(n_paths)]
        for i, nm in enumerate(self.names):
            x = np.log(np.array([p.index[nm] for p in half]))
            drift = (np.log1p(self.arith[i]) - 0.5 * np.log1p((self.vol[i] / (1.0 + self.arith[i])) ** 2)) * t
            y = np.exp(np.vstack([x, 2.0 * drift - x])[:n_paths])
            y *= (1.0 + self.arith[i]) ** t / y.mean(axis=0)
            for j in range(n_paths):
                out[j][nm] = y[j]
        return [PricePath(list(dates), ix) for ix in out]

    def expected_path(self, dates: list) -> "PricePath":
        t = np.array([(d - dates[0]).days / 365.25 for d in dates])
        return PricePath(
            list(dates),
            {nm: (1.0 + self.arith[i]) ** t for i, nm in enumerate(self.names)},
            label="expected (CMA arithmetic)",
        )


@dataclass
class PricePath:
    """Total-return index per asset on the node dates (1.0 on the first date). One market scenario."""

    dates: list
    index: dict  # asset -> np.ndarray aligned with dates
    label: str = ""

    def at(self, asset: str, k: int) -> float:
        return float(self.index[asset][k])

    def sub(self, start_k: int) -> "PricePath":
        """The path from node start_k on, rebased to 1.0 there."""
        return PricePath(
            self.dates[start_k:], {a: v[start_k:] / v[start_k] for a, v in self.index.items()}, self.label
        )


def _nearest_psd(m: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    m = 0.5 * (m + m.T)
    w, v = np.linalg.eigh(m)
    return (v * np.maximum(w, eps)) @ v.T
