"""Seasonal baseline: what a chokepoint normally carries, given data up to an origin day.

Model, on log1p of the daily value, fitted on the `train_days` before the origin:

    z_t = intercept + annual Fourier terms + day of week + Lunar New Year window + trend

The forecast keeps the seasonal pattern, freezes the trend at the origin (no growth is
extrapolated), and sets the level with the median residual of the last `level_days` usable
days. Outliers are trimmed once (4 robust sigmas); Duan's smearing factor corrects the bias of
going back from logs. Small, explainable, fast enough to refit thousands of times in a backtest.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Settings

# Lunar New Year, first day. Container flows from East Asia dip around it.
CNY_DATES = pd.to_datetime([
    "2018-02-16", "2019-02-05", "2020-01-25", "2021-02-12", "2022-02-01", "2023-01-22",
    "2024-02-10", "2025-01-29", "2026-02-17", "2027-02-06", "2028-01-26",
])
CNY_WINDOWS = ((-14, -1), (0, 6), (7, 20))
_EPOCH = pd.Timestamp("2000-01-01")


def days_from_cny(dates: pd.DatetimeIndex) -> np.ndarray:
    """Signed days to the nearest Lunar New Year (negative before it)."""
    diff = (dates.values[:, None] - CNY_DATES.values[None, :]).astype("timedelta64[D]").astype(int)
    return diff[np.arange(len(dates)), np.abs(diff).argmin(axis=1)]


def design_matrix(dates: pd.DatetimeIndex, fourier_order: int) -> np.ndarray:
    years = np.asarray((dates - _EPOCH).days, dtype=float) / 365.25
    cols = [np.ones(len(dates))]
    for k in range(1, fourier_order + 1):
        cols += [np.sin(2 * np.pi * k * years), np.cos(2 * np.pi * k * years)]
    dow = np.asarray(dates.day_of_week)
    cols += [(dow == d).astype(float) for d in range(1, 7)]
    cny = days_from_cny(dates)
    cols += [((cny >= lo) & (cny <= hi)).astype(float) for lo, hi in CNY_WINDOWS]
    return np.column_stack(cols)


@dataclass
class Fit:
    beta: np.ndarray  # seasonal coefficients (design matrix columns)
    trend: float  # coefficient on time in years
    level: float  # median residual of the last level_days usable days
    smear: float  # Duan's smearing factor
    n_train: int


@dataclass
class SeriesModel:
    """One daily series (a chokepoint and a metric) on a complete calendar."""

    portid: str
    portname: str
    metric: str
    dates: pd.DatetimeIndex
    y: np.ndarray  # NaN when missing
    settings: Settings = field(default_factory=Settings)

    def __post_init__(self) -> None:
        self.y = np.asarray(self.y, dtype=float)
        self.valid = ~np.isnan(self.y)
        self.z = np.log1p(np.where(self.valid, np.clip(self.y, 0, None), 0.0))
        self.X = design_matrix(self.dates, self.settings.fourier_order)
        self.years = np.asarray((self.dates - _EPOCH).days, dtype=float) / 365.25
        self._fits: dict[tuple[int, int], Fit | None] = {}
        self._paths: OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray, int] | None] = OrderedDict()

    def __len__(self) -> int:
        return len(self.y)

    def with_values(self, y: np.ndarray) -> SeriesModel:
        """Same calendar, different values (used to inject synthetic shocks)."""
        return SeriesModel(self.portid, self.portname, self.metric, self.dates, y, self.settings)

    # ------------------------------------------------------------------ fitting
    def fit(self, origin: int, excluded: np.ndarray) -> Fit | None:
        """Fit on usable days in (origin - train_days, origin]. Cached per origin."""
        key = (origin, int(excluded[: origin + 1].sum()))
        if key not in self._fits:
            self._fits[key] = self._fit(origin, excluded)
        return self._fits[key]

    def _fit(self, origin: int, excluded: np.ndarray) -> Fit | None:
        s = self.settings
        lo = max(0, origin - s.train_days + 1)
        idx = np.arange(lo, origin + 1)
        idx = idx[self.valid[idx] & ~excluded[idx]]
        if len(idx) < s.min_train_days:
            return None
        A = np.column_stack([self.X[idx], self.years[idx]])
        z = self.z[idx]
        coef = np.linalg.lstsq(A, z, rcond=None)[0]
        resid = z - A @ coef
        mad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        if mad > 0:
            keep = np.abs(resid) <= 4 * mad
            if keep.sum() >= s.min_train_days:
                coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
                resid = z - A @ coef
                resid_kept = resid[keep]
            else:
                resid_kept = resid
        else:
            resid_kept = resid
        level = float(np.median(resid[-s.level_days:]))
        smear = float(np.mean(np.exp(resid_kept - np.median(resid_kept))))
        return Fit(coef[:-1], float(coef[-1]), level, smear, len(idx))

    # --------------------------------------------------------------- forecasting
    kind = "harmonic"

    def _forecast(self, origin: int, excluded: np.ndarray, end: int) -> np.ndarray | None:
        """Expected values for positions origin+1 .. at least `end`. None: cannot forecast.

        The harmonic model is cheap, so it always forecasts to the end of the series.
        """
        fit = self.fit(origin, excluded)
        if fit is None:
            return None
        ahead = slice(origin + 1, len(self.y))
        z_hat = self.X[ahead] @ fit.beta + fit.trend * self.years[origin] + fit.level
        return np.clip(np.exp(z_hat) * fit.smear - 1.0, 0.0, None)

    def path(self, origin: int, excluded: np.ndarray) -> np.ndarray | None:
        """Expected daily values for every day after `origin` to the end of the series.

        Full-length array (NaN up to the origin), so callers index by position.
        """
        entry = self._path_entry(origin, excluded, len(self.y) - 1)
        return None if entry is None else entry[0]

    def expected_value(self, origin: int, excluded: np.ndarray, t: int) -> float:
        entry = self._path_entry(origin, excluded, t)
        return np.nan if entry is None else float(entry[0][t])

    def expected_window(self, origin: int, excluded: np.ndarray, t: int, window: int) -> float:
        """Sum of expected values over the valid days of [t - window + 1, t].

        NaN if the window is not entirely after the origin: a window that overlaps the
        training data would partly absorb a disruption into its own baseline.
        """
        return float(self.expected_windows(origin, excluded, np.array([t]), window)[0])

    def expected_windows(
        self, origin: int, excluded: np.ndarray, t: np.ndarray, window: int
    ) -> np.ndarray:
        """Vectorised `expected_window` for many end days."""
        t = np.asarray(t, dtype=int)
        if not len(t):
            return np.array([])
        entry = self._path_entry(origin, excluded, int(t.max()))
        if entry is None:
            return np.full(len(t), np.nan)
        cum = entry[1]
        out = cum[t + 1] - cum[np.clip(t + 1 - window, 0, None)]
        out[t - window + 1 <= origin] = np.nan
        return out

    def _path_entry(self, origin: int, excluded: np.ndarray, need: int):
        """Cached (path, cumulative sum over valid days, last position computed)."""
        key = (origin, int(excluded[: origin + 1].sum()))
        need = min(need, len(self.y) - 1)
        entry = self._paths.get(key, False)
        if entry is not False and (entry is None or entry[2] >= need):
            self._paths.move_to_end(key)
            return entry
        values = self._forecast(origin, excluded, need)
        if values is None:
            entry = None
        else:
            out = np.full(len(self.y), np.nan)
            out[origin + 1: origin + 1 + len(values)] = values
            contrib = np.where(self.valid, np.nan_to_num(out), 0.0)
            entry = (out, np.concatenate([[0.0], np.cumsum(contrib)]), origin + len(values))
        self._paths[key] = entry
        self._paths.move_to_end(key)
        if len(self._paths) > 8:  # rolling origins are used for a week, then never again
            self._paths.popitem(last=False)
        return entry


def window_sums(values: np.ndarray, valid: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling sums over [t - window + 1, t] of valid values, and the count of valid days."""
    v = np.where(valid, values, 0.0)
    cs = np.concatenate([[0.0], np.cumsum(v)])
    cn = np.concatenate([[0], np.cumsum(valid.astype(int))])
    n = len(values)
    end = np.arange(1, n + 1)
    start = np.clip(end - window, 0, None)
    sums, counts = cs[end] - cs[start], cn[end] - cn[start]
    short = np.arange(n) < window - 1
    sums[short], counts[short] = np.nan, 0
    return sums, counts
