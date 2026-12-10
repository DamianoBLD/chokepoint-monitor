"""Backtest the baseline on normal periods; calibrate the normal band by forecast horizon.

For every weekly origin in the history and every 7-day window ending 7 to 365 days later, the
error is the log ratio between observed and expected window sums. Only windows with no known
disruption count. Their empirical quantiles, per chokepoint, metric and horizon bucket, are the
normal band: no distributional assumption, and the band widens with the horizon as much as the
history says it should.

Evaluation is out of sample in time: quantiles from targets before `calibration_split`,
coverage and scores on origins after it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import SeriesModel, window_sums
from .config import Settings

BUCKET_EDGES = np.array([7, 14, 28, 56, 91, 182, 366])
BUCKET_LABELS = ("7-13", "14-27", "28-55", "56-90", "91-181", "182-365")
QUANTILE_LEVELS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99)
Q_COLS = [f"q{level:.3f}" for level in QUANTILE_LEVELS]


def horizon_bucket(h) -> np.ndarray:
    idx = np.searchsorted(BUCKET_EDGES, np.asarray(h), side="right") - 1
    return np.clip(idx, 0, len(BUCKET_LABELS) - 1)


def first_trainable(model: SeriesModel, excluded: np.ndarray) -> int:
    usable = np.cumsum(model.valid & ~excluded)
    hits = np.nonzero(usable >= model.settings.min_train_days)[0]
    return int(hits[0]) if len(hits) else len(model)


def backtest_errors(model: SeriesModel, excluded: np.ndarray) -> pd.DataFrame:
    """One row per (origin, target window) on normal periods."""
    s: Settings = model.settings
    n, w = len(model), s.window_days
    observed, n_valid = window_sums(model.y, model.valid, w)
    excluded_in_window = window_sums(excluded.astype(float), np.ones(n, bool), w)[0] > 0
    ok = (n_valid >= s.min_valid_days) & ~excluded_in_window
    rate = observed / np.where(n_valid > 0, n_valid, np.nan)  # per valid day, for naive forecasts

    frames = []
    for o in range(first_trainable(model, excluded), n - w, s.refit_every_days):
        if excluded[o]:
            continue
        t = np.arange(o + w, min(n - 1, o + s.max_horizon_days) + 1)
        t = t[ok[t]]
        if not len(t):
            continue
        expected = model.expected_windows(o, excluded, t, w)
        if np.isnan(expected).all():
            continue
        # Naive benchmarks, both using only data up to the origin.
        recent = model.y[max(0, o - 27): o + 1][model.valid[max(0, o - 27): o + 1] & ~excluded[max(0, o - 27): o + 1]]
        flat = np.nanmean(recent) * n_valid[t] if len(recent) else np.full(len(t), np.nan)
        back = t - 364
        seasonal = np.full(len(t), np.nan)
        usable_back = (back >= w - 1) & (back <= o)
        usable_back[usable_back] &= ok[back[usable_back]]
        seasonal[usable_back] = rate[back[usable_back]] * n_valid[t[usable_back]]
        frames.append(pd.DataFrame({
            "origin": o,
            "target": t,
            "horizon": t - o,
            "observed": observed[t],
            "expected": expected,
            "naive_seasonal": seasonal,
            "naive_flat": flat,
        }))
    if not frames:
        return pd.DataFrame(columns=["origin", "target", "horizon", "observed", "expected",
                                     "naive_seasonal", "naive_flat", "ell", "bucket"])
    err = pd.concat(frames, ignore_index=True).dropna(subset=["expected"])
    err["ell"] = np.log1p(err["observed"]) - np.log1p(err["expected"])
    err["bucket"] = horizon_bucket(err["horizon"])
    return err


def _quantiles(err: pd.DataFrame) -> pd.DataFrame:
    if err.empty:
        return pd.DataFrame(columns=["bucket", "n", *Q_COLS])
    q = err.groupby("bucket")["ell"].quantile(list(QUANTILE_LEVELS)).unstack()
    q.columns = Q_COLS
    q.insert(0, "n", err.groupby("bucket").size())
    return q.reset_index()


def interval_score(y, lo, hi, alpha: float) -> np.ndarray:
    """Winkler interval score: width plus a penalty for misses (lower is better)."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def evaluate(err: pd.DataFrame, split: pd.Timestamp, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Out-of-sample: band from targets before `split`, scored on origins on or after it."""
    target_day = dates[err["target"].to_numpy()]
    origin_day = dates[err["origin"].to_numpy()]
    cal, ev = err[target_day < split], err[origin_day >= split]
    if cal.empty or ev.empty:
        return pd.DataFrame()
    q = _quantiles(cal).set_index("bucket")
    ev = ev.join(q[["q0.025", "q0.050", "q0.950", "q0.975"]], on="bucket").dropna(subset=["q0.025"])
    rows = []
    for bucket, g in ev.groupby("bucket"):
        both = g.dropna(subset=["naive_seasonal"])
        abs_err = (g["observed"] - g["expected"]).abs()
        rows.append({
            "bucket": bucket,
            "n_eval": len(g),
            "coverage_90": ((g["ell"] >= g["q0.050"]) & (g["ell"] <= g["q0.950"])).mean(),
            "coverage_95": ((g["ell"] >= g["q0.025"]) & (g["ell"] <= g["q0.975"])).mean(),
            "interval_score_95": interval_score(g["ell"], g["q0.025"], g["q0.975"], 0.05).mean(),
            "width_95": (g["q0.975"] - g["q0.025"]).mean(),
            "wape": abs_err.sum() / g["observed"].sum(),
            "bias_log": g["ell"].median(),
            "skill_vs_seasonal_naive": 1 - (both["observed"] - both["expected"]).abs().sum()
            / (both["observed"] - both["naive_seasonal"]).abs().sum() if len(both) else np.nan,
            "skill_vs_flat_naive": 1 - abs_err.sum() / (g["observed"] - g["naive_flat"]).abs().sum(),
        })
    return pd.DataFrame(rows)


def calibrate(
    models: list[SeriesModel], excluded: dict[tuple[str, str], np.ndarray], settings: Settings
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibration table (used by the monitor) and out-of-sample backtest metrics."""
    split = pd.Timestamp(settings.calibration_split)
    tables, metrics = [], []
    for model in models:
        key = (model.portid, model.metric)
        err = backtest_errors(model, excluded[key])
        ids = {"portid": model.portid, "portname": model.portname, "metric": model.metric}
        q = _quantiles(err)
        tables.append(q.assign(**ids))
        if not err.empty:
            metrics.append(evaluate(err, split, model.dates).assign(**ids))
    calib = pd.concat(tables, ignore_index=True)
    calib = _pool_sparse(calib, settings.min_calibration_errors)
    calib["horizon"] = calib["bucket"].map(dict(enumerate(BUCKET_LABELS)))
    backtest = pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame()
    if not backtest.empty:
        backtest["horizon"] = backtest["bucket"].map(dict(enumerate(BUCKET_LABELS)))
    lead = ["portid", "portname", "metric", "bucket", "horizon"]
    calib = calib[lead + [c for c in calib.columns if c not in lead]]
    if not backtest.empty:
        backtest = backtest[lead + [c for c in backtest.columns if c not in lead]]
    return calib, backtest


def _pool_sparse(calib: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """Where a cell has too few errors, use the median quantiles of the same metric and bucket."""
    calib = calib.copy()
    calib["pooled"] = False
    rich = calib[calib["n"] >= min_n]
    pooled = rich.groupby(["metric", "bucket"])[Q_COLS].median()
    fallback = rich.groupby("bucket")[Q_COLS].median()
    # every (series, bucket) must exist, even if the series never produced errors there
    series = calib[["portid", "portname", "metric"]].drop_duplicates()
    grid = series.merge(pd.DataFrame({"bucket": range(len(BUCKET_LABELS))}), how="cross")
    calib = grid.merge(calib, on=["portid", "portname", "metric", "bucket"], how="left")
    calib["n"] = calib["n"].fillna(0).astype(int)
    calib["pooled"] = calib["n"] < min_n
    for i in np.nonzero(calib["pooled"].to_numpy())[0]:
        metric, bucket = calib.at[i, "metric"], calib.at[i, "bucket"]
        source = pooled.loc[(metric, bucket)] if (metric, bucket) in pooled.index else (
            fallback.loc[bucket] if bucket in fallback.index else None)
        if source is not None:
            calib.loc[i, Q_COLS] = source.to_numpy()
    return calib


class Band:
    """Lookup of calibrated quantiles of the log ratio, by series and horizon."""

    def __init__(self, calib: pd.DataFrame):
        self.levels = np.array(QUANTILE_LEVELS)
        self._table: dict[tuple[str, str], np.ndarray] = {}
        if calib.empty:
            return
        for (portid, metric), g in calib.groupby(["portid", "metric"]):
            arr = np.full((len(BUCKET_LABELS), len(Q_COLS)), np.nan)
            arr[g["bucket"].to_numpy(dtype=int)] = g[Q_COLS].to_numpy(dtype=float)
            self._table[(str(portid), metric)] = arr

    def quantiles(self, portid: str, metric: str, horizon: int) -> np.ndarray:
        arr = self._table.get((str(portid), metric))
        if arr is None:
            return np.full(len(self.levels), np.nan)
        return arr[int(horizon_bucket(horizon))]

    def interval(self, portid: str, metric: str, horizon: int, lo: float, hi: float):
        q = self.quantiles(portid, metric, horizon)
        if np.isnan(q).any():
            return np.nan, np.nan
        return float(np.interp(lo, self.levels, q)), float(np.interp(hi, self.levels, q))

    def sample(self, portid: str, metric: str, horizon: int, size: int, rng) -> np.ndarray:
        q = self.quantiles(portid, metric, horizon)
        if np.isnan(q).any():
            return np.full(size, np.nan)
        u = rng.uniform(self.levels[0], self.levels[-1], size)
        return np.interp(u, self.levels, q)
