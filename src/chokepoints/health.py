"""Production health checks, run after every scoring.

The model can go wrong in ways a unit test never sees: the data stops arriving, the band
stops covering what it should, the residuals drift away from what the band was calibrated
on. Each check returns OK, WARN or FAIL; band coverage and residual drift failing means the
calibration no longer describes the data, so the daily job retrains.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calibration import QUANTILE_LEVELS, Band
from .config import PRIMARY_METRIC, HealthThresholds

PSI_EDGES = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)


def _check(name, value, threshold, ok, warn_only=False, action="") -> dict:
    status = "OK" if ok else ("WARN" if warn_only else "FAIL")
    return {"check": name, "value": value, "threshold": threshold, "status": status, "action": action if not ok else ""}


def recent_rolling(daily: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """Recent 7-day windows of the primary metric, in normal regime, not overlapping."""
    p = daily[daily["metric"] == PRIMARY_METRIC]
    last = p["date"].max()
    p = p[(p["date"] > last - pd.Timedelta(days=window_days)) & (p["regime"] == "rolling")]
    p = p[((last - p["date"]).dt.days % 7 == 0)]
    return p.dropna(subset=["observed_7d", "band_lo_7d", "band_hi_7d", "log_ratio_7d"])


def psi(daily_recent: pd.DataFrame, band: Band) -> float:
    """Population stability of the residuals against the calibrated distribution.

    Each residual is mapped to its quantile under its own chokepoint's band at its horizon;
    under no drift those positions are uniform, so the expected share of each bin is known.
    """
    levels = np.array(QUANTILE_LEVELS)
    u = []
    for r in daily_recent.itertuples():
        q = band.quantiles(r.portid, PRIMARY_METRIC, int(r.horizon_days))
        if np.isnan(q).any():
            continue
        u.append(float(np.interp(r.log_ratio_7d, q, levels, left=0.0, right=1.0)))
    if len(u) < 20:
        return np.nan
    observed = np.histogram(u, bins=PSI_EDGES)[0] / len(u)
    expected = np.diff(PSI_EDGES)
    observed = np.clip(observed, 1e-4, None)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def health_checks(daily: pd.DataFrame, calibration: pd.DataFrame, lag: pd.DataFrame,
                  today: pd.Timestamp, th: HealthThresholds | None = None) -> tuple[pd.DataFrame, dict]:
    th = th or HealthThresholds()
    rows = []
    last_snapshot = pd.Timestamp(lag["snapshot_date"].max())
    age = (pd.Timestamp(today).normalize() - last_snapshot).days
    rows.append(_check("snapshot_age_days", age, th.max_snapshot_age_days, age <= th.max_snapshot_age_days,
                       action="check the download job"))
    pub = int(lag.sort_values("snapshot_date")["publication_lag_days"].iloc[-1])
    rows.append(_check("publication_lag_days", pub, th.max_publication_lag_days,
                       pub <= th.max_publication_lag_days, warn_only=True, action="PortWatch is late"))

    p = daily[daily["metric"] == PRIMARY_METRIC]
    last_day = p["date"].max()
    recent = p[p["date"] > last_day - pd.Timedelta(days=7)]
    missing = recent.groupby("portid")["observed"].apply(lambda s: s.isna().all()).mean()
    rows.append(_check("chokepoints_without_recent_data", float(missing), th.max_missing_share,
                       missing <= th.max_missing_share, action="check the snapshot"))

    windows = recent_rolling(daily, th.window_days)
    inside = (windows["observed_7d"] >= windows["band_lo_7d"]) & (windows["observed_7d"] <= windows["band_hi_7d"])
    coverage = float(inside.mean()) if len(windows) else np.nan
    rows.append(_check("band_coverage_95_recent", coverage, th.min_coverage_95,
                       bool(np.isnan(coverage) or coverage >= th.min_coverage_95), action="retrain"))
    drift = psi(windows, Band(calibration))
    rows.append(_check("residual_psi", drift, th.max_psi, bool(np.isnan(drift) or drift <= th.max_psi),
                       action="retrain"))

    table = pd.DataFrame(rows)
    retrain = bool(((table["status"] == "FAIL") & (table["action"] == "retrain")).any())
    blocking = bool(((table["status"] == "FAIL") & (table["action"] != "retrain")).any())
    status = "FAIL" if (blocking or retrain) else ("WARN" if (table["status"] == "WARN").any() else "OK")
    summary = {"status": status, "retrain": retrain, "blocking": blocking,
               "checked_on": str(pd.Timestamp(today).date()), "data_through": str(last_day.date()),
               "windows_checked": int(len(windows))}
    return table, summary
