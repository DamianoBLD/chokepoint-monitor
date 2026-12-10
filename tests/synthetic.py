"""Synthetic PortWatch-like data with known disruptions, for tests and offline demos.

Shapes are realistic (annual seasonality, weekday effect, Lunar New Year dip, noise, missing
days, revisions of recent days); levels are made up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# portid, portname, tonnes/day of: tanker, container, dry bulk, other
CHOKEPOINTS = [
    ("chokepoint1", "Suez Canal", 1.2e6, 1.6e6, 0.9e6, 0.4e6),
    ("chokepoint2", "Panama Canal", 0.3e6, 0.4e6, 0.3e6, 0.1e6),
    ("chokepoint4", "Bab el-Mandeb Strait", 1.1e6, 1.5e6, 0.8e6, 0.3e6),
    ("chokepoint5", "Malacca Strait", 4.0e6, 4.5e6, 3.5e6, 1.0e6),
    ("chokepoint6", "Strait of Hormuz", 4.5e6, 0.5e6, 0.6e6, 0.2e6),
    ("chokepoint7", "Cape of Good Hope", 0.9e6, 0.3e6, 1.2e6, 0.2e6),
]
TYPES = ("tanker", "container", "dry_bulk", "other")
RED_SEA_DIVERTED = {"tanker": 0.5, "container": 0.9, "dry_bulk": 0.4, "other": 0.5}
CAPE_CAPTURE = {"tanker": 0.6, "container": 0.95, "dry_bulk": 0.7, "other": 0.5}
UNDECLARED = ("Malacca Strait", "2022-05-01", 30, 0.4)  # (name, start, days, drop): not in config


def _ramp(dates, start, days):
    t = (dates - pd.Timestamp(start)).days
    return np.clip(t / days, 0, 1)


def make_latest(start="2019-01-01", end="2026-11-29", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    years = (dates - dates[0]).days / 365.25
    season = 1 + 0.08 * np.sin(2 * np.pi * (dates.day_of_year / 365.25))
    weekday = np.where(dates.day_of_week >= 5, 0.95, 1.02)
    cny = np.zeros(len(dates))
    for d in pd.to_datetime(["2019-02-05", "2020-01-25", "2021-02-12", "2022-02-01", "2023-01-22",
                             "2024-02-10", "2025-01-29", "2026-02-17"]):
        cny += np.where((dates >= d) & (dates < d + pd.Timedelta(days=10)), 0.12, 0)

    red_sea = _ramp(dates, "2023-11-19", 45)
    base = {}
    for _pid, name, *levels in CHOKEPOINTS:
        trend = (1.02) ** years
        base[name] = {
            t: lvl * trend * season * weekday * (1 - (cny if t == "container" else 0))
            for t, lvl in zip(TYPES, levels, strict=True)
        }

    # disruptions
    diverted = {t: base["Bab el-Mandeb Strait"][t] * red_sea * RED_SEA_DIVERTED[t] for t in TYPES}
    for t in TYPES:
        base["Bab el-Mandeb Strait"][t] = base["Bab el-Mandeb Strait"][t] - diverted[t]
        base["Suez Canal"][t] = base["Suez Canal"][t] * (1 - red_sea * RED_SEA_DIVERTED[t])
        arriving = np.concatenate([np.zeros(10), diverted[t][:-10]])  # ~10 days more at sea
        base["Cape of Good Hope"][t] = base["Cape of Good Hope"][t] + arriving * CAPE_CAPTURE[t]
        hormuz = _ramp(dates, "2026-02-28", 4) * 0.95
        base["Strait of Hormuz"][t] = base["Strait of Hormuz"][t] * (1 - hormuz)
        panama = ((dates >= "2023-08-01") & (dates <= "2024-06-30")) * 0.3
        base["Panama Canal"][t] = base["Panama Canal"][t] * (1 - panama)
        ever_given = (dates >= "2021-03-23") & (dates <= "2021-03-29")
        base["Suez Canal"][t] = np.where(ever_given, 0.0, base["Suez Canal"][t])
        name, s, days, drop = UNDECLARED
        hit = (dates >= s) & (dates < pd.Timestamp(s) + pd.Timedelta(days=days))
        base[name][t] = base[name][t] * (1 - drop * hit)

    rows = []
    for pid, name, *_ in CHOKEPOINTS:
        noisy = {t: base[name][t] * rng.lognormal(0, 0.12, len(dates)) for t in TYPES}
        capacity = sum(noisy.values())
        df = pd.DataFrame({
            "date": dates,
            "portid": pid,
            "portname": name,
            "capacity_tanker": noisy["tanker"].round(),
            "capacity_container": noisy["container"].round(),
            "capacity_dry_bulk": noisy["dry_bulk"].round(),
            "capacity": capacity.round(),
            "n_total": rng.poisson(capacity / 60_000),
        })
        df = df[rng.uniform(size=len(df)) > 0.01]  # ~1% of days missing
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out["portid"] = out["portid"].astype("string")
    return out


def make_snapshots(latest: pd.DataFrame, snapshot_dates, lag_days=8, revised_days=14, seed=1):
    """Vintages: each snapshot stops `lag_days` before its date; its last `revised_days`
    are under-reported by up to 6% and later revised up (AIS data keep arriving)."""
    rng = np.random.default_rng(seed)
    snaps = []
    for snap in pd.to_datetime(snapshot_dates):
        last = snap - pd.Timedelta(days=lag_days)
        s = latest[latest["date"] <= last].copy()
        age = (last - s["date"]).dt.days
        recent = age < revised_days
        factor = 1 - 0.06 * (1 - age[recent] / revised_days) * rng.uniform(0.5, 1.0, recent.sum())
        for c in ["capacity", "capacity_tanker", "capacity_container", "capacity_dry_bulk"]:
            s.loc[recent, c] = (s.loc[recent, c] * factor).round()
        s["snapshot_date"] = snap
        snaps.append(s)
    return snaps


def truth(last_day: str = "2026-11-29") -> dict:
    """What the pipeline should find in `make_latest()`, computed from its parameters."""
    bab = next(c for c in CHOKEPOINTS if c[1] == "Bab el-Mandeb Strait")
    levels = dict(zip(TYPES, bab[2:], strict=True))
    diverted = {t: levels[t] * RED_SEA_DIVERTED[t] for t in TYPES}
    years = (pd.Timestamp(last_day) - pd.Timestamp("2023-11-19")).days / 365.25
    return {
        "hormuz_ratio": 0.05,
        "bab_ratio": 1 - sum(diverted.values()) / sum(levels.values()),
        "share_all": sum(diverted[t] * CAPE_CAPTURE[t] for t in TYPES) / sum(diverted.values()),
        "share_container": CAPE_CAPTURE["container"],
        "share_tanker": CAPE_CAPTURE["tanker"],
        "growth_index": 1.02 ** years,
        "undeclared": UNDECLARED,
    }
