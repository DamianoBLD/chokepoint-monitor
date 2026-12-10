"""Daily monitor: how far each chokepoint is from its normal, and since when.

The baseline origin follows a small state machine, per chokepoint:

- rolling: the baseline is refitted weekly, from an origin at least one window before the day
  scored, so the window being judged is never part of its own training data;
- anchored: once a disruption is confirmed (or a known episode starts), the origin is frozen
  at the last pre-disruption fit. The baseline then keeps describing the pre-disruption normal
  instead of slowly learning the disruption as the new normal. Disrupted days are excluded from
  every later fit. After `recover_days` normal days the baseline is released.

All metrics of a chokepoint share the origin chosen on the primary metric, so tanker and
container volumes are compared with the same normal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import SeriesModel, window_sums
from .calibration import Band
from .config import PRIMARY_METRIC, Settings

DOWN = ("degraded", "severe", "critical")
STATUS_ORDER = ("normal", "surge", "degraded", "severe", "critical", "insufficient_data")


def classify(ratio: float, ell: float, lo: float, hi: float, s: Settings) -> str:
    """Outside the normal band (statistically) AND by at least `min_effect` (materially)."""
    if np.isnan(ell) or np.isnan(lo):
        return "insufficient_data"
    if ell < lo and ratio <= 1 - s.min_effect:
        if ratio < s.critical_below:
            return "critical"
        if ratio < s.severe_below:
            return "severe"
        return "degraded"
    if ell > hi and ratio >= 1 + s.min_effect:
        return "surge"
    return "normal"


def monitor_chokepoint(
    models: dict[str, SeriesModel],
    band: Band,
    episode_mask: np.ndarray,
    settings: Settings,
    start: int | None = None,
    end: int | None = None,
    record: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the state machine over [start, end). Returns (daily rows, spells)."""
    s = settings
    primary = models[PRIMARY_METRIC]
    portid, portname = primary.portid, primary.portname
    n, w = len(primary), s.window_days
    start = 0 if start is None else start
    end = n if end is None else end
    excluded = episode_mask.copy()
    sums = {m: window_sums(model.y, model.valid, w) for m, model in models.items()}

    def rolling_origin(t: int) -> int:
        g = t - w
        return g - (g % s.refit_every_days)

    state, anchor = "rolling", -1
    streak, streak_dir, streak_origin, first_breach, normal_streak = 0, 0, -1, -1, 0
    spell: dict | None = None
    spells: list[dict] = []
    rows: dict[str, dict[str, list]] = {m: {} for m in models}

    for t in range(start, end):
        in_episode = bool(episode_mask[t])
        if state == "rolling" and in_episode:
            state, anchor, normal_streak = "anchored", rolling_origin(t), 0
            spell = {"start": t, "trigger": "episode", "anchor": anchor}
        origin = anchor if state == "anchored" else rolling_origin(t)
        if origin < 0:
            continue

        status_primary = None
        for metric, model in models.items():
            observed, n_valid = sums[metric][0][t], sums[metric][1][t]
            expected = model.expected_window(origin, excluded, t, w)
            horizon = t - origin
            lo, hi = band.interval(portid, metric, horizon, *s.band)
            if n_valid < s.min_valid_days or np.isnan(expected):
                ell = ratio = np.nan
            else:
                ell = np.log1p(observed) - np.log1p(expected)
                ratio = observed / expected if expected > 0 else np.nan
            status = classify(ratio, ell, lo, hi, s)
            if metric == PRIMARY_METRIC:
                status_primary = status
            if record:
                path = model.path(origin, excluded)
                r = rows[metric]
                for k, v in (
                    ("t", t), ("observed", model.y[t]),
                    ("expected", np.nan if path is None else path[t]),
                    ("observed_7d", observed), ("expected_7d", expected),
                    ("ratio_7d", ratio), ("log_ratio_7d", ell),
                    ("band_lo_7d", np.expm1(np.log1p(expected) + lo) if not np.isnan(expected) else np.nan),
                    ("band_hi_7d", np.expm1(np.log1p(expected) + hi) if not np.isnan(expected) else np.nan),
                    ("n_valid_7d", n_valid), ("status", status), ("regime", state),
                    ("origin", origin), ("horizon_days", horizon),
                    ("extrapolated", horizon > s.max_horizon_days),
                ):
                    r.setdefault(k, []).append(v)

        if status_primary == "insufficient_data":
            continue
        direction = -1 if status_primary in DOWN else (1 if status_primary == "surge" else 0)

        if state == "rolling":
            if direction == 0:
                streak, streak_dir = 0, 0
                continue
            if direction != streak_dir:
                streak, streak_dir, streak_origin, first_breach = 0, direction, origin, t
            streak += 1
            if streak >= s.confirm_days:
                state, anchor, normal_streak = "anchored", streak_origin, 0
                spell_start = max(first_breach - (w - 1), anchor + 1)
                excluded[spell_start: t + 1] = True
                spell = {"start": spell_start, "trigger": "detected", "anchor": anchor}
        else:
            excluded[t] = True
            normal_streak = 0 if (direction != 0 or in_episode) else normal_streak + 1
            if normal_streak >= s.recover_days:
                recovered = t - s.recover_days + 1
                excluded[recovered: t + 1] = episode_mask[recovered: t + 1]
                spells.append({**spell, "end": recovered - 1})
                state, anchor, spell = "rolling", -1, None
                streak, streak_dir, normal_streak = 0, 0, 0

    if spell is not None:
        spells.append({**spell, "end": None})

    spells_df = _spells_frame(spells, primary, portid, portname)
    if not record:
        return pd.DataFrame(), spells_df
    frames = []
    for metric, cols in rows.items():
        if not cols:
            continue
        df = pd.DataFrame(cols)
        df.insert(0, "metric", metric)
        frames.append(df)
    if not frames:
        return pd.DataFrame(), spells_df
    daily = pd.concat(frames, ignore_index=True)
    daily.insert(0, "date", primary.dates[daily["t"].to_numpy()])
    daily.insert(0, "portname", portname)
    daily.insert(0, "portid", portid)
    daily["origin_date"] = primary.dates[daily.pop("origin").to_numpy()]
    daily["gap"] = daily["expected"] - daily["observed"]  # lost per day (negative: surplus)
    return daily.drop(columns="t"), spells_df


def _spells_frame(spells: list[dict], primary: SeriesModel, portid: str, portname: str) -> pd.DataFrame:
    cols = ["portid", "portname", "start_date", "end_date", "trigger", "anchor_date", "ongoing"]
    if not spells:
        return pd.DataFrame(columns=cols)
    d = primary.dates
    return pd.DataFrame([{
        "portid": portid,
        "portname": portname,
        "start_date": d[sp["start"]],
        "end_date": d[sp["end"]] if sp["end"] is not None else pd.NaT,
        "trigger": sp["trigger"],
        "anchor_date": d[sp["anchor"]],
        "ongoing": sp["end"] is None,
    } for sp in spells])


def summarise_spells(spells: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Add size to each spell: direction, worst ratio, cumulative lost volume."""
    if spells.empty:
        return spells
    p = daily[daily["metric"] == PRIMARY_METRIC]
    out = []
    for sp in spells.itertuples(index=False):
        last = sp.end_date if not pd.isna(sp.end_date) else p["date"].max()
        g = p[(p["portid"] == sp.portid) & (p["date"] >= sp.start_date) & (p["date"] <= last)]
        mean_ratio = g["ratio_7d"].mean()
        out.append({
            **sp._asdict(),
            "days": (last - sp.start_date).days + 1,
            "direction": "down" if mean_ratio < 1 else "up",
            "mean_ratio": mean_ratio,
            "worst_ratio": g["ratio_7d"].min() if mean_ratio < 1 else g["ratio_7d"].max(),
            "cumulative_gap": g["gap"].sum(min_count=1),
        })
    return pd.DataFrame(out)
