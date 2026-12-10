"""How good is the monitor at its job? Detection delay, detection rate, false alarms.

Real disruptions are too few (a handful since 2019) to measure detection on them alone. So
drops of known size are injected into normal stretches of each chokepoint's real history and
the monitor is run on them exactly as in production. The real episodes remain case studies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import SeriesModel
from .calibration import Band
from .config import PRIMARY_METRIC, Settings
from .monitor import DOWN, monitor_chokepoint


def candidate_onsets(model: SeriesModel, mask: np.ndarray, duration: int, s: Settings) -> np.ndarray:
    """Onsets with a clean, mostly observed history before and stretch after."""
    n = len(model)
    lookback = s.min_train_days + 60
    if n - duration <= lookback:
        return np.array([], dtype=int)
    onsets = np.arange(lookback, n - duration)
    missing = np.concatenate([[0], np.cumsum(~model.valid)])
    masked = np.concatenate([[0], np.cumsum(mask)])
    clean = (missing[onsets] - missing[onsets - lookback] <= 0.1 * lookback)
    clean &= (missing[onsets + duration] - missing[onsets] <= 0.1 * duration)
    clean &= (masked[onsets + duration] - masked[onsets - lookback]) == 0
    return onsets[clean]


def detection_experiment(
    primaries: dict[str, SeriesModel],
    masks: dict[str, np.ndarray],
    band: Band,
    settings: Settings,
    drops: tuple[float, ...] = (0.15, 0.25, 0.5, 0.9),
    onsets_per_chokepoint: int = 10,
    duration: int = 56,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per injected drop: detected or not, after how many days, false alarm before."""
    rng = np.random.default_rng(seed)
    w = settings.window_days
    rows = []
    for portid, model in primaries.items():
        mask = masks[portid]
        candidates = candidate_onsets(model, mask, duration, settings)
        if not len(candidates):
            continue
        chosen = rng.choice(candidates, size=min(onsets_per_chokepoint, len(candidates)), replace=False)
        for onset in sorted(int(o) for o in chosen):
            for drop in drops:
                y = model.y.copy()
                y[onset: onset + duration] *= 1 - drop
                daily, _ = monitor_chokepoint(
                    {PRIMARY_METRIC: model.with_values(y)}, band, mask, settings,
                    start=onset - 2 * w, end=onset + duration,
                )
                onset_day = model.dates[onset]
                anchored = daily[daily["regime"] == "anchored"]
                pre_alarm = bool((anchored["date"] < onset_day).any())
                after = anchored[(anchored["date"] >= onset_day) & anchored["status"].isin(DOWN)]
                delay = np.nan if (pre_alarm or after.empty) else (after["date"].iloc[0] - onset_day).days
                rows.append({
                    "portid": portid, "portname": model.portname, "onset": onset_day,
                    "drop": drop, "detected": not np.isnan(delay), "delay_days": delay,
                    "false_alarm_before_onset": pre_alarm,
                })
    return pd.DataFrame(rows)


def detection_summary(results: pd.DataFrame, publication_lag_days: float | None = None) -> pd.DataFrame:
    """Per drop size: detection rate, delays, and time-to-know including publication lag."""
    if results.empty:
        return results
    clean = results[~results["false_alarm_before_onset"]]
    out = clean.groupby("drop").agg(
        injected=("detected", "size"),
        detection_rate=("detected", "mean"),
        median_delay_days=("delay_days", "median"),
        p90_delay_days=("delay_days", lambda s: s.quantile(0.9)),
    ).reset_index()
    if publication_lag_days is not None:
        out["median_time_to_know_days"] = out["median_delay_days"] + publication_lag_days
    return out


def alerts_outside_episodes(spells: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Detected spells that no known episode explains, per chokepoint-year monitored.

    An upper bound on the false alarm rate: some may be real disruptions nobody listed.
    """
    p = daily[daily["metric"] == PRIMARY_METRIC]
    years = p.groupby(["portid", "portname"])["date"].agg(lambda d: (d.max() - d.min()).days / 365.25)
    out = years.rename("years_monitored").to_frame()
    if spells.empty:
        out["alerts_outside_episodes"] = 0
    else:
        counts = spells[spells["trigger"] == "detected"].groupby(["portid", "portname"]).size()
        out["alerts_outside_episodes"] = counts.reindex(out.index).fillna(0).astype(int)
    out["alerts_per_year"] = out["alerts_outside_episodes"] / out["years_monitored"]
    return out.reset_index()
