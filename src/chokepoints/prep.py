"""From raw snapshots to clean daily series (pandas).

The same vintage logic exists in Spark (`spark_etl.py`) for the multi-snapshot bronze table on
Databricks; tests check that the two implementations agree.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EPISODES, Episode
from .portwatch import DATASET

log = logging.getLogger("chokepoints")

KEYS = ("portid", "date")
SNAPSHOT_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")
AGE_BUCKETS = (0, 7, 14, 28, 56, 100_000)
AGE_LABELS = ("0-6", "7-13", "14-27", "28-55", "56+")


def snapshot_date_from_name(name: str) -> pd.Timestamp:
    match = SNAPSHOT_DATE.search(Path(name).name)
    if not match:
        raise ValueError(f"No YYYY-MM-DD in file name: {name}")
    return pd.Timestamp(match.group(1))


def read_snapshots(raw_dir: str | Path, dataset: str = DATASET) -> pd.DataFrame:
    """All snapshots in a folder, stacked, with their `snapshot_date` (the bronze table)."""
    paths = sorted(Path(raw_dir).glob(f"{dataset}_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No {dataset}_*.parquet in {raw_dir}")
    frames = []
    for path in paths:
        df = pd.read_parquet(path)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["portid"] = df["portid"].astype("string")
        df["snapshot_date"] = snapshot_date_from_name(path.name)
        frames.append(dedupe_snapshot(df, path.name))
    return pd.concat(frames, ignore_index=True)


def dedupe_snapshot(df: pd.DataFrame, name: str = "snapshot") -> pd.DataFrame:
    """One row per (portid, date) within a snapshot: the last one the service returned."""
    if "ObjectId" in df.columns:
        df = df.sort_values("ObjectId", kind="stable")
    dupes = df.duplicated(list(KEYS), keep="last")
    if dupes.any():
        log.warning("%s: dropped %d duplicated (portid, date) rows", name, int(dupes.sum()))
    return df[~dupes].reset_index(drop=True)


def latest_vintage(
    df: pd.DataFrame, keys: Sequence[str] = KEYS, vintage_col: str = "snapshot_date"
) -> pd.DataFrame:
    """For each key, the value from the most recent snapshot."""
    ordered = df.sort_values([*keys, vintage_col], kind="stable")
    return ordered.drop_duplicates(list(keys), keep="last").reset_index(drop=True)


def as_of(
    df: pd.DataFrame,
    as_of_date: str | dt.date | pd.Timestamp,
    keys: Sequence[str] = KEYS,
    vintage_col: str = "snapshot_date",
) -> pd.DataFrame:
    """The data exactly as it was known on `as_of_date`: only snapshots up to that day."""
    known = df[df[vintage_col] <= pd.Timestamp(as_of_date)]
    if known.empty:
        raise ValueError(f"No snapshot on or before {as_of_date}")
    return latest_vintage(known, keys, vintage_col)


def truncate_at(
    df: pd.DataFrame,
    day: str | dt.date | pd.Timestamp,
    keys: Sequence[str] = KEYS,
    vintage_col: str = "snapshot_date",
) -> pd.DataFrame:
    """The latest vintage, cut at `day`: what the data says today about the days up to `day`.

    Not what was known on `day`: values revised after it are already in, so a replay built on
    this is optimistic. Use `as_of` when snapshots from that time exist.
    """
    latest = latest_vintage(df, keys, vintage_col)
    out = latest[latest["date"] <= pd.Timestamp(day)].reset_index(drop=True)
    if out.empty:
        raise ValueError(f"No data on or before {day}")
    return out


def complete_calendar(
    df: pd.DataFrame,
    value_cols: Iterable[str],
    id_col: str = "portid",
    date_col: str = "date",
    name_col: str = "portname",
) -> pd.DataFrame:
    """One row per chokepoint and day between its first and last date.

    Missing days stay NaN (unknown is not zero) and are flagged in `is_missing`.
    """
    value_cols = list(value_cols)
    parts = []
    for pid, group in df.groupby(id_col, sort=True):
        if group[date_col].duplicated().any():
            raise ValueError(f"Duplicated dates for {pid}: take one vintage first")
        days = pd.date_range(group[date_col].min(), group[date_col].max(), freq="D", name=date_col)
        part = group.set_index(date_col)[value_cols].reindex(days).astype("float64").reset_index()
        part[id_col] = pid
        if name_col in group.columns:
            part[name_col] = group.sort_values(date_col)[name_col].dropna().iloc[-1]
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["is_missing"] = out[value_cols].isna().all(axis=1)
    lead = [c for c in (id_col, name_col) if c in out.columns]
    return out[[*lead, date_col, *value_cols, "is_missing"]]


def to_long(df: pd.DataFrame, metrics: Iterable[str]) -> pd.DataFrame:
    """portid, portname, metric, date, value."""
    present = [m for m in metrics if m in df.columns]
    return df.melt(
        id_vars=["portid", "portname", "date"], value_vars=present,
        var_name="metric", value_name="value",
    )


def episode_mask(
    dates: pd.DatetimeIndex, portname: str, episodes: tuple[Episode, ...] = EPISODES
) -> np.ndarray:
    mask = np.zeros(len(dates), dtype=bool)
    for e in episodes:
        if e.portname != portname:
            continue
        end = pd.Timestamp(e.end) if e.end else dates.max()
        mask |= (dates >= pd.Timestamp(e.start)) & (dates <= end)
    return mask


def publication_lag(bronze: pd.DataFrame) -> pd.DataFrame:
    """Per snapshot: last day published and how many days behind it was."""
    out = (
        bronze.groupby("snapshot_date", as_index=False)
        .agg(last_date=("date", "max"), rows=("date", "size"))
        .sort_values("snapshot_date")
    )
    out["publication_lag_days"] = (out["snapshot_date"] - out["last_date"]).dt.days
    return out


def revision_profile(bronze: pd.DataFrame, metric: str = "capacity") -> pd.DataFrame:
    """How much a published day still changes, by its age when published.

    For every (portid, date) the final value is the one in the latest snapshot. Each earlier
    snapshot gives an observation of the relative revision still to come at that age.
    Answers: after how many days can a published value be trusted?
    """
    cols = ["portid", "date", "snapshot_date", metric]
    final = latest_vintage(bronze[cols]).rename(columns={metric: "final", "snapshot_date": "final_snapshot"})
    obs = bronze[cols].merge(final, on=["portid", "date"])
    obs = obs[obs["snapshot_date"] < obs["final_snapshot"]]
    if obs.empty:
        return pd.DataFrame(columns=["age_bucket", "n", "median_abs_rev", "p90_abs_rev", "share_within_1pct"])
    obs = obs.assign(
        age_days=(obs["snapshot_date"] - obs["date"]).dt.days,
        abs_rev=(obs[metric] - obs["final"]).abs() / obs["final"].where(obs["final"] > 0),
    )
    obs["age_bucket"] = pd.cut(obs["age_days"], AGE_BUCKETS, right=False, labels=AGE_LABELS)
    return (
        obs.groupby("age_bucket", observed=True)["abs_rev"]
        .agg(
            n="count",
            median_abs_rev="median",
            p90_abs_rev=lambda s: s.quantile(0.9),
            share_within_1pct=lambda s: (s.dropna() <= 0.01).mean(),
        )
        .reset_index()
    )
