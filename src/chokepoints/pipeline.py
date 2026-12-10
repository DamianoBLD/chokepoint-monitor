"""End-to-end run on local snapshots: the same steps the Databricks job runs.

    python -m chokepoints.pipeline --raw-dir data/raw --out-dir data/gold
    python -m chokepoints.pipeline --raw-dir data/raw --out-dir data/replay --as-of 2026-03-10

`--as-of` replays the monitor with only the snapshots published up to that day.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import SeriesModel
from .calibration import Band, calibrate
from .config import EPISODES, METRICS, PRIMARY_METRIC, Settings, check_portnames
from .corridors import corridor_balance
from .evaluation import alerts_outside_episodes, detection_experiment, detection_summary
from .monitor import monitor_chokepoint, summarise_spells
from .prep import (
    as_of,
    complete_calendar,
    episode_mask,
    latest_vintage,
    publication_lag,
    read_snapshots,
    revision_profile,
)
from .report import weekly_brief

log = logging.getLogger("chokepoints")

Models = dict[str, dict[str, SeriesModel]]


def silver_from_bronze(bronze: pd.DataFrame, as_of_date: str | None = None) -> pd.DataFrame:
    snap = as_of(bronze, as_of_date) if as_of_date else latest_vintage(bronze)
    metrics = [m for m in METRICS if m in snap.columns]
    return complete_calendar(snap, metrics)


def build_models(silver: pd.DataFrame, settings: Settings, metrics=METRICS) -> Models:
    models: Models = {}
    for portid, g in silver.groupby("portid", sort=True):
        g = g.sort_values("date")
        dates = pd.DatetimeIndex(g["date"])
        name = str(g["portname"].iloc[-1])
        models[str(portid)] = {
            m: SeriesModel(str(portid), name, m, dates, g[m].to_numpy(dtype=float), settings)
            for m in metrics if m in g.columns
        }
    return models


def build_masks(models: Models) -> dict[str, np.ndarray]:
    return {
        pid: episode_mask(series[PRIMARY_METRIC].dates, series[PRIMARY_METRIC].portname, EPISODES)
        for pid, series in models.items()
    }


def run_calibration(models: Models, masks, settings: Settings):
    flat = [m for series in models.values() for m in series.values()]
    excluded = {(m.portid, m.metric): masks[m.portid] for m in flat}
    return calibrate(flat, excluded, settings)


def run_monitor(models: Models, masks, band: Band, settings: Settings):
    daily, spells = [], []
    for pid, series in models.items():
        d, s = monitor_chokepoint(series, band, masks[pid], settings)
        daily.append(d)
        spells.append(s)
    daily_df = pd.concat([d for d in daily if not d.empty], ignore_index=True)
    spells_df = pd.concat([s for s in spells if not s.empty], ignore_index=True) if any(
        not s.empty for s in spells) else spells[0]
    return daily_df, summarise_spells(spells_df, daily_df)


def run(
    raw_dir: str | Path,
    out_dir: str | Path,
    as_of_date: str | None = None,
    detection: bool = True,
    settings: Settings | None = None,
) -> dict[str, pd.DataFrame]:
    settings = settings or Settings()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()

    bronze = read_snapshots(raw_dir)
    if as_of_date:
        bronze = bronze[bronze["snapshot_date"] <= pd.Timestamp(as_of_date)]
    silver = silver_from_bronze(bronze, as_of_date)
    check_portnames(set(silver["portname"].unique()))
    log.info("silver: %d rows, %d chokepoints, %s to %s", len(silver), silver["portid"].nunique(),
             silver["date"].min().date(), silver["date"].max().date())

    models = build_models(silver, settings)
    masks = build_masks(models)
    calib, backtest = run_calibration(models, masks, settings)
    log.info("calibration done (%.0fs)", time.perf_counter() - clock)
    band = Band(calib)
    daily, spells = run_monitor(models, masks, band, settings)
    log.info("monitor done (%.0fs)", time.perf_counter() - clock)
    corridors = corridor_balance(daily, band, settings, models, masks, spells)

    lag = publication_lag(bronze)
    tables = {
        "monitor_daily": daily,
        "spells": spells,
        "corridor_balance": corridors,
        "calibration": calib,
        "backtest_metrics": backtest,
        "alerts_outside_episodes": alerts_outside_episodes(spells, daily),
        "publication_lag": lag,
        "revisions": revision_profile(bronze, PRIMARY_METRIC),
    }
    if detection:
        primaries = {pid: s[PRIMARY_METRIC] for pid, s in models.items()}
        trials = detection_experiment(primaries, masks, band, settings)
        tables["detection_trials"] = trials
        tables["detection_summary"] = detection_summary(
            trials, float(lag["publication_lag_days"].median()))
        log.info("detection experiment done (%.0fs)", time.perf_counter() - clock)

    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    (out / "weekly_brief.md").write_text(weekly_brief(tables))
    log.info("written to %s (%.0fs)", out, time.perf_counter() - clock)
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/gold")
    parser.add_argument("--as-of", default=None, help="YYYY-MM-DD: use only snapshots up to this day")
    parser.add_argument("--no-detection", action="store_true", help="skip the synthetic-shock experiment")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.raw_dir, args.out_dir, args.as_of, detection=not args.no_detection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
