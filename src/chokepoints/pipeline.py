"""The monitor's building blocks, and an all-in-one run for experiments and replays.

    python -m chokepoints.pipeline --raw-dir data/raw --out-dir data/gold
    python -m chokepoints.pipeline --raw-dir data/raw --out-dir data/gold --model lightgbm
    python -m chokepoints.pipeline --raw-dir data/raw --out-dir data/replay --as-of 2027-03-10
    python -m chokepoints.pipeline --raw-dir data/raw --out-dir data/replay --truncate-at 2026-03-15

Production goes through the staged CLI (`chokepoints daily`, `chokepoints monthly`), which
trains, registers and promotes models in MLflow. This module trains and scores in one go,
without the registry.

`--as-of` replays the monitor with only the snapshots published up to that day: a true
point-in-time replay, possible only once snapshots from that time exist.

`--truncate-at` takes the latest snapshot and cuts it at that day. It shows what the monitor
would have said with the data as it is known today about the days up to then, so it is
optimistic: revisions published after that day are already in, and no publication lag is
applied. Every output of such a run says so.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import SeriesModel
from .boost import BoostParams, GlobalBoost
from .calibration import Band, calibrate
from .config import EPISODES, METRICS, PRIMARY_METRIC, Settings, check_portnames
from .corridors import corridor_balance
from .evaluation import alerts_outside_episodes, detection_experiment, detection_summary
from .monitor import monitor_chokepoint, summarise_spells
from .network import network_tables
from .prep import as_of, complete_calendar, episode_mask, latest_vintage, truncate_at
from .report import weekly_brief
from .warehouse import SnapshotStore

log = logging.getLogger("chokepoints")

Models = dict[str, dict[str, SeriesModel]]
KINDS = ("harmonic", "lightgbm")

TRUNCATION_NOTE = (
    "Optimistic replay: latest snapshot cut at {day}. Revisions published after {day} are "
    "already in and no publication lag is applied, so this is better than what the monitor "
    "could have known on that day."
)


# ----------------------------------------------------------------------------- silver
def _silver(snap: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in METRICS if m in snap.columns]
    return complete_calendar(snap, metrics)


def silver_from_store(store: SnapshotStore, as_of_date: str | None = None,
                      truncate_day: str | None = None) -> pd.DataFrame:
    if as_of_date and truncate_day:
        raise ValueError("Use either as_of_date or truncate_day, not both")
    if truncate_day:
        return _silver(store.truncate_at(truncate_day))
    if as_of_date:
        return _silver(store.as_of(as_of_date))
    return _silver(store.latest())


def silver_from_bronze(bronze: pd.DataFrame, as_of_date: str | None = None,
                       truncate_day: str | None = None) -> pd.DataFrame:
    """Same as `silver_from_store`, for a bronze table already in memory."""
    if as_of_date and truncate_day:
        raise ValueError("Use either as_of_date or truncate_day, not both")
    if truncate_day:
        return _silver(truncate_at(bronze, truncate_day))
    if as_of_date:
        return _silver(as_of(bronze, as_of_date))
    return _silver(latest_vintage(bronze))


def run_info(snapshots: list, as_of_date: str | None, truncate_day: str | None, kind: str) -> dict:
    info = {"mode": "latest", "model": kind, "point_in_time": False, "note": "",
            "snapshots_used": [str(pd.Timestamp(s).date()) for s in snapshots]}
    if as_of_date:
        info |= {"mode": "as_of", "as_of": as_of_date, "point_in_time": True}
    if truncate_day:
        info |= {"mode": "truncate_at", "truncate_at": truncate_day,
                 "note": TRUNCATION_NOTE.format(day=truncate_day)}
    return info


# ----------------------------------------------------------------------------- models
def build_models(silver: pd.DataFrame, settings: Settings, metrics=METRICS,
                 booster: GlobalBoost | None = None) -> Models:
    models: Models = {}
    for portid, g in silver.groupby("portid", sort=True):
        g = g.sort_values("date")
        dates = pd.DatetimeIndex(g["date"])
        name = str(g["portname"].iloc[-1])
        series = {
            m: SeriesModel(str(portid), name, m, dates, g[m].to_numpy(dtype=float), settings)
            for m in metrics if m in g.columns
        }
        models[str(portid)] = {m: booster.wrap(s) for m, s in series.items()} if booster else series
    return models


def build_masks(models: Models) -> dict[str, np.ndarray]:
    return {
        pid: episode_mask(series[PRIMARY_METRIC].dates, series[PRIMARY_METRIC].portname, EPISODES)
        for pid, series in models.items()
    }


def excluded_by_series(models: Models, masks) -> dict:
    return {(m.portid, m.metric): masks[m.portid] for s in models.values() for m in s.values()}


def run_calibration(models: Models, masks, settings: Settings):
    flat = [m for series in models.values() for m in series.values()]
    return calibrate(flat, excluded_by_series(models, masks), settings)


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


@dataclass
class Candidate:
    """A trained baseline: what the registry stores and the promotion rule compares."""

    kind: str
    settings: Settings
    calibration: pd.DataFrame
    backtest: pd.DataFrame
    detection_trials: pd.DataFrame = field(default_factory=pd.DataFrame)
    booster: GlobalBoost | None = None


def fit_candidate(kind: str, silver: pd.DataFrame, settings: Settings,
                  boost_params: BoostParams | None = None, detection: bool = True) -> Candidate:
    if kind not in KINDS:
        raise ValueError(f"Unknown model kind {kind!r}; expected one of {KINDS}")
    clock = time.perf_counter()
    base = build_models(silver, settings)
    masks = build_masks(base)
    booster = None
    if kind == "lightgbm":
        flat = [m for s in base.values() for m in s.values()]
        booster = GlobalBoost(boost_params).fit(flat, excluded_by_series(base, masks))
        log.info("lightgbm: %d boosters trained (%.0fs)", len(booster.boosters), time.perf_counter() - clock)
    models = build_models(silver, settings, booster=booster) if booster else base
    calib, backtest = run_calibration(models, masks, settings)
    log.info("%s: backtest and calibration done (%.0fs)", kind, time.perf_counter() - clock)
    trials = pd.DataFrame()
    if detection:
        primaries = {pid: s[PRIMARY_METRIC] for pid, s in models.items()}
        trials = detection_experiment(primaries, masks, Band(calib), settings)
        log.info("%s: detection experiment done (%.0fs)", kind, time.perf_counter() - clock)
    return Candidate(kind, settings, calib, backtest, trials, booster)


def score_tables(silver: pd.DataFrame, candidate: Candidate) -> dict[str, pd.DataFrame]:
    """Everything the monitor publishes, from one vintage and one trained baseline."""
    s = candidate.settings
    models = build_models(silver, s, booster=candidate.booster)
    masks = build_masks(models)
    band = Band(candidate.calibration)
    daily, spells = run_monitor(models, masks, band, s)
    corridors = corridor_balance(daily, band, s, models, masks, spells)
    return {
        "monitor_daily": daily,
        "spells": spells,
        "corridor_balance": corridors,
        "alerts_outside_episodes": alerts_outside_episodes(spells, daily),
        **network_tables(models, masks, spells),
    }


# ----------------------------------------------------------------------------- all in one
def run(
    raw_dir: str | Path,
    out_dir: str | Path,
    as_of_date: str | None = None,
    detection: bool = True,
    settings: Settings | None = None,
    truncate_day: str | None = None,
    kind: str = "harmonic",
) -> dict[str, pd.DataFrame]:
    settings = settings or Settings()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clock = time.perf_counter()

    store = SnapshotStore(raw_dir)
    snapshots = [s for s in store.snapshots() if not as_of_date or s <= pd.Timestamp(as_of_date)]
    silver = silver_from_store(store, as_of_date, truncate_day)
    info = run_info(snapshots, as_of_date, truncate_day, kind)
    if info["note"]:
        log.warning(info["note"])
    check_portnames(set(silver["portname"].unique()))
    log.info("silver: %d rows, %d chokepoints, %s to %s", len(silver), silver["portid"].nunique(),
             silver["date"].min().date(), silver["date"].max().date())

    candidate = fit_candidate(kind, silver, settings, detection=detection)
    tables = score_tables(silver, candidate)
    log.info("monitor done (%.0fs)", time.perf_counter() - clock)

    lag = store.publication_lag()
    lag = lag[lag["snapshot_date"].isin(snapshots)].reset_index(drop=True)
    tables |= {
        "run_info": pd.DataFrame([{k: json.dumps(v) if isinstance(v, list) else v for k, v in info.items()}]),
        "calibration": candidate.calibration,
        "backtest_metrics": candidate.backtest,
        "publication_lag": lag,
        "revisions": store.revision_profile(PRIMARY_METRIC),
    }
    if detection:
        tables["detection_trials"] = candidate.detection_trials
        tables["detection_summary"] = detection_summary(
            candidate.detection_trials, float(lag["publication_lag_days"].median()))

    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    (out / "weekly_brief.md").write_text(weekly_brief(tables))
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    log.info("written to %s (%.0fs)", out, time.perf_counter() - clock)
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-dir", default="data/gold")
    parser.add_argument("--model", default="harmonic", choices=KINDS)
    when = parser.add_mutually_exclusive_group()
    when.add_argument("--as-of", default=None, help="YYYY-MM-DD: use only snapshots published up to this day")
    when.add_argument("--truncate-at", default=None,
                      help="YYYY-MM-DD: latest snapshot cut at this day (optimistic replay)")
    parser.add_argument("--no-detection", action="store_true", help="skip the synthetic-shock experiment")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.raw_dir, args.out_dir, args.as_of, detection=not args.no_detection,
        truncate_day=args.truncate_at, kind=args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
