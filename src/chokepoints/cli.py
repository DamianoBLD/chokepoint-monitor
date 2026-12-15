"""Production entry point: one command per stage, and the two schedules that chain them.

    chokepoints ingest      download today's PortWatch snapshot into data/raw
    chokepoints validate    data contract on the latest vintage, write data/silver
    chokepoints train       fit every model kind, log to MLflow, register a version each
    chokepoints promote     refresh the champion, let challengers compete under the rule
    chokepoints score       load the champion from the registry, write data/gold
    chokepoints health      production checks on what was just scored
    chokepoints report      weekly brief and charts in data/reports/<date>
    chokepoints dashboard   data for the static dashboard in docs/ (GitHub Pages)
    chokepoints daily       ingest, validate, score, health (retrain if needed), report, dashboard
    chokepoints monthly     validate, train, promote, score, health, report, dashboard

Every stage reads its inputs from disk and writes its outputs to disk, so any one of them
can be rerun alone. Paths and the MLflow store come from chokepoints.toml.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import METRICS, PRIMARY_METRIC, Runtime, Settings, check_portnames, load_runtime
from .portwatch import PortWatchError, fetch_table, require_usable, save_snapshot, snapshot_path, validate
from .prep import complete_calendar
from .report import chart_against_band, weekly_brief
from .warehouse import SnapshotStore

log = logging.getLogger("chokepoints")


class StageError(RuntimeError):
    pass


def _today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


def _write(tables: dict[str, pd.DataFrame], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(folder / f"{name}.parquet", index=False)


def _read(folder: Path, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    paths = sorted(folder.glob("*.parquet"))
    return {p.stem: pd.read_parquet(p) for p in paths if names is None or p.stem in names}


# ----------------------------------------------------------------------------- stages
def ingest(rt: Runtime, force: bool = False) -> Path:
    path = snapshot_path(rt.raw, _today())
    if path.exists() and not force:
        log.info("today's snapshot is already there: %s", path)
        return path
    for attempt in (1, 2):
        try:
            df = fetch_table()
            require_usable(df)
            break
        except PortWatchError as exc:
            log.warning("download attempt %d failed: %s", attempt, exc)
            if attempt == 2:
                raise StageError(f"PortWatch download failed: {exc}") from exc
    problems = validate(df)
    path = save_snapshot(df, rt.raw, _today(), problems=problems)
    for p in problems:
        log.warning("snapshot kept with a problem: %s", p)
    log.info("snapshot saved: %s (%d rows)", path, len(df))
    return path


def validate_stage(rt: Runtime) -> pd.DataFrame:
    store = SnapshotStore(rt.raw)
    latest = store.latest()
    require_usable(latest)
    problems = validate(latest)
    check_portnames(set(latest["portname"].unique()))
    metrics = [m for m in METRICS if m in latest.columns]
    silver = complete_calendar(latest, metrics)
    report = {
        "snapshots": [str(s.date()) for s in store.snapshots()],
        "rows": int(len(silver)), "chokepoints": int(silver["portid"].nunique()),
        "first_date": str(silver["date"].min().date()), "last_date": str(silver["date"].max().date()),
        "missing_days": int(silver["is_missing"].sum()), "problems_in_latest_vintage": problems,
    }
    rt.silver.mkdir(parents=True, exist_ok=True)
    silver.to_parquet(rt.silver / "silver.parquet", index=False)
    (rt.silver / "validation.json").write_text(json.dumps(report, indent=2))
    log.info("silver: %d rows, %d chokepoints, through %s", report["rows"], report["chokepoints"], report["last_date"])
    return silver


def _silver(rt: Runtime) -> pd.DataFrame:
    path = rt.silver / "silver.parquet"
    if not path.exists():
        raise StageError("No silver table: run `chokepoints validate` first")
    return pd.read_parquet(path)


def train_stage(rt: Runtime, kinds: tuple[str, ...] | None = None, detection: bool = True,
                boost_params=None) -> list[dict]:
    from .mlops import train

    silver = _silver(rt)
    info = json.loads((rt.silver / "validation.json").read_text())
    data_info = {"last_snapshot": info["snapshots"][-1], "data_through": info["last_date"]}
    return [train(kind, silver, rt, Settings(), boost_params=boost_params, detection=detection,
                  data_info=data_info) for kind in (kinds or rt.model_kinds)]


def promote_stage(rt: Runtime) -> dict:
    from .mlops import promote

    decision = promote(rt)
    rt.gold.mkdir(parents=True, exist_ok=True)
    (rt.gold / "promotion.json").write_text(json.dumps(decision, indent=2, default=str))
    return decision


def score_stage(rt: Runtime) -> dict[str, pd.DataFrame]:
    from .mlops import champion_version, load_champion, setup

    setup(rt)
    version = champion_version(rt)
    if version is None:
        raise StageError("No champion in the registry: run `chokepoints monthly` once")
    model = load_champion(rt)
    tables = model.score(_silver(rt))
    store = SnapshotStore(rt.raw)
    tables |= {
        "calibration": model.calibration,
        "publication_lag": store.publication_lag(),
        "revisions": store.revision_profile(PRIMARY_METRIC),
        "run_info": pd.DataFrame([{"mode": "production", "model": model.kind, "model_version": version.version,
                                   "scored_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                                   "note": ""}]),
    }
    _write(tables, rt.gold)
    log.info("scored with %s version %s (%s)", "champion", version.version, model.kind)
    return tables


def health_stage(rt: Runtime) -> dict:
    from .health import health_checks

    t = _read(rt.gold, ["monitor_daily", "calibration", "publication_lag"])
    table, summary = health_checks(t["monitor_daily"], t["calibration"], t["publication_lag"], pd.Timestamp(_today()))
    table.to_parquet(rt.gold / "health.parquet", index=False)
    (rt.gold / "health.json").write_text(json.dumps(summary, indent=2))
    for r in table.itertuples():
        log.info("health %-34s %-5s value=%s threshold=%s", r.check, r.status, r.value, r.threshold)
    return summary


def report_stage(rt: Runtime) -> Path:
    t = _read(rt.gold)
    out = rt.reports / str(_today())
    out.mkdir(parents=True, exist_ok=True)
    (out / "weekly_brief.md").write_text(weekly_brief(t))
    daily = t["monitor_daily"]
    focus = daily.loc[(daily["metric"] == PRIMARY_METRIC) & (daily["date"] == daily["date"].max())]
    flagged = focus.loc[focus["status"].isin(["critical", "severe", "degraded", "surge"]), "portname"].tolist()
    if flagged:
        since = str((daily["date"].max() - pd.Timedelta(days=365)).date())
        chart_against_band(daily, [(name, None, None) for name in flagged[:6]], since,
                           out / "flagged_chokepoints.png", "Source: IMF PortWatch. Transit trade volume.")
    log.info("report written to %s", out)
    return out


def dashboard_stage(rt: Runtime) -> Path:
    from .dashboard import build

    if not (rt.gold / "monitor_daily.parquet").exists():
        raise StageError("no gold tables yet: run `chokepoints score` first")
    return build(rt.gold, rt.site, Path(rt.data_dir) / "routes.parquet")


def daily(rt: Runtime) -> int:
    ingest(rt)
    validate_stage(rt)
    from .mlops import champion_version, setup

    setup(rt)
    if champion_version(rt) is None:
        log.info("no champion yet: running the monthly cycle first")
        return monthly(rt)
    score_stage(rt)
    summary = health_stage(rt)
    if summary["retrain"]:
        log.warning("health checks ask for a retrain")
        train_stage(rt)
        promote_stage(rt)
        score_stage(rt)
        summary = health_stage(rt)
    report_stage(rt)
    dashboard_stage(rt)
    return 1 if summary["blocking"] else 0


def monthly(rt: Runtime) -> int:
    validate_stage(rt)
    train_stage(rt)
    promote_stage(rt)
    score_stage(rt)
    summary = health_stage(rt)
    report_stage(rt)
    dashboard_stage(rt)
    return 1 if summary["blocking"] else 0


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chokepoints", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="chokepoints.toml")
    parser.add_argument("--log-file", default=None, help="also append the log to this file")
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("--force", action="store_true", help="download even if today's snapshot exists")
    sub.add_parser("validate")
    p = sub.add_parser("train")
    p.add_argument("--kind", action="append", help="model kind (repeatable); default: all in the config")
    p.add_argument("--no-detection", action="store_true")
    for name in ("promote", "score", "health", "report", "dashboard", "daily", "monthly"):
        sub.add_parser(name)
    args = parser.parse_args(argv)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers)
    rt = load_runtime(args.config)
    try:
        if args.stage == "ingest":
            ingest(rt, args.force)
        elif args.stage == "validate":
            validate_stage(rt)
        elif args.stage == "train":
            train_stage(rt, tuple(args.kind) if args.kind else None, not args.no_detection)
        elif args.stage == "promote":
            promote_stage(rt)
        elif args.stage == "score":
            score_stage(rt)
        elif args.stage == "health":
            return 0 if health_stage(rt)["status"] != "FAIL" else 1
        elif args.stage == "report":
            report_stage(rt)
        elif args.stage == "dashboard":
            dashboard_stage(rt)
        elif args.stage == "daily":
            return daily(rt)
        elif args.stage == "monthly":
            return monthly(rt)
    except StageError as exc:
        log.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
