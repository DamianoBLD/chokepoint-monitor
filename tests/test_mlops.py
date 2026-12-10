"""The production cycle end to end on synthetic data: validate, train both kinds, register,
promote, score from the registry, health checks, report."""
import json

import numpy as np
import pandas as pd
import pytest

from chokepoints import cli
from chokepoints.boost import BoostParams
from chokepoints.config import PromotionRule, Runtime
from chokepoints.health import health_checks
from chokepoints.mlops import champion_version, compare, latest_versions
from chokepoints.portwatch import save_snapshot
from synthetic import make_latest, make_snapshots


@pytest.fixture(scope="module")
def cycle(tmp_path_factory):
    root = tmp_path_factory.mktemp("prod")
    rt = Runtime(data_dir=str(root / "data"), tracking_uri=f"sqlite:///{(root / 'data' / 'mlflow.db').as_posix()}")
    snap = make_snapshots(make_latest(), ["2026-12-07"])[0]
    save_snapshot(snap.drop(columns="snapshot_date"), rt.raw, snap["snapshot_date"].iloc[0].date())
    cli.validate_stage(rt)
    trained = cli.train_stage(rt, detection=False, boost_params=BoostParams(n_estimators=30, refit_months=12))
    decision = cli.promote_stage(rt)
    tables = cli.score_stage(rt)
    health = cli.health_stage(rt)
    report = cli.report_stage(rt)
    return rt, trained, decision, tables, health, report


def test_both_kinds_are_registered_and_one_is_champion(cycle):
    rt, trained, decision, *_ = cycle
    assert {t["kind"] for t in trained} == {"harmonic", "lightgbm"}
    assert set(latest_versions(rt)) == {"harmonic", "lightgbm"}
    champion = champion_version(rt)
    assert champion.version == decision["champion"]
    assert decision["challengers"] and all("checks" in c for c in decision["challengers"])
    assert json.loads((rt.gold / "promotion.json").read_text())["champion"] == decision["champion"]


def test_scoring_comes_from_the_registered_champion(cycle):
    rt, _, decision, tables, *_ = cycle
    info = tables["run_info"].iloc[0]
    assert info["mode"] == "production" and str(info["model_version"]) == str(decision["champion"])
    d = tables["monitor_daily"]
    last = d[(d["metric"] == "capacity") & (d["date"] == d["date"].max())].set_index("portname")
    assert last.loc["Strait of Hormuz", "status"] == "critical"
    assert {"network_response", "network_edges", "corridor_balance"} <= set(tables)


def test_health_and_report(cycle):
    rt, *_, health, report = cycle
    assert health["status"] in {"OK", "WARN", "FAIL"}
    assert (rt.gold / "health.parquet").exists() and (report / "weekly_brief.md").exists()


def _bt(wape, cov, score):
    return pd.DataFrame({"metric": "capacity", "bucket": [0, 2, 4] * 2, "wape": wape,
                         "coverage_95": cov, "interval_score_95": score})


def test_promotion_rule():
    champion = _bt(0.10, 0.95, 0.30)
    better = _bt(0.08, 0.95, 0.25)
    assert compare(champion, better, PromotionRule())["promote"]
    slightly = _bt(0.097, 0.95, 0.25)  # 3% better: not enough
    assert not compare(champion, slightly, PromotionRule())["promote"]
    overconfident = _bt(0.08, 0.85, 0.25)  # sharper but the band no longer covers
    assert not compare(champion, overconfident, PromotionRule())["promote"]


def test_low_band_coverage_asks_for_a_retrain():
    days = pd.date_range("2026-01-01", periods=70)
    daily = pd.DataFrame({
        "portid": "cp1", "portname": "A", "metric": "capacity", "date": days, "observed": 1.0,
        "observed_7d": 150.0, "band_lo_7d": 90.0, "band_hi_7d": 110.0, "log_ratio_7d": np.log(1.5),
        "regime": "rolling", "horizon_days": 9,
    })
    lag = pd.DataFrame({"snapshot_date": [pd.Timestamp("2026-03-15")], "publication_lag_days": [5]})
    calib = pd.DataFrame()
    table, summary = health_checks(daily, calib, lag, pd.Timestamp("2026-03-16"))
    assert table.set_index("check").loc["band_coverage_95_recent", "status"] == "FAIL"
    assert summary["retrain"]
