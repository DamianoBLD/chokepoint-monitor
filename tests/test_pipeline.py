"""End to end on synthetic snapshots whose disruptions are known (see synthetic.py)."""
import pandas as pd
import pytest

from chokepoints.pipeline import run
from chokepoints.portwatch import save_snapshot
from synthetic import CAPE_CAPTURE, RED_SEA_DIVERTED, make_latest, make_snapshots


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    for snap in make_snapshots(make_latest(), ["2026-11-23", "2026-11-30", "2026-12-07"]):
        save_snapshot(snap.drop(columns="snapshot_date"), raw, snap["snapshot_date"].iloc[0].date())
    return run(raw, tmp_path_factory.mktemp("gold"), detection=False)


def latest_primary(tables, name):
    d = tables["monitor_daily"]
    d = d[(d["metric"] == "capacity") & (d["portname"] == name)]
    return d[d["date"] == d["date"].max()].iloc[0]


def test_current_state_of_each_chokepoint(tables):
    assert latest_primary(tables, "Strait of Hormuz")["status"] == "critical"
    assert latest_primary(tables, "Strait of Hormuz")["ratio_7d"] == pytest.approx(0.05, abs=0.03)
    assert latest_primary(tables, "Bab el-Mandeb Strait")["status"] == "severe"
    assert latest_primary(tables, "Cape of Good Hope")["status"] == "surge"
    assert latest_primary(tables, "Malacca Strait")["status"] == "normal"


def test_undeclared_disruption_is_found_and_nothing_else(tables):
    detected = tables["spells"][tables["spells"]["trigger"] == "detected"]
    assert detected["portname"].tolist() == ["Malacca Strait"]
    assert abs((detected.iloc[0]["start_date"] - pd.Timestamp("2022-05-01")).days) <= 7


def test_rerouted_share_matches_the_truth(tables):
    lost = {"tanker": 1.1e6, "container": 1.5e6, "dry_bulk": 0.8e6, "other": 0.3e6}
    diverted = {t: lost[t] * RED_SEA_DIVERTED[t] for t in lost}
    truth = sum(diverted[t] * CAPE_CAPTURE[t] for t in lost) / sum(diverted.values())
    c = tables["corridor_balance"]
    last = c[(c["metric"] == "capacity") & (c["date"] == c["date"].max())].iloc[0]
    assert last["share_p05"] <= truth <= last["share_p95"]
    assert last["rerouted_share"] == pytest.approx(truth, abs=0.05)


def test_revisions_are_measured(tables):
    rev = tables["revisions"].set_index("age_bucket")
    assert rev.loc["7-13", "median_abs_rev"] > rev.loc["28-55", "median_abs_rev"]


def test_brief_mentions_the_disruptions(tables, tmp_path):
    from chokepoints.report import weekly_brief

    brief = weekly_brief(tables)
    assert "Strait of Hormuz | critical" in brief and "red_sea" in brief
