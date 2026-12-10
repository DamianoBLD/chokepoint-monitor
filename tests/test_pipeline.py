"""End to end on synthetic snapshots whose disruptions are known (see synthetic.py)."""
import pandas as pd
import pytest

from chokepoints.pipeline import main, run, silver_from_bronze
from chokepoints.portwatch import save_snapshot
from synthetic import CAPE_CAPTURE, RED_SEA_DIVERTED, make_latest, make_snapshots


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    for snap in make_snapshots(make_latest(), ["2026-11-23", "2026-11-30", "2026-12-07"]):
        save_snapshot(snap.drop(columns="snapshot_date"), folder, snap["snapshot_date"].iloc[0].date())
    return folder


@pytest.fixture(scope="module")
def tables(raw, tmp_path_factory):
    return run(raw, tmp_path_factory.mktemp("gold"), detection=False)


@pytest.fixture(scope="module")
def truncated(raw, tmp_path_factory):
    out = tmp_path_factory.mktemp("replay")
    return out, run(raw, out, detection=False, truncate_day="2024-01-31")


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


def test_truncated_replay_stops_at_the_day_and_says_it_is_optimistic(truncated):
    out, t = truncated
    assert t["monitor_daily"]["date"].max() == pd.Timestamp("2024-01-31")
    assert t["run_info"].iloc[0]["mode"] == "truncate_at"
    assert "Optimistic replay" in (out / "weekly_brief.md").read_text()
    assert '"truncate_at": "2024-01-31"' in (out / "run_info.json").read_text()
    spells = t["spells"].set_index("portname")
    assert spells.loc["Bab el-Mandeb Strait", "start_date"] == pd.Timestamp("2023-11-19")
    assert spells.loc["Bab el-Mandeb Strait", "ongoing"]


def test_as_of_and_truncate_at_are_exclusive(raw):
    with pytest.raises(SystemExit):
        main(["--raw-dir", str(raw), "--as-of", "2026-12-01", "--truncate-at", "2024-01-31"])
    with pytest.raises(ValueError, match="not both"):
        silver_from_bronze(pd.DataFrame(), "2026-12-01", "2024-01-31")


def test_as_of_before_the_first_snapshot_fails(raw, tmp_path):
    with pytest.raises(ValueError, match="No snapshot on or before"):
        run(raw, tmp_path, as_of_date="2026-03-10", detection=False)


def test_network_finds_the_red_sea_edges(tables):
    r = tables["network_response"]
    red = r[r["event"] == "red_sea"].set_index("portname")
    assert red.loc["Cape of Good Hope", "edge"] == "substitute"
    assert {red.loc["Bab el-Mandeb Strait", "edge"], red.loc["Suez Canal", "edge"]} <= {"source", "co-disrupted"}
    assert red.loc["Malacca Strait", "edge"] == "none"
