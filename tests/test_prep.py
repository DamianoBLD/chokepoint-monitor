import numpy as np
import pandas as pd
import pytest

from chokepoints.config import EPISODES, check_portnames
from chokepoints.prep import (
    as_of,
    complete_calendar,
    episode_mask,
    latest_vintage,
    read_snapshots,
    revision_profile,
    snapshot_date_from_name,
    truncate_at,
)

D = pd.Timestamp


def vintages():
    # day 2 is revised upwards in the second snapshot
    return pd.DataFrame({
        "portid": ["cp1"] * 3,
        "date": [D("2024-01-01"), D("2024-01-02"), D("2024-01-02")],
        "capacity": [10.0, 12.0, 15.0],
        "snapshot_date": [D("2024-01-05"), D("2024-01-05"), D("2024-01-09")],
    })


def test_latest_vintage_and_as_of():
    df = vintages()
    latest = latest_vintage(df).set_index("date")["capacity"]
    assert latest.to_dict() == {D("2024-01-01"): 10.0, D("2024-01-02"): 15.0}
    known_then = as_of(df, "2024-01-06").set_index("date")["capacity"]
    assert known_then[D("2024-01-02")] == 12.0  # the revision was not published yet
    with pytest.raises(ValueError):
        as_of(df, "2023-12-31")


def test_truncate_at_cuts_the_latest_vintage_and_keeps_later_revisions():
    df = vintages()
    cut = truncate_at(df, "2024-01-02").set_index("date")["capacity"]
    # day 2 carries the value revised on 9 Jan: optimistic for a replay of 2 Jan
    assert cut.to_dict() == {D("2024-01-01"): 10.0, D("2024-01-02"): 15.0}
    assert list(truncate_at(df, "2024-01-01")["date"]) == [D("2024-01-01")]
    with pytest.raises(ValueError, match="No data"):
        truncate_at(df, "2023-12-31")


def test_complete_calendar_keeps_gaps_unknown():
    df = pd.DataFrame({
        "portid": ["cp1", "cp1"], "portname": ["Suez Canal"] * 2,
        "date": [D("2024-01-01"), D("2024-01-04")], "capacity": [10, 13],
    })
    out = complete_calendar(df, ["capacity"])
    assert list(out["date"]) == list(pd.date_range("2024-01-01", "2024-01-04"))
    assert out["capacity"].isna().tolist() == [False, True, True, False]
    assert out["is_missing"].tolist() == [False, True, True, False]
    assert (out["portname"] == "Suez Canal").all()


def test_complete_calendar_refuses_two_vintages():
    df = pd.concat([vintages().assign(portname="A")])
    with pytest.raises(ValueError, match="one vintage"):
        complete_calendar(df, ["capacity"])


def test_revision_profile_measures_revisions_still_to_come():
    prof = revision_profile(vintages(), "capacity").set_index("age_bucket")
    # day 2 published at age 3 with 12, final 15: 20% still to come
    assert prof.loc["0-6", "n"] == 1
    assert prof.loc["0-6", "median_abs_rev"] == pytest.approx(0.2)


def test_duplicates_within_a_snapshot_keep_the_last_row(tmp_path):
    df = pd.DataFrame({
        "ObjectId": [1, 2, 3], "portid": ["cp1"] * 3, "portname": ["A"] * 3,
        "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]), "capacity": [1.0, 2.0, 3.0],
    })
    df.to_parquet(tmp_path / "daily_chokepoints_data_2024-01-05.parquet", index=False)
    out = read_snapshots(tmp_path)
    assert len(out) == 2 and out.loc[out["date"] == D("2024-01-01"), "capacity"].item() == 2.0


def test_snapshot_date_is_read_from_file_name():
    assert snapshot_date_from_name("x/daily_chokepoints_data_2026-12-01.parquet") == D("2026-12-01")


def test_open_episode_runs_to_the_end_of_the_data():
    dates = pd.date_range("2026-02-20", "2026-03-10")
    mask = episode_mask(dates, "Strait of Hormuz", EPISODES)
    assert not mask[dates < "2026-02-28"].any() and mask[dates >= "2026-02-28"].all()
    assert not episode_mask(dates, "Malacca Strait", EPISODES).any()


def test_config_names_must_exist_in_data():
    with pytest.raises(ValueError, match="Strait of Hormuz"):
        check_portnames({"Suez Canal", "Panama Canal", "Bab el-Mandeb Strait", "Cape of Good Hope"})
    assert np.all(True)
