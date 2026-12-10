"""DuckDB over the snapshot files and pandas in memory must agree."""
import pandas as pd
import pytest

from chokepoints import prep
from chokepoints.warehouse import SnapshotStore

D = pd.Timestamp
ROWS = [
    # portid, date, capacity, snapshot_date
    ("cp1", "2024-01-01", 10.0, "2024-01-05"),
    ("cp1", "2024-01-02", 12.0, "2024-01-05"),
    ("cp1", "2024-01-03", 18.0, "2024-01-05"),
    ("cp1", "2024-01-02", 15.0, "2024-01-09"),
    ("cp1", "2024-01-03", 20.0, "2024-01-09"),
    ("cp2", "2024-01-01", 5.0, "2024-01-05"),
    ("cp2", "2024-01-01", 5.0, "2024-01-09"),
]


@pytest.fixture()
def raw(tmp_path):
    df = pd.DataFrame(ROWS, columns=["portid", "date", "capacity", "snapshot_date"])
    df["date"] = pd.to_datetime(df["date"])
    for snap, g in df.groupby("snapshot_date"):
        g = g.drop(columns="snapshot_date").assign(portname="X", ObjectId=range(len(g)))
        g.to_parquet(tmp_path / f"daily_chokepoints_data_{snap}.parquet", index=False)
    return tmp_path


def values(df):
    return {(r.portid, D(r.date)): r.capacity for r in df.itertuples()}


def test_vintages_match_pandas(raw):
    store, bronze = SnapshotStore(raw), prep.read_snapshots(raw)
    assert values(store.latest()) == values(prep.latest_vintage(bronze))
    assert values(store.as_of("2024-01-06")) == values(prep.as_of(bronze, "2024-01-06"))
    assert values(store.truncate_at("2024-01-02")) == values(prep.truncate_at(bronze, "2024-01-02"))
    with pytest.raises(ValueError, match="No snapshot on or before"):
        store.as_of("2024-01-01")


def test_revision_profile_matches_pandas(raw):
    got = SnapshotStore(raw).revision_profile("capacity").set_index("age_bucket")
    want = prep.revision_profile(prep.read_snapshots(raw), "capacity").set_index("age_bucket")
    assert list(got.index) == [str(i) for i in want.index]
    for col in ("n", "median_abs_rev", "p90_abs_rev", "share_within_1pct"):
        assert got[col].tolist() == pytest.approx(want[col].tolist())


def test_publication_lag_and_snapshots(raw):
    store = SnapshotStore(raw)
    lag = store.publication_lag().set_index("snapshot_date")["publication_lag_days"].to_dict()
    assert lag == {D("2024-01-05"): 2, D("2024-01-09"): 6}
    assert store.snapshots() == [D("2024-01-05"), D("2024-01-09")]


def test_duplicates_in_a_snapshot_keep_the_last_row(tmp_path):
    pd.DataFrame({
        "ObjectId": [1, 2], "portid": ["cp1", "cp1"], "portname": ["X", "X"],
        "date": pd.to_datetime(["2024-01-01", "2024-01-01"]), "capacity": [1.0, 2.0],
    }).to_parquet(tmp_path / "daily_chokepoints_data_2024-01-05.parquet", index=False)
    assert SnapshotStore(tmp_path).latest()["capacity"].tolist() == [2.0]
