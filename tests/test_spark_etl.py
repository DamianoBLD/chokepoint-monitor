"""Spark and pandas implementations must agree."""
import datetime as dt

import pandas as pd
import pytest

from chokepoints import prep

pytest.importorskip("pyspark")
from chokepoints import spark_etl  # noqa: E402

D = dt.date.fromisoformat


def rows():
    return [
        # portid, date, capacity, snapshot_date
        ("cp1", D("2024-01-01"), 10.0, D("2024-01-05")),
        ("cp1", D("2024-01-02"), 12.0, D("2024-01-05")),
        ("cp1", D("2024-01-02"), 15.0, D("2024-01-09")),
        ("cp1", D("2024-01-03"), 18.0, D("2024-01-05")),
        ("cp1", D("2024-01-03"), 20.0, D("2024-01-09")),
        ("cp2", D("2024-01-01"), 5.0, D("2024-01-05")),
        ("cp2", D("2024-01-01"), 5.0, D("2024-01-09")),
    ]


def as_pandas():
    df = pd.DataFrame(rows(), columns=["portid", "date", "capacity", "snapshot_date"])
    df["date"] = pd.to_datetime(df["date"])
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    return df


def as_dict(records):
    return {(r[0], pd.Timestamp(r[1])): r[2] for r in records}


def test_latest_vintage_and_as_of_match_pandas(spark):
    sdf = spark.createDataFrame(rows(), ["portid", "date", "capacity", "snapshot_date"])
    pdf = as_pandas()
    for spark_out, pandas_out in [
        (spark_etl.latest_vintage(sdf), prep.latest_vintage(pdf)),
        (spark_etl.as_of(sdf, "2024-01-06"), prep.as_of(pdf, "2024-01-06")),
    ]:
        got = as_dict(spark_out.select("portid", "date", "capacity").collect())
        want = as_dict(pandas_out[["portid", "date", "capacity"]].itertuples(index=False))
        assert got == want


def test_revision_profile_matches_pandas(spark):
    sdf = spark.createDataFrame(rows(), ["portid", "date", "capacity", "snapshot_date"])
    got = spark_etl.revision_profile(sdf, "capacity").toPandas().set_index("age_bucket")
    want = prep.revision_profile(as_pandas(), "capacity").set_index("age_bucket")
    assert list(got.index) == list(want.index.astype(str))
    assert got["n"].tolist() == want["n"].tolist()
    # odd number of observations: exact and approximate medians coincide
    assert got["median_abs_rev"].tolist() == pytest.approx(want["median_abs_rev"].tolist())


def test_snapshot_date_from_file(spark):
    df = spark.createDataFrame([("daily_chokepoints_data_2026-12-01.parquet",)], ["source_file"])
    assert df.select(spark_etl.snapshot_date_from_file()).first()[0] == D("2026-12-01")


def test_publication_lag(spark):
    sdf = spark.createDataFrame(rows(), ["portid", "date", "capacity", "snapshot_date"])
    lag = {r["snapshot_date"]: r["publication_lag_days"] for r in spark_etl.publication_lag(sdf).collect()}
    assert lag == {D("2024-01-05"): 2, D("2024-01-09"): 6}
