"""Spark side of the pipeline: the bronze table grows by one full copy of the dataset per
snapshot (tens of millions of rows after a year of daily snapshots), so vintage logic and
revision statistics run in Spark. Everything downstream works on one vintage (~70k rows)
and runs in pandas. Semantics match `prep.py`; tests check parity.
"""
from __future__ import annotations

from collections.abc import Sequence

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

KEYS = ("portid", "date")
AGE_BUCKETS = ((0, 7, "0-6"), (7, 14, "7-13"), (14, 28, "14-27"), (28, 56, "28-55"), (56, 100_000, "56+"))


def snapshot_date_from_file(file_col: str = "source_file") -> Column:
    """The YYYY-MM-DD snapshot date written in the file name."""
    return F.to_date(F.regexp_extract(F.col(file_col), r"(\d{4}-\d{2}-\d{2})", 1))


def latest_vintage(
    df: DataFrame, keys: Sequence[str] = KEYS, vintage_col: str = "snapshot_date"
) -> DataFrame:
    """For each key, the row from the most recent snapshot (ties: highest ObjectId)."""
    order = [F.col(vintage_col).desc()]
    if "ObjectId" in df.columns:
        order.append(F.col("ObjectId").desc())
    w = Window.partitionBy(*keys).orderBy(*order)
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")


def as_of(
    df: DataFrame, as_of_date: str, keys: Sequence[str] = KEYS, vintage_col: str = "snapshot_date"
) -> DataFrame:
    """The data exactly as it was known on `as_of_date`."""
    known = df.filter(F.col(vintage_col) <= F.lit(as_of_date).cast("date"))
    return latest_vintage(known, keys, vintage_col)


def publication_lag(bronze: DataFrame) -> DataFrame:
    return (
        bronze.groupBy("snapshot_date")
        .agg(F.max("date").alias("last_date"), F.count("*").alias("rows"))
        .withColumn("publication_lag_days", F.datediff("snapshot_date", "last_date"))
        .orderBy("snapshot_date")
    )


def revision_profile(bronze: DataFrame, metric: str = "capacity") -> DataFrame:
    """Relative revision still to come, by the age of a day when it was published."""
    final = (
        latest_vintage(bronze.select("portid", "date", "snapshot_date", metric))
        .withColumnRenamed(metric, "final")
        .withColumnRenamed("snapshot_date", "final_snapshot")
    )
    obs = (
        bronze.select("portid", "date", "snapshot_date", metric)
        .join(final, ["portid", "date"])
        .filter(F.col("snapshot_date") < F.col("final_snapshot"))
        .withColumn("age_days", F.datediff("snapshot_date", "date"))
        .withColumn(
            "abs_rev",
            F.when(F.col("final") > 0, F.abs(F.col(metric) - F.col("final")) / F.col("final")),
        )
    )
    bucket, order = None, None
    for i, (lo, hi, label) in enumerate(AGE_BUCKETS):
        cond = (F.col("age_days") >= lo) & (F.col("age_days") < hi)
        bucket = F.when(cond, label) if bucket is None else bucket.when(cond, label)
        order = F.when(cond, i) if order is None else order.when(cond, i)
    return (
        obs.withColumn("age_bucket", bucket)
        .withColumn("_order", order)
        .groupBy("_order", "age_bucket")
        .agg(
            F.count("abs_rev").alias("n"),
            F.percentile_approx("abs_rev", 0.5, 10_000).alias("median_abs_rev"),
            F.percentile_approx("abs_rev", 0.9, 10_000).alias("p90_abs_rev"),
            F.avg(F.when(F.col("abs_rev").isNotNull(), (F.col("abs_rev") <= 0.01).cast("double")))
            .alias("share_within_1pct"),
        )
        .orderBy("_order")
        .drop("_order")
    )


def quality_report(silver: DataFrame, count_cols: Sequence[str]) -> dict[str, int]:
    """Checks that must hold before anything downstream runs."""
    dupes = silver.groupBy("portid", "date").count().filter("count > 1").count()
    negatives = silver.filter(" OR ".join(f"{c} < 0" for c in count_cols)).count()
    null_keys = silver.filter(F.col("portid").isNull() | F.col("date").isNull()).count()
    return {"duplicated_keys": dupes, "negative_rows": negatives, "null_keys": null_keys}
