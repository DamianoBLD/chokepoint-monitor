# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Ingest: bronze, silver, data quality, revisions
# MAGIC
# MAGIC **Input:** PortWatch snapshots `daily_chokepoints_data_YYYY-MM-DD.parquet` in a Unity Catalog volume,
# MAGIC written every day by the `snapshot` GitHub Actions workflow (or uploaded by hand).
# MAGIC
# MAGIC **Output, in `<catalog>.<schema>`:**
# MAGIC - `bronze_chokepoints_daily`: every snapshot, with its snapshot date. Revisions are kept: the files are the immutable record.
# MAGIC - `silver_chokepoints_daily`: latest vintage per chokepoint and day, on a complete daily calendar (missing days are null, not zero).
# MAGIC - `ops_publication_lag`: how many days behind each snapshot was.
# MAGIC - `ops_revisions`: how much a published day still changes, by its age. Tells when a value can be trusted.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "chokepoints")
dbutils.widgets.text("volume", "raw")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("volume")
fq = f"{catalog}.{schema}"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {fq}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {fq}.{volume}")
raw_dir = f"/Volumes/{catalog}/{schema}/{volume}"

# COMMAND ----------

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

import pandas as pd
from pyspark.sql import functions as F

from chokepoints.config import METRICS, check_portnames
from chokepoints.prep import complete_calendar
from chokepoints.spark_etl import (
    latest_vintage,
    publication_lag,
    quality_report,
    revision_profile,
    snapshot_date_from_file,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze

# COMMAND ----------

bronze = (
    spark.read.option("mergeSchema", "true")
    .parquet(f"{raw_dir}/daily_chokepoints_data_*.parquet")
    .withColumn("source_file", F.col("_metadata.file_name"))
    .withColumn("snapshot_date", snapshot_date_from_file("source_file"))
    .withColumn("date", F.to_date("date"))
)
bronze.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{fq}.bronze_chokepoints_daily")
bronze = spark.table(f"{fq}.bronze_chokepoints_daily")
display(bronze.groupBy("snapshot_date").count().orderBy(F.desc("snapshot_date")).limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver
# MAGIC One vintage is ~70k rows: the calendar completion runs in pandas with the same function used locally and in tests.

# COMMAND ----------

count_cols = [c for c in bronze.columns if c.startswith(("n_", "capacity"))]
missing_metrics = [m for m in METRICS if m not in count_cols]
assert not missing_metrics, f"PortWatch schema changed, missing: {missing_metrics}"

latest = latest_vintage(bronze).select("portid", "portname", "date", *count_cols).toPandas()
latest["date"] = pd.to_datetime(latest["date"])
check_portnames(set(latest["portname"].unique()))  # config names must exist in the data

silver_pd = complete_calendar(latest, count_cols)
silver = spark.createDataFrame(silver_pd).withColumn("date", F.to_date("date"))

report = quality_report(silver, count_cols)
print(report)
assert all(v == 0 for v in report.values()), f"Data quality failed: {report}"

silver.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{fq}.silver_chokepoints_daily")

# COMMAND ----------

display(
    spark.table(f"{fq}.silver_chokepoints_daily")
    .groupBy("portid", "portname")
    .agg(
        F.min("date").alias("first_day"),
        F.max("date").alias("last_day"),
        F.sum(F.col("is_missing").cast("int")).alias("missing_days"),
        F.round(F.avg("capacity") / 1e3, 0).alias("avg_kt_per_day"),
    )
    .orderBy(F.desc("avg_kt_per_day"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Operations: publication lag and revisions

# COMMAND ----------

lag = publication_lag(bronze)
lag.write.mode("overwrite").saveAsTable(f"{fq}.ops_publication_lag")
display(lag.orderBy(F.desc("snapshot_date")).limit(10))

revisions = revision_profile(bronze, "capacity")
revisions.write.mode("overwrite").saveAsTable(f"{fq}.ops_revisions")
display(revisions)  # empty until there are at least two snapshots
