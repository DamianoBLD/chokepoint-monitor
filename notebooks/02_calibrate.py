# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Calibrate and evaluate
# MAGIC
# MAGIC Runs monthly (and after any change to the model). For every chokepoint and metric:
# MAGIC 1. **Backtest** the seasonal baseline from weekly origins across the whole history, on normal periods only.
# MAGIC 2. **Calibrate** the normal band: empirical quantiles of the observed/expected log ratio of 7-day sums, by horizon.
# MAGIC 3. **Evaluate out of sample** (band from targets before the split, scored on origins after it):
# MAGIC    coverage, interval score, WAPE, skill against two naive benchmarks.
# MAGIC 4. **Detection experiment**: inject drops of known size into normal stretches, run the monitor, measure delay and detection rate.
# MAGIC
# MAGIC Everything is logged to MLflow; the calibration table used by notebook 03 is written to Unity Catalog.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "chokepoints")
dbutils.widgets.text("experiment", "")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
fq = f"{catalog}.{schema}"
user = spark.sql("SELECT current_user()").first()[0]
experiment = dbutils.widgets.get("experiment") or f"/Users/{user}/chokepoints-monitor"

# COMMAND ----------

import dataclasses
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

import mlflow
import pandas as pd

from chokepoints.calibration import Band
from chokepoints.config import PRIMARY_METRIC, Settings
from chokepoints.evaluation import detection_experiment, detection_summary
from chokepoints.pipeline import build_masks, build_models, run_calibration

settings = Settings()

# COMMAND ----------

silver = spark.table(f"{fq}.silver_chokepoints_daily").toPandas()
silver["date"] = pd.to_datetime(silver["date"])
models = build_models(silver, settings)
masks = build_masks(models)
lag = spark.table(f"{fq}.ops_publication_lag").toPandas()["publication_lag_days"].median()
print(f"{len(models)} chokepoints, median publication lag {lag} days")

# COMMAND ----------

mlflow.set_experiment(experiment)
with mlflow.start_run(run_name="calibration") as run:
    mlflow.log_params(dataclasses.asdict(settings))
    mlflow.log_param("data_last_date", str(silver["date"].max().date()))

    calib, backtest = run_calibration(models, masks, settings)
    band = Band(calib)
    primaries = {pid: series[PRIMARY_METRIC] for pid, series in models.items()}
    trials = detection_experiment(primaries, masks, band, settings)
    detection = detection_summary(trials, float(lag))

    short = backtest[(backtest["metric"] == PRIMARY_METRIC) & (backtest["bucket"] == 0)]
    mlflow.log_metrics({
        "coverage_95_h7_median": short["coverage_95"].median(),
        "coverage_90_h7_median": short["coverage_90"].median(),
        "interval_score_95_h7_median": short["interval_score_95"].median(),
        "wape_h7_median": short["wape"].median(),
        "skill_vs_seasonal_naive_h7_median": short["skill_vs_seasonal_naive"].median(),
        "pooled_cells_share": calib["pooled"].mean(),
    })
    for r in detection.itertuples():
        tag = f"drop{int(r.drop * 100)}"
        mlflow.log_metrics({
            f"{tag}_detection_rate": r.detection_rate,
            f"{tag}_median_delay_days": r.median_delay_days,
        })
    for name, df in {"calibration": calib, "backtest": backtest, "detection": trials}.items():
        path = f"/tmp/{name}.csv"
        df.to_csv(path, index=False)
        mlflow.log_artifact(path)
    run_id = run.info.run_id

# COMMAND ----------

def save(df: pd.DataFrame, table: str) -> None:
    spark.createDataFrame(df.assign(mlflow_run_id=run_id)).write.mode("overwrite").option(
        "overwriteSchema", "true").saveAsTable(f"{fq}.{table}")

save(calib, "model_calibration")
save(backtest, "model_backtest")
save(detection, "model_detection")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Out-of-sample quality, transit trade volume

# COMMAND ----------

display(
    backtest[backtest["metric"] == PRIMARY_METRIC]
    .groupby(["bucket", "horizon"])[["coverage_90", "coverage_95", "wape", "skill_vs_seasonal_naive",
                                     "skill_vs_flat_naive", "bias_log"]]
    .median()
    .reset_index()
)

# COMMAND ----------

display(detection)
