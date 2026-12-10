# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Monitor
# MAGIC
# MAGIC Runs after every ingestion. Uses the calibration table from notebook 02.
# MAGIC
# MAGIC **Output, in `<catalog>.<schema>`:**
# MAGIC - `gold_monitor_daily`: per chokepoint, metric and day: observed, baseline, 7-day ratio, normal band, status, regime.
# MAGIC - `gold_spells`: disruptions (detected or known), with start, anchor, worst ratio, cumulative gap.
# MAGIC - `gold_corridor_balance`: volume lost on a corridor and share rerouted, with a 90% interval.
# MAGIC - `gold_weekly_brief`: the Markdown brief, one row per run.

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "chokepoints")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
fq = f"{catalog}.{schema}"

# COMMAND ----------

import datetime as dt
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))

import matplotlib.pyplot as plt
import pandas as pd

from chokepoints.calibration import Band
from chokepoints.config import PRIMARY_METRIC, Settings
from chokepoints.corridors import corridor_balance
from chokepoints.evaluation import alerts_outside_episodes
from chokepoints.pipeline import build_masks, build_models, run_monitor
from chokepoints.report import weekly_brief

settings = Settings()

# COMMAND ----------

silver = spark.table(f"{fq}.silver_chokepoints_daily").toPandas()
silver["date"] = pd.to_datetime(silver["date"])
calib = spark.table(f"{fq}.model_calibration").toPandas()
models = build_models(silver, settings)
masks = build_masks(models)
band = Band(calib)

daily, spells = run_monitor(models, masks, band, settings)
corridors = corridor_balance(daily, band, settings, models, masks, spells)

# COMMAND ----------

def save(df: pd.DataFrame, table: str, mode: str = "overwrite") -> None:
    spark.createDataFrame(df).write.mode(mode).option("overwriteSchema", "true").saveAsTable(f"{fq}.{table}")

save(daily, "gold_monitor_daily")
save(spells, "gold_spells")
save(corridors, "gold_corridor_balance")

tables = {
    "monitor_daily": daily,
    "spells": spells,
    "corridor_balance": corridors,
    "backtest_metrics": spark.table(f"{fq}.model_backtest").toPandas(),
    "detection_summary": spark.table(f"{fq}.model_detection").toPandas(),
    "alerts_outside_episodes": alerts_outside_episodes(spells, daily),
    "publication_lag": spark.table(f"{fq}.ops_publication_lag").toPandas(),
}
for name in ("publication_lag",):
    tables[name]["snapshot_date"] = pd.to_datetime(tables[name]["snapshot_date"])
brief = weekly_brief(tables)
save(pd.DataFrame({"run_at": [dt.datetime.now(dt.timezone.utc)], "brief": [brief]}), "gold_weekly_brief", "append")
displayHTML(f"<pre>{brief}</pre>")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Where the volume went: Red Sea corridor

# COMMAND ----------

focus = ["Bab el-Mandeb Strait", "Suez Canal", "Cape of Good Hope", "Strait of Hormuz"]
p = daily[(daily["metric"] == PRIMARY_METRIC) & daily["portname"].isin(focus) & (daily["date"] >= "2023-01-01")]
fig, axes = plt.subplots(len(focus), 1, figsize=(11, 2.6 * len(focus)), sharex=True)
for ax, name in zip(axes, focus):
    g = p[p["portname"] == name]
    ax.fill_between(g["date"], g["band_lo_7d"] / 7e3, g["band_hi_7d"] / 7e3, alpha=0.25, label="normal band")
    ax.plot(g["date"], g["expected_7d"] / 7e3, lw=1, label="baseline")
    ax.plot(g["date"], g["observed_7d"] / 7e3, lw=1.4, label="observed")
    ax.set_title(name, loc="left", fontsize=10)
    ax.set_ylabel("kt per day")
axes[0].legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()

# COMMAND ----------

display(corridors[corridors["date"] == corridors["date"].max()])
