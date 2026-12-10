# Chokepoint disruption monitor

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

**With only the data published by day *t*, how much volume is each maritime chokepoint losing
against its normal, since when, how much of it is reappearing on alternative routes, and how
sure can we be?**

A daily pipeline on [IMF PortWatch](https://portwatch.imf.org) data (AIS-based transit calls and
transit trade volume for 28 chokepoints) that answers that question in tonnes, with calibrated
uncertainty, for an energy desk, a freight analyst or a supply-chain risk team.

> Status: pipeline, tests and validation on synthetic data with known truth are done.
> Results on real data are added after the first production runs.

## What it produces

| Table | Grain | What it says |
|---|---|---|
| `gold_monitor_daily` | chokepoint × metric × day | observed vs. baseline (7-day sums), normal band, status, regime |
| `gold_spells` | disruption | start, trigger (detected / known episode), worst ratio, cumulative lost volume |
| `gold_corridor_balance` | corridor × metric × day | volume lost, volume rerouted, rerouted share with 90% interval |
| `gold_weekly_brief` | run | Markdown brief: what is outside normal, corridors, model health |
| `model_backtest`, `model_detection` | monthly | out-of-sample quality and detection performance |
| `ops_publication_lag`, `ops_revisions` | snapshot / data age | how late data arrives and when a published value can be trusted |

Statuses: `normal`, `surge`, `degraded`, `severe` (below 50% of normal), `critical` (below 20%).
A status other than normal needs both a statistically significant deviation (outside the
calibrated 95% band) and a material one (at least 15%).

## How it works

```mermaid
flowchart LR
    PW[PortWatch ArcGIS table] -->|daily, GitHub Actions| V[(UC volume:<br/>dated snapshots)]
    V --> B[bronze: every vintage]
    B --> S[silver: latest vintage,<br/>complete calendar]
    B --> O[ops: publication lag,<br/>revisions by age]
    S -->|monthly| C[backtest + calibration<br/>+ detection experiment] --> ML[(MLflow)]
    C --> M
    S -->|daily| M[monitor: baseline,<br/>band, state machine]
    M --> G[gold: daily status, spells,<br/>corridor balance, brief]
```

**Baseline.** Per chokepoint and metric, a regression on log volume with annual Fourier terms,
day of week, Lunar New Year windows and a trend, refitted weekly on the last three years of
usable days. The forecast freezes the trend at the origin and takes its level from the last 28
normal days. Small and explainable, and fast enough to refit tens of thousands of times in a
backtest.

**Normal band.** No distributional assumption. For every weekly origin in the history and every
7-day window 7 to 365 days ahead, the log ratio observed/expected is recorded, on normal periods
only. Its empirical quantiles, by chokepoint, metric and horizon bucket, are the band. Sparse
cells borrow the median band of the same metric.

**Anchored baseline.** A baseline refitted every week slowly learns a disruption as the new
normal: after two months the Red Sea crisis would have looked normal. When a disruption is
confirmed (3 consecutive days in breach) or a known episode starts, the origin is frozen at the
last fit before it, and disrupted days are excluded from every later fit. After 21 normal days
the baseline is released.

**Corridors.** `lost` at the primary node, `rerouted` at the alternatives, `share = rerouted /
lost`. Only one node per route counts as primary (Suez and Bab el-Mandeb are on the same route:
adding them double-counts ships). Over long disruptions a frozen baseline ignores how much world
shipping grew in the meantime, which understates `lost` and overstates `rerouted`, so baselines
are scaled by a growth index from donor chokepoints: those neither on the corridor (they absorb
the spillover) nor disrupted since the anchor. The 90% interval comes from Monte Carlo draws of
each node's calibrated counterfactual error.

**Detection experiment.** Real disruptions are too few to measure detection on them. Drops of
known size are injected into normal stretches of each chokepoint's real history and the monitor
runs exactly as in production.

## Metrics

| Group | Metric | Definition | Why it matters |
|---|---|---|---|
| Product | Volume vs. normal | observed / baseline, 7-day sums | the headline number |
| | Gap per day | (baseline − observed) / 7, tonnes | what is not getting through |
| | Cumulative gap | sum of daily gaps since the spell started | size of the disruption to date |
| | Rerouted share | rerouted / lost, 28-day window, 90% interval | how much the system absorbed |
| | Net corridor loss | lost − rerouted | volume that did not move by sea on that corridor |
| Model | Coverage 90/95% | share of out-of-sample windows inside the band | are the intervals honest |
| | Interval score | Winkler score of the 95% band (log scale) | width and misses in one number |
| | WAPE, bias | on 7-day sums, by horizon | point accuracy |
| | Skill | 1 − WAPE / WAPE of same-week-last-year and last-28-days | better than what anyone can do in a spreadsheet? |
| Detection | Detection rate, median and p90 delay | by injected drop size | how fast an alert follows a real change |
| | Time to know | detection delay + publication lag | what a user experiences |
| | Alerts outside known episodes | per chokepoint-year | upper bound on false alarms |
| Data | Publication lag | snapshot date − last day published | sets the floor on time to know |
| | Revision by age | median and p90 revision still to come, share within 1% | when a value can be trusted |

## Validation on synthetic data with known truth

`tests/synthetic.py` generates eight years of PortWatch-like data (seasonality, weekday, Lunar New
Year, noise, missing days, revisions) with known disruptions: the Red Sea diversion with a known
share captured by the Cape, a 95% Hormuz closure, the Panama drought, Ever Given, and one drop
that is **not** in the configuration. The end-to-end test checks the pipeline against the truth.

| Check | Truth | Estimate |
|---|---|---|
| Hormuz, volume vs. normal | 5% | 5% (critical) |
| Bab el-Mandeb, volume vs. normal | 36% | 37% (severe) |
| Red Sea rerouted share, all cargo | 81% | 79% (90% interval 68–84%) |
| … containers / tankers | 95% / 60% | 90% / 60% |
| Growth index after 3 years at 2%/yr | 1.06 | 1.06 |
| Undeclared 40% drop (Malacca) | found | found, start within 5 days |
| Alerts outside known episodes | 0 | 0 |
| 95% band coverage, 7–13 days ahead | 95% | 97% |
| Detection of a 25% / 50% drop | — | 100% / 100%, median 7 / 4.5 days |

Without the growth index the rerouted share came out at 92%: the bias is real and large over a
three-year disruption.

## Repository

```
src/chokepoints/
  portwatch.py      ArcGIS client: pagination, date parsing, retries, data contract, snapshots
  prep.py           vintages (as-of), complete calendar, revisions, publication lag (pandas)
  spark_etl.py      the same vintage logic on the bronze table (Spark), tested for parity
  baseline.py       seasonal baseline model
  calibration.py    backtest, empirical band by horizon, out-of-sample evaluation
  monitor.py        status, anchored-baseline state machine, spells
  corridors.py      corridor balance, donor growth index, Monte Carlo interval
  evaluation.py     synthetic-shock detection experiment, false alarms
  report.py         weekly brief
  pipeline.py       local end-to-end run (CLI)
  config.py         metrics, thresholds, known episodes (with sources), corridors
notebooks/          Databricks: 01 ingest, 02 calibrate, 03 monitor
databricks.yml      Asset Bundle: daily monitor job, monthly recalibration job
.github/workflows/  ci (ruff + pytest + Spark), daily snapshot, bundle deploy
```

## Run it

Locally:

```bash
pip install -r requirements-dev.txt
python scripts/download_portwatch.py --out-dir data/raw     # one dated snapshot
python -m chokepoints.pipeline --raw-dir data/raw --out-dir data/gold
python -m chokepoints.pipeline --raw-dir data/raw --out-dir data/replay --as-of 2026-03-10
pytest
```

`--as-of` replays the monitor with only the snapshots published up to that day.

On Databricks (jobs are defined for serverless compute, the only kind Databricks Free Edition offers):

1. `databricks bundle deploy -t dev`, then `databricks bundle run recalibrate -t dev` once.
2. In the GitHub repository set the secrets `DATABRICKS_HOST` and `DATABRICKS_TOKEN`: the
   `snapshot` workflow then copies every day's snapshot to the `raw` volume. Without them it
   keeps snapshots as workflow artifacts (90 days).
3. `databricks bundle deploy -t prod` unpauses the daily and monthly schedules.

## Limitations

- AIS transit counts are estimates; ships that switch AIS off in conflict zones are missed, which
  biases conflict-zone volumes down.
- PortWatch publishes weekly, a few days behind. The monitor cannot beat the news on the onset of
  a headline closure; its value is measuring size, persistence and rerouting.
- Revisions can only be measured from the day snapshots started being saved; until then
  backtests use the latest vintage, so they are slightly optimistic.
- Beyond 365 days of anchoring the band of the last horizon bucket is reused (`extrapolated`).
- Rerouting is measured where PortWatch has a chokepoint. Hormuz has no sea alternative: oil
  that bypasses it by pipeline (to Yanbu on the Red Sea) would show up at Bab el-Mandeb or Suez,
  which are themselves disrupted, so it needs a baseline nested inside the Red Sea episode.

## Roadmap

- Energy and markets: does the tanker-volume gap improve out-of-sample forecasts of Brent
  spreads or freight rates over a prices-only model? Test fixed before looking at results.
- Hormuz bypass via Saudi and UAE pipelines with a nested baseline.
- Dashboard on the gold tables and alert delivery on status changes.

Code: MIT licence (see `LICENSE`). Data: IMF PortWatch (portwatch.imf.org), free of charge under
IMF terms; cite IMF PortWatch when republishing.
