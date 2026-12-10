"""Weekly brief in Markdown: what a reader needs on Monday morning, nothing else."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PRIMARY_METRIC

STATUS_RANK = {"critical": 0, "severe": 1, "degraded": 2, "surge": 3}


def _kt(x: float) -> str:
    return "–" if pd.isna(x) else f"{x / 1e3:,.0f}"


def _pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.0f}%"


def weekly_brief(tables: dict[str, pd.DataFrame]) -> str:
    daily = tables["monitor_daily"]
    p = daily[daily["metric"] == PRIMARY_METRIC]
    last_day = p["date"].max()
    lag = tables.get("publication_lag")
    lines = ["# Chokepoint monitor: weekly brief", ""]
    if lag is not None and not lag.empty:
        latest = lag.sort_values("snapshot_date").iloc[-1]
        lines.append(
            f"Data through **{last_day:%d %b %Y}**, from the snapshot of {latest['snapshot_date']:%d %b %Y} "
            f"({int(latest['publication_lag_days'])} days of publication lag)."
        )
    lines += ["", "## Outside normal (7-day window, transit trade volume)", ""]

    now = p[p["date"] == last_day]
    now = now[now["status"].isin(STATUS_RANK)].copy()
    spells = tables.get("spells", pd.DataFrame())
    if now.empty:
        lines.append("All chokepoints within their normal band.")
    else:
        now["rank"] = now["status"].map(STATUS_RANK)
        lines += [
            "| Chokepoint | Status | Volume vs normal | Gap per day (kt) | Since | Cumulative gap (Mt) |",
            "|---|---|---|---|---|---|",
        ]
        for r in now.sort_values(["rank", "ratio_7d"]).itertuples():
            sp = spells[(spells["portid"] == r.portid) & spells["ongoing"]] if not spells.empty else spells
            since = f"{sp['start_date'].iloc[0]:%d %b %Y}" if len(sp) else "–"
            cum = f"{sp['cumulative_gap'].iloc[0] / 1e6:,.1f}" if len(sp) else "–"
            gap = (r.expected_7d - r.observed_7d) / 7
            lines.append(f"| {r.portname} | {r.status} | {_pct(r.ratio_7d)} | {_kt(gap)} | {since} | {cum} |")

    corridors = tables.get("corridor_balance", pd.DataFrame())
    if not corridors.empty:
        lines += ["", "## Corridors (28-day window)", "",
                  "| Corridor | Metric | Lost per day (kt) | Rerouted share | 90% interval |",
                  "|---|---|---|---|---|"]
        last = corridors[corridors["date"] == corridors["date"].max()]
        for r in last.itertuples():
            interval = "–" if np.isnan(r.share_p05) else f"{_pct(r.share_p05)} to {_pct(r.share_p95)}"
            lost = r.lost_per_day if not r.metric.startswith("n_") else np.nan
            lines.append(f"| {r.corridor} | {r.metric} | {_kt(lost)} | {_pct(r.rerouted_share)} | {interval} |")

    lines += ["", "## Model health", ""]
    bt = tables.get("backtest_metrics", pd.DataFrame())
    if not bt.empty:
        short = bt[(bt["metric"] == PRIMARY_METRIC) & (bt["bucket"] == 0)]
        lines.append(
            f"- 95% band, 7-13 days ahead, out of sample: median coverage "
            f"{_pct(short['coverage_95'].median())} across chokepoints; median skill vs. same-week-last-year "
            f"{_pct(short['skill_vs_seasonal_naive'].median())}."
        )
    det = tables.get("detection_summary", pd.DataFrame())
    if not det.empty:
        for r in det.itertuples():
            lines.append(
                f"- A {r.drop:.0%} drop is detected in {_pct(r.detection_rate)} of trials, "
                f"median {r.median_delay_days:.0f} days after it starts."
            )
    fa = tables.get("alerts_outside_episodes", pd.DataFrame())
    if not fa.empty:
        lines.append(
            f"- Alerts not explained by a known episode: {fa['alerts_per_year'].median():.2f} "
            "per chokepoint-year (median; upper bound on false alarms)."
        )
    return "\n".join(lines) + "\n"
