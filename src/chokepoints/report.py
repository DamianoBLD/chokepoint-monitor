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
    info = tables.get("run_info")
    note = info.iloc[0].get("note") if info is not None and not info.empty else ""
    if note:
        lines += [f"> **{note}**", "", f"Data through **{last_day:%d %b %Y}**."]
    elif lag is not None and not lag.empty:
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
            gap = (r.expected_7d - r.observed_7d) / r.n_valid_7d if r.n_valid_7d else float("nan")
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


# ----------------------------------------------------------------------------- charts
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"  # dataviz reference palette


def _panel(ax, p: pd.DataFrame, title: str, marker: tuple[str, str] | None) -> None:
    import matplotlib.dates as mdates

    # window sums cover valid days only: divide by their number, not by 7, for kt per day
    scale = p["n_valid_7d"].where(p["n_valid_7d"] > 0) * 1e3
    ax.fill_between(p["date"], p["band_lo_7d"] / scale, p["band_hi_7d"] / scale, color=BLUE, alpha=0.12,
                    linewidth=0, label="Normal band (95%)")
    ax.plot(p["date"], p["expected_7d"] / scale, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label="Baseline")
    ax.plot(p["date"], p["observed_7d"] / scale, color=BLUE, linewidth=2, label="Observed")
    if marker:
        day, label = marker
        ax.axvline(pd.Timestamp(day), color=INK, linewidth=0.8)
        ax.text(pd.Timestamp(day), 0.97, f" {label}", transform=ax.get_xaxis_transform(), va="top",
                fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel("kt per day, 7-day average", fontsize=9, color=MUTED)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))


def chart_against_band(daily: pd.DataFrame, panels: list[tuple[str, str | None, str | None]],
                       since: str, path, source: str, legend: str = "lower left") -> None:
    """One panel per chokepoint: observed vs baseline and its normal band (primary metric).

    `panels` holds (chokepoint, marker day or None, marker label or None).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 1.2 + 2.6 * len(panels)), sharex=True, squeeze=False)
    for ax, (name, day, label) in zip(axes[:, 0], panels, strict=True):
        p = daily[(daily["metric"] == PRIMARY_METRIC) & (daily["portname"] == name) & (daily["date"] >= since)]
        _panel(ax, p.sort_values("date"), name, (day, label) if day else None)
    axes[0, 0].legend(loc=legend, frameon=False, fontsize=9, ncol=3)
    fig.text(0.01, 0.01, source, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)
