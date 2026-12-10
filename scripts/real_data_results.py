"""Results on real data: every number and chart in the README's results section.

    chokepoints monthly                      # validate, train both kinds, promote, score
    python scripts/real_data_results.py      # reads data/gold and the MLflow registry

Reads the production gold tables and, from the registry, the champion's and challengers'
backtests and detection trials. Adds what neither holds (detection-only reruns of each known
episode, two optimistic truncated replays, the physical network), and writes:

- docs/results/*.csv      the tables behind the README numbers
- docs/images/*.png       the charts
- README.md               the section between the `results:start` and `results:end` markers

Nothing in the README section is typed by hand.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from chokepoints import physical
from chokepoints.calibration import Band
from chokepoints.config import EPISODES, PRIMARY_METRIC, PromotionRule, load_runtime
from chokepoints.evaluation import detection_summary
from chokepoints.mlops import MonitorModel, latest_versions, load_champion, setup
from chokepoints.monitor import monitor_chokepoint, summarise_spells
from chokepoints.pipeline import build_models, run, silver_from_store
from chokepoints.prep import episode_mask
from chokepoints.report import BLUE, GRID, INK, MUTED, chart_against_band
from chokepoints.warehouse import SnapshotStore

log = logging.getLogger("chokepoints")
REPLAYS = {"2023-12-31": "Red Sea, six weeks in", "2026-03-15": "Hormuz, two weeks in"}
FOCUS = ("Bab el-Mandeb Strait", "Suez Canal", "Cape of Good Hope", "Strait of Hormuz")
START, END = "<!-- results:start -->", "<!-- results:end -->"
VESSEL_LABELS = {"capacity": "all cargo (t)", "capacity_container": "container (t)", "capacity_tanker": "tanker (t)",
                 "capacity_dry_bulk": "dry bulk (t)", "n_total": "vessel count"}



# ----------------------------------------------------------------------------- helpers
def pct(x, digits=0) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.{digits}f}%"


def num(x, fmt="{:,.0f}") -> str:
    return "–" if pd.isna(x) else fmt.format(x)


def day(x) -> str:
    return "–" if pd.isna(x) else f"{pd.Timestamp(x):%d %b %Y}"


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, rule, *rows])


def load_gold(gold: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in gold.glob("*.parquet")}


def primary(daily: pd.DataFrame, name: str) -> pd.DataFrame:
    p = daily[(daily["metric"] == PRIMARY_METRIC) & (daily["portname"] == name)]
    return p.sort_values("date").set_index("date")


# ----------------------------------------------------------------------------- episodes
def episode_sizes(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Size of each known episode as the production monitor measures it."""
    daily, last = t["monitor_daily"], t["monitor_daily"]["date"].max()
    rows = []
    for e in EPISODES:
        p = primary(daily, e.portname)
        end = pd.Timestamp(e.end) if e.end else last
        window = p.loc[pd.Timestamp(e.start) + pd.Timedelta(days=6): end]  # windows fully inside
        inside = p.loc[pd.Timestamp(e.start): end]
        rows.append({
            "episode": e.name, "chokepoint": e.portname, "start": pd.Timestamp(e.start),
            "end": pd.Timestamp(e.end) if e.end else pd.NaT, "ongoing": e.end is None,
            "mean_ratio": window["ratio_7d"].mean(),
            "worst_ratio": window["ratio_7d"].min() if window["ratio_7d"].mean() < 1 else window["ratio_7d"].max(),
            "latest_ratio": p["ratio_7d"].iloc[-1] if e.end is None else np.nan,
            "latest_status": p["status"].iloc[-1] if e.end is None else "",
            "cumulative_gap_mt": inside["gap"].sum(min_count=1) / 1e6,
            "days": (end - pd.Timestamp(e.start)).days + 1,
        })
    return pd.DataFrame(rows)


def detection_only(raw_dir: Path, champion: MonitorModel, lag_days: float) -> pd.DataFrame:
    """Would the monitor have flagged each episode on its own? Rerun each chokepoint with that
    episode removed from the configuration (others kept) and find the first alert after it."""
    settings = champion.settings
    silver = silver_from_store(SnapshotStore(raw_dir))
    models = build_models(silver, settings, booster=champion.booster)
    by_name = {s[PRIMARY_METRIC].portname: s[PRIMARY_METRIC] for s in models.values()}
    band = Band(champion.calibration)
    rows = []
    for e in EPISODES:
        m = by_name[e.portname]
        others = tuple(x for x in EPISODES if x is not e)
        mask = episode_mask(m.dates, e.portname, others)
        daily, spells = monitor_chokepoint({PRIMARY_METRIC: m.with_values(m.y)}, band, mask, settings)
        spells = summarise_spells(spells, daily) if not spells.empty else spells.assign(direction="")
        start = pd.Timestamp(e.start)
        before = spells[(spells["start_date"] < start - pd.Timedelta(days=14))
                        & (spells["ongoing"] | (spells["end_date"] >= start))]
        near = spells[(spells["start_date"] >= start - pd.Timedelta(days=14))
                      & (spells["start_date"] <= start + pd.Timedelta(days=120))]
        alert, status = pd.NaT, ""
        if len(near):
            anchored = daily[(daily["regime"] == "anchored") & (daily["date"] >= near["start_date"].iloc[0])]
            if len(anchored):
                alert, status = anchored["date"].iloc[0], anchored["status"].iloc[0]
        delay = (alert - start).days if not pd.isna(alert) else np.nan
        rows.append({
            "episode": e.name, "chokepoint": e.portname, "start": start,
            "already_flagged_since": before["start_date"].iloc[-1] if len(before) else pd.NaT,
            "already_flagged_direction": before["direction"].iloc[-1] if len(before) else "",
            "detected": not pd.isna(alert), "first_alert": alert, "alert_status": status,
            "delay_days": delay, "time_to_know_days": delay + lag_days if not pd.isna(delay) else np.nan,
        })
    return pd.DataFrame(rows)


def corridor_now(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    c = t["corridor_balance"]
    red = next(e for e in EPISODES if e.name == "red_sea")
    rows = []
    for metric, g in c.groupby("metric"):
        g = g.sort_values("date")
        last = g.iloc[-1]
        during = g[g["date"] >= pd.Timestamp(red.start) + pd.Timedelta(days=28)]
        rows.append({
            "corridor": last["corridor"], "metric": metric, "date": last["date"],
            "lost_per_day": last["lost_per_day"], "rerouted_share": last["rerouted_share"],
            "share_p05": last["share_p05"], "share_p95": last["share_p95"],
            "median_share_since_start": during["rerouted_share"].median(),
            "growth_index": last["growth_index"], "share_without_growth_index": last["rerouted_share_unadjusted"],
            "donors": last["donors"],
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- quality
def quality(backtest: pd.DataFrame) -> pd.DataFrame:
    b = backtest[backtest["metric"] == PRIMARY_METRIC]
    cols = ["coverage_90", "coverage_95", "interval_score_95", "wape", "bias_log",
            "skill_vs_seasonal_naive", "skill_vs_flat_naive"]
    q = b.groupby(["bucket", "horizon"])[cols].median().reset_index()
    q["chokepoints"] = b.groupby("bucket").size().to_numpy()
    q["below_90pct_coverage_95"] = b.groupby("bucket")["coverage_95"].apply(lambda s: int((s < 0.90).sum())).to_numpy()
    return q


def worst_coverage(backtest: pd.DataFrame) -> pd.DataFrame:
    b = backtest[(backtest["metric"] == PRIMARY_METRIC) & (backtest["bucket"] == 0)]
    return b.sort_values("coverage_95")[["portname", "coverage_90", "coverage_95", "wape", "bias_log"]].head(5)


def false_alarms(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    s = t["spells"]
    return s[s["trigger"] == "detected"].sort_values("start_date")[
        ["portname", "start_date", "end_date", "direction", "worst_ratio", "days"]]


# ----------------------------------------------------------------------------- replays
def replays(raw_dir: Path, replay_root: Path, kind: str) -> pd.DataFrame:
    rows = []
    for cut, label in REPLAYS.items():
        out = replay_root / f"truncate_{cut}"
        tables = run(raw_dir, out, detection=False, truncate_day=cut, kind=kind)
        d, sp, c = tables["monitor_daily"], tables["spells"], tables["corridor_balance"]
        for name in FOCUS:
            p = primary(d, name)
            if p.empty:
                continue
            now = p.iloc[-1]
            spell = sp[(sp["portname"] == name) & sp["ongoing"]] if not sp.empty else sp
            rows.append({
                "replay": cut, "label": label, "chokepoint": name, "status": now["status"],
                "ratio_7d": now["ratio_7d"], "regime": now["regime"],
                "disrupted_since": spell["start_date"].iloc[0] if len(spell) else pd.NaT,
                "trigger": spell["trigger"].iloc[0] if len(spell) else "",
            })
        cap = c[c["metric"] == PRIMARY_METRIC].sort_values("date") if not c.empty else c
        if len(cap):
            last = cap.iloc[-1]
            rows.append({
                "replay": cut, "label": label, "chokepoint": "Red Sea corridor: rerouted share",
                "status": "", "ratio_7d": last["rerouted_share"], "regime": "",
                "disrupted_since": pd.NaT, "trigger": f"{pct(last['share_p05'])} to {pct(last['share_p95'])}",
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- registry
def registry_tables(rt) -> dict:
    """Backtests and detection trials of every registered kind, from their MLflow runs."""
    setup(rt)
    out = {}
    for kind, version in latest_versions(rt).items():
        run_id = version.tags["run_id"]
        tables = {}
        for name in ("backtest_metrics", "detection_trials"):
            path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=f"tables/{name}.parquet")
            tables[name] = pd.read_parquet(path)
        out[kind] = {"version": version.version, **tables}
    return out


def model_selection(registry: dict, promotion: dict) -> pd.DataFrame:
    """Champion against challengers, out of sample, on the horizons the promotion rule uses."""
    rule = PromotionRule()
    rows = []
    for kind, r in registry.items():
        b = r["backtest_metrics"]
        b = b[b["metric"] == PRIMARY_METRIC]
        for bucket in rule.buckets:
            g = b[b["bucket"] == bucket]
            rows.append({"kind": kind, "version": r["version"], "horizon": g["horizon"].iloc[0] if len(g) else "",
                         "wape": g["wape"].median(), "coverage_95": g["coverage_95"].median(),
                         "interval_score_95": g["interval_score_95"].median(),
                         "skill_vs_seasonal_naive": g["skill_vs_seasonal_naive"].median(),
                         "champion": str(r["version"]) == str(promotion["champion"])})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- network
def network_view(t: dict[str, pd.DataFrame], event: str) -> pd.DataFrame:
    r = t.get("network_response", pd.DataFrame())
    if r.empty:
        return r
    r = r[r["event"] == event].copy()
    return r.sort_values("ratio")[["portname", "edge", "ratio", "share_of_source_loss", "response_per_day",
                                   "p_value", "growth", "growth_donors", "window_days", "source"]]


def physical_view(t: dict[str, pd.DataFrame], cache: Path) -> dict:
    routes = physical.route_table(cache)
    impact = physical.node_impact(routes)
    out = {"impact": impact}
    for scenario, event in (("red_sea_closed_no_panama", "red_sea"), ("hormuz_closed", "hormuz")):
        out[f"check_{event}"] = physical.predicted_vs_observed(impact, t.get("network_response", pd.DataFrame()),
                                                              scenario, event)
    pairs = physical.rerouted_pairs(routes, "red_sea_closed_no_panama")
    pairs = pairs[(pairs["origin"] != "Red Sea") & (pairs["destination"] != "Red Sea")]
    out["red_sea_pairs"] = pairs
    c = t["corridor_balance"]
    cap = c[c["metric"] == PRIMARY_METRIC].sort_values("date")
    rerouted = float(cap["rerouted_per_day"].iloc[-1]) if len(cap) else np.nan
    out["tonne_miles"] = physical.extra_tonne_miles(rerouted, pairs)
    return out


# ----------------------------------------------------------------------------- charts
def charts(t: dict[str, pd.DataFrame], images: Path, snapshot: str) -> list[str]:
    images.mkdir(parents=True, exist_ok=True)
    daily = t["monitor_daily"]
    source = f"Source: IMF PortWatch, snapshot of {snapshot}. Transit trade volume (metric tons)."
    attacks = ("2023-11-19", "attacks begin, 19 Nov 2023")
    chart_against_band(daily, [("Bab el-Mandeb Strait", *attacks), ("Cape of Good Hope", *attacks)],
                       "2023-01-01", images / "red_sea_corridor.png", source)
    chart_against_band(daily, [("Strait of Hormuz", "2026-02-28", "strikes on Iran, 28 Feb 2026")],
                       "2025-09-01", images / "hormuz_2026.png", source, legend="upper right")
    network_chart(network_view(t, "red_sea"), images / "red_sea_network.png", source)
    return ["red_sea_corridor.png", "hormuz_2026.png", "red_sea_network.png"]


def network_chart(view: pd.DataFrame, path: Path, source: str) -> None:
    """Every chokepoint's volume against its normal frozen at the Red Sea anchor (first weeks)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if view.empty:
        return
    v = view.sort_values("ratio")
    kinds = {"substitute": "gained", "co-disrupted": "lost", "source": "lost", "none": "none",
             "confounded": "other", "untested": "untested"}
    labels = {"gained": "Gained (substitute)", "lost": "Lost (source or co-disrupted)",
              "none": "No significant change", "other": "Another episode at the same time",
              "untested": "Not testable (too few clean placebo windows)"}
    colors = {"gained": BLUE, "lost": "#e0562c", "none": "#c9c9c9", "other": "#c9c9c9", "untested": "#8f8f8f"}
    hatch = {"other": "///", "untested": "..."}
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(v) + 1.4))
    ax.set_axisbelow(True)
    seen = set()
    cap = 150.0  # a near-empty normal (Bering in winter) gives ratios in the thousands of percent
    for i, r in enumerate(v.itertuples()):
        k = kinds[r.edge]
        value = 100 * (r.ratio - 1)
        ax.barh(i, min(value, cap), color=colors[k], hatch=hatch.get(k, ""), edgecolor="white",
                height=0.7, label=labels[k] if k not in seen else None)
        if value > cap:
            ax.text(cap - 2, i, f"{value:+,.0f}% →", va="center", ha="right", fontsize=8, color=INK)
        seen.add(k)
    ax.set_xlim(-105, cap + 5)
    names = [f"{n} (source)" if e == "source" else n for n, e in zip(v["portname"], v["edge"], strict=True)]
    ax.set_yticks(range(len(v)), names, fontsize=9, color=INK)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("Volume vs normal frozen at the anchor, growth-adjusted (%)", fontsize=9, color=MUTED)
    ax.set_title(f"Red Sea: response of every chokepoint, first {int(v['window_days'].iloc[0] / 7)} weeks",
                 loc="left", fontsize=11, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.text(0.01, 0.01, source + " Significance: placebo test, p < 0.05 and at least 5%.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- README section
def section(c: dict) -> str:
    t, sizes, detect, corr = c["t"], c["sizes"], c["detect"], c["corr"]
    qual, worst, alarms, replay = c["qual"], c["worst"], c["alarms"], c["replay"]
    snapshot, lag, promotion, selection = c["snapshot"], c["lag"], c["promotion"], c["selection"]
    phys, det = c["physical"], c["detection"]
    daily = t["monitor_daily"]
    last = daily["date"].max()
    d = {r.chokepoint + "|" + r.episode: r for r in detect.itertuples()}
    cap = corr[corr["metric"] == PRIMARY_METRIC].iloc[0] if len(corr) else None
    fa = t["alerts_outside_episodes"]
    kind = c["champion_kind"]

    def alert_text(key: str) -> str:
        r = d[key]
        if not pd.isna(r.already_flagged_since):
            lead = (r.already_flagged_since - r.start).days
            return f"already in alert ({r.already_flagged_direction}) since {day(r.already_flagged_since)}, {lead:+d} days"
        if not r.detected:
            return "not detected"
        return f"{day(r.first_alert)} ({r.alert_status}), {r.delay_days:+.0f} days"

    lines = [
        f"## Results on real data (snapshot of {snapshot})",
        "",
        f"IMF PortWatch data through **{day(last)}** ({lag:.0f} days of publication lag), scored by the champion "
        f"model (`{kind}`, registry version {promotion['champion']}). Generated by `scripts/real_data_results.py` "
        "from the gold tables and the MLflow registry; the tables behind every number are in "
        "[`docs/results/`](docs/results). Baselines are the pre-disruption normal, seasonally adjusted. "
        "\"First alert\" comes from a rerun with that episode removed from the configuration, so it is the "
        "monitor's own detection, in days of data (add the publication lag for real time).",
        "",
        "| Episode (start in config) | Chokepoint | Volume vs normal | Cumulative gap | First alert (own detection) |",
        "|---|---|---|---|---|",
    ]
    for r in sizes.itertuples():
        key = r.chokepoint + "|" + r.episode
        vs = (f"{pct(r.latest_ratio)} now ({r.latest_status}); mean {pct(r.mean_ratio)} since {day(r.start)}"
              if r.ongoing else f"mean {pct(r.mean_ratio)}, worst {pct(r.worst_ratio)} ({day(r.start)} to {day(r.end)})")
        lines.append(f"| {r.episode} | {r.chokepoint} | {vs} | {num(r.cumulative_gap_mt)} Mt | {alert_text(key)} |")
    notes: dict[str, str] = {}
    for e in EPISODES:
        notes.setdefault(e.name, e.note.rstrip("."))
    lines += ["", "Episode windows in `config.py` are deliberately generous, and delays count from their "
              "start. " + "; ".join(f"*{k}*: {v}" for k, v in notes.items()) + "."]

    if cap is not None:
        lines += [
            "",
            f"**Red Sea corridor, 28 days to {day(cap['date'])}.** Of the volume missing at Bab el-Mandeb "
            f"({num(cap['lost_per_day'] / 1e3)} kt/day), **{pct(cap['rerouted_share'])}** reappears around the "
            f"Cape of Good Hope (90% interval {pct(cap['share_p05'])} to {pct(cap['share_p95'])}); median since "
            f"December 2023 {pct(cap['median_share_since_start'])}. Growth index {num(cap['growth_index'], '{:.3f}')} "
            f"from donor chokepoints; without it the share would read {pct(cap['share_without_growth_index'])}.",
            "",
            md_table(pd.DataFrame({
                "Vessel type": corr["metric"].map(VESSEL_LABELS).fillna(corr["metric"]),
                "Lost (kt/day)": [num(v / 1e3) if not m.startswith("n_") else "–"
                                  for v, m in zip(corr["lost_per_day"], corr["metric"], strict=True)],
                "Rerouted share": corr["rerouted_share"].map(pct),
                "90% interval": [f"{pct(a)} to {pct(b)}" for a, b in zip(corr["share_p05"], corr["share_p95"], strict=True)],
                "Without growth index": corr["share_without_growth_index"].map(pct),
            })),
        ]
    lines += ["", "![Bab el-Mandeb and Cape of Good Hope against their normal band](docs/images/red_sea_corridor.png)",
              "", "![Strait of Hormuz against its normal band](docs/images/hormuz_2026.png)", ""]

    # network
    red = c["network_red_sea"]
    if not red.empty:
        edges = red[red["edge"].isin(["substitute", "co-disrupted", "untested"])]
        tested = red[red["edge"].isin(["substitute", "co-disrupted", "none"])]
        untested = red[red["edge"] == "untested"]
        lines += [
            "### The network: what moved where",
            "",
            f"Every chokepoint against its own normal frozen at the Red Sea anchor, growth taken out with the "
            f"median of {int(red['growth_donors'].iloc[0])} unaffected chokepoints; an edge needs a placebo p-value "
            "below 0.05 and at least a 5% change (`network.py`). Source of the event: "
            f"{red['source'].iloc[0]}.",
            "",
            md_table(pd.DataFrame({
                "Chokepoint": edges["portname"], "Edge": edges["edge"],
                "Volume vs normal": edges["ratio"].map(lambda x: f"{100 * (x - 1):+.0f}%"),
                "Share of source loss": edges["share_of_source_loss"].map(pct),
                "p-value": edges["p_value"].map(lambda x: num(x, "{:.3f}")),
            })) if len(edges) else "No significant edges.",
            "",
            f"{len(tested)} chokepoints are tested at the 5% level, so about {0.05 * len(tested):.1f} edges are "
            "expected by chance alone: an edge with a p-value near 0.05 and no physical story is weak evidence. "
            + (f"Not testable: {', '.join(untested['portname'])} "
               f"({'its' if len(untested) == 1 else 'their'} own frequent alerts leave fewer than 20 "
               "placebo windows free of disruption at this window length), so the size of the move is shown "
               "but not its significance." if len(untested) else ""),
            "",
            "![Response of every chokepoint to the Red Sea disruption](docs/images/red_sea_network.png)",
            "",
        ]
    check = phys.get("check_red_sea", pd.DataFrame())
    if len(check):
        agree = check["agree"].mean()
        lines += [
            f"**Shortest-path prediction vs. measurement.** Closing Bab el-Mandeb in the `searoute` maritime graph "
            f"(17 macro-regions, every pair weighted equally, Panama excluded for the rerouted Asia-Europe ships) "
            f"predicts the direction of change at {len(check)} measured chokepoints; it matches at "
            f"**{pct(agree)}** of them.",
            "",
            md_table(pd.DataFrame({
                "Chokepoint": check["chokepoint"], "Region pairs through it (before → after)":
                check["pairs_before"].astype(str) + " → " + check["pairs_after"].astype(str),
                "Predicted": check["predicted"], "Measured": check["observed"],
                "Match": check["agree"].map({True: "yes", False: "no"}),
            })),
            "",
        ]
    tm = phys.get("tonne_miles")
    if tm and not np.isnan(tm["extra_billion_tonne_miles_per_year"]):
        lines += [
            f"**Tonne-miles.** {num(tm['rerouted_t_per_day'] / 1e3)} kt/day now rerouted around the Cape, times "
            f"the average detour of the rerouted region pairs ({num(tm['mean_extra_nm'])} nautical miles), is "
            f"about **{num(tm['extra_billion_tonne_miles_per_year'])} billion extra tonne-miles a year**: fleet "
            "capacity absorbed by longer voyages, the channel through which the disruption reaches freight rates. "
            "Indicative: equal weights across region pairs.",
            "",
        ]
    hormuz = phys.get("check_hormuz", pd.DataFrame())
    if len(hormuz):
        imp = phys["impact"]
        stranded = imp[(imp["scenario"] == "hormuz_closed") & (imp["chokepoint"] == "(all pairs)")]["stranded_pairs"]
        lines += [f"Closing Hormuz in the same graph strands {int(stranded.iloc[0])} region pairs and predicts "
                  f"lower traffic downstream; the measured direction matches at {pct(hormuz['agree'].mean())} of "
                  f"{len(hormuz)} chokepoints that can be measured.", ""]

    lines += [
        "### Would the monitor have known? Optimistic replays",
        "",
        "`--truncate-at`: today's data cut at that day, so revisions published later are already in and no "
        "publication lag is applied.",
        "",
        md_table(pd.DataFrame({
            "Replay": replay["replay"], "Chokepoint": replay["chokepoint"],
            "Status": replay["status"], "7-day ratio / share": replay["ratio_7d"].map(pct),
            "Disrupted since": [day(x) if not pd.isna(x) else "–" for x in replay["disrupted_since"]],
            "Trigger / interval": replay["trigger"],
        })),
        "",
        "### Model quality and selection",
        "",
        "Out of sample: band from targets before mid-2022, scored on origins after it; transit trade volume, "
        "median across chokepoints. Champion:",
        "",
        md_table(pd.DataFrame({
            "Horizon (days)": qual["horizon"],
            "Coverage 90%": qual["coverage_90"].map(pct), "Coverage 95%": qual["coverage_95"].map(pct),
            "Winkler 95% (log)": qual["interval_score_95"].map(lambda x: num(x, "{:.2f}")),
            "WAPE": qual["wape"].map(lambda x: pct(x, 1)), "Bias (log)": qual["bias_log"].map(lambda x: num(x, "{:+.3f}")),
            "Skill vs same week last year": qual["skill_vs_seasonal_naive"].map(pct),
            "Skill vs last 28 days": qual["skill_vs_flat_naive"].map(pct),
            "Chokepoints < 90% at 95%": qual["below_90pct_coverage_95"].astype(str) + " / " + qual["chokepoints"].astype(str),
        })),
        "",
        "Lowest 95% coverage at 7–13 days: " + "; ".join(
            f"{r.portname} {pct(r.coverage_95)}" for r in worst.itertuples()) + ".",
        "",
        "Champion against challenger on the horizons of the promotion rule (`PromotionRule`, fixed before these "
        "results: WAPE at least 5% lower, 95% coverage between 92% and 98%, Winkler score not worse):",
        "",
        md_table(pd.DataFrame({
            "Model": selection["kind"] + np.where(selection["champion"], " (champion)", ""),
            "Horizon (days)": selection["horizon"], "WAPE": selection["wape"].map(lambda x: pct(x, 1)),
            "Coverage 95%": selection["coverage_95"].map(pct),
            "Winkler 95% (log)": selection["interval_score_95"].map(lambda x: num(x, "{:.2f}")),
            "Skill vs same week last year": selection["skill_vs_seasonal_naive"].map(pct),
        })),
        "",
    ]
    for ch in promotion.get("challengers", []):
        failed = [f"{x['check']} at {x['horizon']} days" for x in ch["checks"] if not x["passed"]]
        lines.append(f"Challenger `{ch['kind']}`: " + ("promoted." if ch["promote"] else
                     "not promoted (failed: " + ", ".join(failed) + ")."))
    lines.append("")
    if len(det):
        lines += [
            "**Detection of injected drops** (champion; real history of each chokepoint, drop applied for 56 days):",
            "",
            md_table(pd.DataFrame({
                "Drop": det["drop"].map(pct), "Trials": det["injected"].astype(int),
                "Detected": det["detection_rate"].map(pct),
                "Median delay (days)": det["median_delay_days"].map(lambda x: num(x, "{:.0f}")),
                "p90 delay (days)": det["p90_delay_days"].map(lambda x: num(x, "{:.0f}")),
                "Median time to know (days)": det["median_time_to_know_days"].map(lambda x: num(x, "{:.0f}")),
            })),
            "",
        ]
    lines += [
        f"**Alerts outside known episodes:** {len(alarms)} over {fa['years_monitored'].sum():,.0f} chokepoint-years "
        f"(median {fa['alerts_per_year'].median():.2f}, mean {fa['alerts_per_year'].mean():.2f}, "
        f"worst {fa.sort_values('alerts_per_year').iloc[-1]['portname']} "
        f"{fa['alerts_per_year'].max():.2f} per year). Some are real, unlisted disruptions, so this is an upper "
        "bound on false alarms; the list is in `docs/results/alerts_outside_episodes.csv`.",
    ]
    episodes = sizes.merge(detect, on=["episode", "chokepoint", "start"])
    lines += ["", *what_goes_wrong(t, qual, worst, episodes, fa)]
    return "\n".join(lines)


def what_goes_wrong(t, qual, worst, detect, fa) -> list[str]:
    """The weak points, with numbers taken from the same tables."""
    spells, last = t["spells"], t["monitor_daily"]["date"].max()
    endless = spells[(spells["trigger"] == "detected") & spells["ongoing"] & (spells["days"] > 365)]
    endless = endless.sort_values("start_date")
    q0, ql = qual.iloc[0], qual.iloc[-1]
    missed = detect[~detect["detected"].astype(bool) & detect["already_flagged_since"].isna()]
    masked = detect[detect["already_flagged_since"].notna() & (detect["already_flagged_direction"] == "up")]
    noisy = fa.sort_values("alerts_per_year", ascending=False).head(3)
    out = ["### What goes wrong on real data", ""]
    out.append(
        f"- **Persistence is hard to beat.** Skill against the last 28 days is {pct(q0['skill_vs_flat_naive'])} at "
        f"{q0['horizon']} days and {pct(ql['skill_vs_flat_naive'])} at {ql['horizon']} days: in normal times, the "
        "recent level is as good a forecast as the seasonal model. The model earns its keep against the "
        "seasonal naive and, above all, by staying anchored when the recent level is itself the disruption.")
    out.append(
        f"- **The band is too narrow far out and on small straits.** 95% coverage is {pct(ql['coverage_95'])} at "
        f"{ql['horizon']} days, with {ql['below_90pct_coverage_95']} of {ql['chokepoints']} chokepoints under 90%; at {q0['horizon']} days the "
        f"worst are {', '.join(f'{r.portname} {pct(r.coverage_95)}' for r in worst.head(3).itertuples())}. "
        "These are low-traffic, seasonal or politically shocked straits where one pooled log-ratio band does "
        "not fit.")
    if len(endless):
        out.append(
            "- **Structural growth reads as a never-ending surge.** Detected spells still open after more than a "
            "year: " + ", ".join(f"{r.portname} ({r.direction} since {day(r.start_date)})"
                                 for r in endless.itertuples())
            + ". The anchored baseline freezes the pre-spell level by design, so a permanent shift in trade "
            "patterns never ends the spell.")
    if len(masked):
        out.append(
            "- **A surge can hide a crash.** " + "; ".join(
                f"{r.chokepoint} was already in an up spell when {r.episode} began, so the drop was not flagged "
                "as a new event" for r in masked.itertuples())
            + ". A spell does not change direction until it has recovered.")
    if len(missed):
        out.append(
            "- **Slow, partial disruptions are missed.** Not detected: " + ", ".join(
                f"{r.chokepoint} ({r.episode}, mean {pct(r.mean_ratio)} of normal)" for r in missed.itertuples())
            + ". With a 15% materiality threshold and a band that widens with the horizon, a gradual squeeze "
            "builds into the baseline before it crosses the band; the injected-drop table above says the same "
            "(a 15% drop is caught in about a third of the trials).")
    out.append(
        "- **Alerts are frequent on noisy straits:** " + ", ".join(
            f"{r.portname} {r.alerts_per_year:.2f}" for r in noisy.itertuples())
        + " alerts per year outside known episodes.")
    out.append(
        f"- These are reported, not tuned away. Fixes that would change thresholds or windows are listed under "
        f"*Next version* and will be judged on data after {day(last)}.")
    return out


def write_readme(readme: Path, text: str) -> None:
    body = readme.read_text()
    if START not in body or END not in body:
        raise SystemExit(f"Markers {START} / {END} not found in {readme}")
    head, rest = body.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{text}\n{END}{tail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="chokepoints.toml")
    parser.add_argument("--replay-dir", default=None, type=Path)
    parser.add_argument("--docs", default="docs", type=Path)
    parser.add_argument("--readme", default="README.md", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rt = load_runtime(args.config)

    t = load_gold(rt.gold)
    info = t["run_info"].iloc[0]
    if info["mode"] != "production":
        raise SystemExit("The results section needs production gold tables: run `chokepoints monthly` first")
    snapshots = SnapshotStore(rt.raw).snapshots()
    snapshot = str(snapshots[-1].date())
    lag = float(t["publication_lag"]["publication_lag_days"].iloc[-1])
    promotion = json.loads((rt.gold / "promotion.json").read_text())
    setup(rt)
    champion = load_champion(rt)
    registry = registry_tables(rt)
    champ = registry[champion.kind]
    detection = detection_summary(champ["detection_trials"], lag)

    c = {
        "t": t, "snapshot": snapshot, "lag": lag, "promotion": promotion, "champion_kind": champion.kind,
        "sizes": episode_sizes(t), "detect": detection_only(rt.raw, champion, lag), "corr": corridor_now(t),
        "qual": quality(champ["backtest_metrics"]), "worst": worst_coverage(champ["backtest_metrics"]),
        "alarms": false_alarms(t), "selection": model_selection(registry, promotion), "detection": detection,
        "network_red_sea": network_view(t, "red_sea"), "physical": physical_view(t, Path(rt.data_dir) / "routes.parquet"),
        "replay": replays(rt.raw, args.replay_dir or Path(rt.data_dir) / "replay", champion.kind),
    }
    results = args.docs / "results"
    results.mkdir(parents=True, exist_ok=True)
    for name, df in {
        "episodes": c["sizes"].merge(c["detect"], on=["episode", "chokepoint", "start"]),
        "corridor_red_sea": c["corr"], "model_quality": c["qual"], "lowest_coverage": c["worst"],
        "model_selection": c["selection"], "alerts_outside_episodes": c["alarms"], "replays": c["replay"],
        "detection": detection, "publication_lag": t["publication_lag"],
        "network_red_sea": c["network_red_sea"], "network_hormuz": network_view(t, "hormuz"),
        "physical_impact": c["physical"]["impact"],
        "physical_check_red_sea": c["physical"]["check_red_sea"],
        "physical_check_hormuz": c["physical"]["check_hormuz"],
        "physical_red_sea_pairs": c["physical"]["red_sea_pairs"].drop(columns=["chokepoints", "chokepoints_before"]),
    }.items():
        df.to_csv(results / f"{name}.csv", index=False, float_format="%.4f")
    (results / "tonne_miles.json").write_text(json.dumps(c["physical"]["tonne_miles"], indent=2))
    (results / "promotion.json").write_text(json.dumps(promotion, indent=2, default=str))
    charts(t, args.docs / "images", snapshot)
    write_readme(args.readme, section(c))
    log.info("results written to %s and %s", results, args.readme)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
