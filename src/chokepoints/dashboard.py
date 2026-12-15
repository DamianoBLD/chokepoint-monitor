"""Data for the static dashboard in docs/ (served by GitHub Pages).

`build(gold, site)` turns the gold tables into two JSON files the page reads:

    docs/data/dashboard.json   chokepoints, weekly series, stories, network, model, KPIs
    docs/data/lanes.json       sea-lane geometries drawn on the map (searoute)

Only aggregates leave the machine: 7-day averages of transit volume per chokepoint, the
monitor's baseline and band, alerts and derived tables. Every number on the page comes from
these files, so the page and the README cannot disagree with gold.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EPISODES, PRIMARY_METRIC, PromotionRule, Settings
from .physical import CHOKEPOINTS, REGIONS

log = logging.getLogger(__name__)

STATUS_CODE = {"normal": "n", "degraded": "d", "severe": "s", "critical": "c", "surge": "u",
               "insufficient_data": "x"}
ALERTS = ("degraded", "severe", "critical")

# Sea lanes drawn on the map. Width = transit at the gate chokepoint that week; colour = its status.
LANES = (
    {"key": "asia_europe_suez", "label": "Asia–Europe via Suez", "origin": "China",
     "destination": "North Europe", "restrictions": (), "gate": "Bab el-Mandeb Strait"},
    {"key": "asia_europe_cape", "label": "Asia–Europe around the Cape", "origin": "China",
     "destination": "North Europe", "restrictions": ("babalmandab", "panama"), "gate": "Cape of Good Hope"},
    {"key": "gulf_asia", "label": "Gulf–Asia via Hormuz", "origin": "Persian Gulf",
     "destination": "North Asia", "restrictions": (), "gate": "Strait of Hormuz"},
    {"key": "panama", "label": "Atlantic–Pacific via Panama", "origin": "US Gulf",
     "destination": "US West Coast", "restrictions": (), "gate": "Panama Canal"},
)

STORIES = (
    {"key": "red_sea", "title": "Red Sea: ships leave Suez for the Cape", "event": "red_sea",
     "chokepoints": ("Bab el-Mandeb Strait", "Suez Canal", "Cape of Good Hope"), "since": "2023-06-01",
     "marker": "attacks begin"},
    {"key": "hormuz", "title": "Strait of Hormuz: the 2026 closure", "event": "hormuz",
     "chokepoints": ("Strait of Hormuz",), "since": "2025-09-01",
     "marker": "strikes on Iran"},
)


# ----------------------------------------------------------------------------- helpers
def _num(x, digits: int = 1):
    """JSON-safe rounded number (None for missing)."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else round(x, digits)


def _day(x) -> str | None:
    return None if x is None or pd.isna(x) else str(pd.Timestamp(x).date())


def _per_day(frame: pd.DataFrame) -> pd.DataFrame:
    """7-day window sums -> kt per day over the valid days (as in the report charts)."""
    scale = frame["n_valid_7d"].where(frame["n_valid_7d"] > 0) * 1e3
    return pd.DataFrame({"date": frame["date"].to_numpy(),
                         "obs": (frame["observed_7d"] / scale).to_numpy(),
                         "exp": (frame["expected_7d"] / scale).to_numpy(),
                         "lo": (frame["band_lo_7d"] / scale).to_numpy(),
                         "hi": (frame["band_hi_7d"] / scale).to_numpy(),
                         "status": frame["status"].to_numpy()})


def _read(gold: Path) -> dict[str, pd.DataFrame]:
    return {p.stem: pd.read_parquet(p) for p in Path(gold).glob("*.parquet")}


def _json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


# ----------------------------------------------------------------------------- sections
def weekly_dates(daily: pd.DataFrame) -> pd.DatetimeIndex:
    """One date a week, ending on the last scored day: non-overlapping 7-day windows."""
    last, first = daily["date"].max(), daily["date"].min() + pd.Timedelta(days=6)
    return pd.date_range(end=last, periods=(last - first).days // 7 + 1, freq="7D")


def chokepoint_table(primary: pd.DataFrame, spells: pd.DataFrame, alerts: pd.DataFrame) -> list[dict]:
    last = primary["date"].max()
    now = primary[primary["date"] == last].set_index("portname")
    year = primary[primary["date"] > last - pd.Timedelta(days=365)]
    normal = (year["expected_7d"] / year["n_valid_7d"].where(year["n_valid_7d"] > 0)).groupby(year["portname"]).median()
    per_year = alerts.set_index("portname")["alerts_per_year"] if len(alerts) else pd.Series(dtype=float)
    out = []
    for name in sorted(primary["portname"].unique()):
        lon, lat, _ = CHOKEPOINTS.get(name, (np.nan, np.nan, 0))
        row = now.loc[name] if name in now.index else None
        spell = spells[(spells["portname"] == name) & spells["ongoing"]].sort_values("start_date").tail(1)
        sp = spell.iloc[0] if len(spell) else None
        out.append({
            "name": name, "lon": _num(lon, 3), "lat": _num(lat, 3),
            "normal_kt": _num(normal.get(name, np.nan) / 1e3),
            "status": str(row["status"]) if row is not None else "insufficient_data",
            "ratio": _num(row["ratio_7d"], 4) if row is not None else None,
            "obs_kt": _num(row["observed_7d"] / max(row["n_valid_7d"], 1) / 1e3) if row is not None else None,
            "exp_kt": _num(row["expected_7d"] / max(row["n_valid_7d"], 1) / 1e3) if row is not None else None,
            "spell": None if sp is None else {
                "since": _day(sp["start_date"]), "direction": sp["direction"], "trigger": sp["trigger"],
                "days": int(sp["days"]), "mean_ratio": _num(sp["mean_ratio"], 4),
                "gap_mt": _num(sp["cumulative_gap"] / 1e6, 0)},
            "alerts_per_year": _num(per_year.get(name, np.nan), 2),
        })
    return out


def weekly_series(primary: pd.DataFrame, weeks: pd.DatetimeIndex) -> dict[str, dict]:
    sel = primary[primary["date"].isin(weeks)]
    out = {}
    for name, g in sel.groupby("portname"):
        p = _per_day(g.sort_values("date")).set_index("date").reindex(weeks)
        out[name] = {k: [_num(v) for v in p[k]] for k in ("obs", "exp", "lo", "hi")}
        out[name]["status"] = "".join(STATUS_CODE.get(s, "x") if isinstance(s, str) else "x" for s in p["status"])
    return out


def stories(primary: pd.DataFrame, spells: pd.DataFrame) -> list[dict]:
    episodes = {(e.name, e.portname): e for e in EPISODES}
    out = []
    for s in STORIES:
        panels = []
        for name in s["chokepoints"]:
            g = primary[(primary["portname"] == name) & (primary["date"] >= s["since"])].sort_values("date")
            p = _per_day(g)
            ep = episodes.get((s["event"], name))
            spell = spells[(spells["portname"] == name) & spells["ongoing"]].sort_values("start_date").tail(1)
            sp = spell.iloc[0] if len(spell) else None
            panels.append({
                "name": name, "start": _day(p["date"].min()),
                "obs": [_num(v) for v in p["obs"]], "exp": [_num(v) for v in p["exp"]],
                "lo": [_num(v) for v in p["lo"]], "hi": [_num(v) for v in p["hi"]],
                "event_start": str(ep.start) if ep else None, "event_note": ep.note if ep else None,
                "alert_since": None if sp is None else _day(sp["start_date"]),
                "alert_trigger": None if sp is None else sp["trigger"],
                "direction": None if sp is None else sp["direction"],
                "mean_ratio": None if sp is None else _num(sp["mean_ratio"], 4),
                "gap_mt": None if sp is None else _num(sp["cumulative_gap"] / 1e6, 0),
                "ratio_now": _num(g["ratio_7d"].iloc[-1], 4) if len(g) else None,
            })
        out.append({"key": s["key"], "title": s["title"], "marker": s["marker"], "panels": panels})
    return out


def network(response: pd.DataFrame) -> dict[str, dict]:
    out = {}
    for event in ("red_sea", "hormuz"):
        r = response[response["event"] == event] if len(response) else response
        if r.empty:
            continue
        r = r.sort_values("ratio", ascending=False)
        out[event] = {
            "source": r["source"].iloc[0], "anchor": _day(r["anchor"].iloc[0]),
            "window_days": int(r["window_days"].iloc[0]),
            "nodes": [{"name": x.portname, "ratio": _num(x.ratio, 4), "share": _num(x.share_of_source_loss, 4),
                       "p": _num(x.p_value, 3), "edge": x.edge} for x in r.itertuples()],
        }
    return out


def corridor(balance: pd.DataFrame, weeks: pd.DatetimeIndex) -> dict:
    c = balance[(balance["metric"] == PRIMARY_METRIC) & (balance["corridor"] == "red_sea")].sort_values("date")
    c = c.dropna(subset=["rerouted_share"])
    if c.empty:
        return {}
    w = c[c["date"].isin(weeks)]
    last = c.iloc[-1]
    return {
        "dates": [_day(d) for d in w["date"]],
        "share": [_num(v, 4) for v in w["rerouted_share"]],
        "p05": [_num(v, 4) for v in w["share_p05"]], "p95": [_num(v, 4) for v in w["share_p95"]],
        "lost_kt": [_num(v / 1e3) for v in w["lost_per_day"]],
        "rerouted_kt": [_num(v / 1e3) for v in w["rerouted_per_day"]],
        "now": {"share": _num(last["rerouted_share"], 4), "p05": _num(last["share_p05"], 4),
                "p95": _num(last["share_p95"], 4), "lost_kt": _num(last["lost_per_day"] / 1e3),
                "rerouted_kt": _num(last["rerouted_per_day"] / 1e3), "growth_index": _num(last["growth_index"], 3)},
    }


def tonne_miles(rerouted_kt: float | None, routes_cache: Path | None) -> dict | None:
    """Extra tonne-miles a year from the rerouted volume (equal-weight average detour)."""
    if rerouted_kt is None or routes_cache is None:
        return None
    try:
        from . import physical

        routes = physical.route_table(routes_cache)
    except Exception as exc:  # searoute missing or the graph failed: the page shows the rest
        log.warning("tonne-miles skipped: %s", exc)
        return None
    pairs = physical.rerouted_pairs(routes, "red_sea_closed_no_panama")
    pairs = pairs[(pairs["origin"] != "Red Sea") & (pairs["destination"] != "Red Sea")]
    tm = physical.extra_tonne_miles(rerouted_kt * 1e3, pairs)
    return {"mean_extra_nm": _num(tm["mean_extra_nm"], 0),
            "billion_per_year": _num(tm["extra_billion_tonne_miles_per_year"], 0)}


def model_card(t: dict[str, pd.DataFrame], gold: Path) -> dict:
    info = t.get("run_info", pd.DataFrame())
    promo, health = _json(gold / "promotion.json"), _json(gold / "health.json")
    checks = t.get("health", pd.DataFrame())
    challengers = [{"kind": c.get("kind"), "version": c.get("version"), "promoted": bool(c.get("promote")),
                    "checks": [{"horizon": k.get("horizon"), "check": k.get("check"),
                                "champion": _num(k.get("champion"), 4), "challenger": _num(k.get("challenger"), 4),
                                "passed": bool(k.get("passed"))} for k in c.get("checks", [])]}
                   for c in promo.get("challengers", [])]
    rule = PromotionRule()
    return {
        "model": info["model"].iloc[0] if len(info) else promo.get("champion_kind"),
        "version": str(info["model_version"].iloc[0]) if len(info) else str(promo.get("champion")),
        "scored_at": _day(info["scored_at"].iloc[0]) if len(info) else None,
        "challengers": challengers,
        "rule": {"min_wape_gain": rule.min_wape_gain, "coverage_95": list(rule.coverage_95)},
        "health": health.get("status"),
        "checks": [{"check": r.check, "value": _num(r.value, 3), "threshold": str(r.threshold), "status": r.status}
                   for r in checks.itertuples()] if len(checks) else [],
    }


def kpis(cps: list[dict], corr: dict, tm: dict | None) -> dict:
    by = {c["name"]: c for c in cps}
    return {
        "below_normal": sum(c["status"] in ALERTS for c in cps),
        "above_normal": sum(c["status"] == "surge" for c in cps),
        "monitored": len(cps),
        "bab_el_mandeb": by.get("Bab el-Mandeb Strait", {}).get("ratio"),
        "hormuz": by.get("Strait of Hormuz", {}).get("ratio"),
        "cape": by.get("Cape of Good Hope", {}).get("ratio"),
        "rerouted_share": corr.get("now", {}).get("share"),
        "rerouted_p05": corr.get("now", {}).get("p05"),
        "rerouted_p95": corr.get("now", {}).get("p95"),
        "tonne_miles_bn": tm["billion_per_year"] if tm else None,
    }


def lane_geometries() -> list[dict]:
    """Sea-lane polylines from searoute (cached in docs/data/lanes.json: the graph does not change)."""
    import warnings

    import searoute as sr

    out = []
    for lane in LANES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            f = sr.searoute(list(REGIONS[lane["origin"]]), list(REGIONS[lane["destination"]]), units="naut",
                            restrictions=["northwest", *lane["restrictions"]])
        coords, last = [], None
        for lon, lat in f.geometry["coordinates"]:
            pt = [round(lon, 2), round(lat, 2)]
            if pt != last:
                coords.append(pt)
            last = pt
        out.append({"key": lane["key"], "label": lane["label"], "gate": lane["gate"],
                    "nm": _num(f.properties.get("length"), 0), "coordinates": coords})
    return out


# ----------------------------------------------------------------------------- entry point
def build(gold: str | Path, site: str | Path, routes_cache: str | Path | None = None,
          settings: Settings | None = None) -> Path:
    """Write docs/data/dashboard.json (and lanes.json once). Returns the data folder."""
    gold, data = Path(gold), Path(site) / "data"
    data.mkdir(parents=True, exist_ok=True)
    t = _read(gold)
    daily = t["monitor_daily"]
    primary = daily[daily["metric"] == PRIMARY_METRIC]
    spells = t.get("spells", pd.DataFrame(columns=["portname", "ongoing", "start_date"]))
    weeks = weekly_dates(primary)
    cps = chokepoint_table(primary, spells, t.get("alerts_outside_episodes", pd.DataFrame()))
    corr = corridor(t.get("corridor_balance", pd.DataFrame(columns=["metric", "corridor", "date", "rerouted_share"])),
                    weeks)
    tm = tonne_miles(corr.get("now", {}).get("rerouted_kt"), Path(routes_cache) if routes_cache else None)
    lag = t.get("publication_lag", pd.DataFrame())
    payload = {
        "meta": {
            "last_date": _day(primary["date"].max()),
            "snapshot_date": _day(lag["snapshot_date"].iloc[0]) if len(lag) else None,
            "publication_lag_days": int(lag["publication_lag_days"].iloc[0]) if len(lag) else None,
            "metric": "Transit trade volume, kt per day (7-day average)",
            "source": "IMF PortWatch (Daily Chokepoints Data), https://portwatch.imf.org",
            "materiality": (settings or Settings()).min_effect,
        },
        "kpis": kpis(cps, corr, tm),
        "chokepoints": cps,
        "weeks": [_day(d) for d in weeks],
        "series": weekly_series(primary, weeks),
        "episodes": [{"name": e.name, "chokepoint": e.portname, "start": str(e.start),
                      "end": str(e.end) if e.end else None, "note": e.note} for e in EPISODES],
        "stories": stories(primary, spells),
        "network": network(t.get("network_response", pd.DataFrame())),
        "corridor": corr,
        "tonne_miles": tm,
        "model": model_card(t, gold),
        "lanes": [{k: lane[k] for k in ("key", "label", "gate")} for lane in LANES],
    }
    (data / "dashboard.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    lanes = data / "lanes.json"
    if not lanes.exists():
        try:
            lanes.write_text(json.dumps(lane_geometries(), separators=(",", ":")))
        except Exception as exc:  # no searoute: the map still works without lanes
            log.warning("sea lanes skipped: %s", exc)
    log.info("dashboard data written to %s", data)
    return data
