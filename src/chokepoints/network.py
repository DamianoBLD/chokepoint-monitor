"""How a disruption at one node moves volume across the whole network of chokepoints.

PortWatch counts transits per chokepoint, not routes, so the edges are estimated from
what every node did when one of them was disrupted:

1. Common counterfactual. At the anchor of the disruption every chokepoint's baseline is
   frozen at that same day, so all nodes are compared with the normal they had before it.
   World-wide growth after the anchor is taken out with the median observed/baseline ratio
   across nodes (robust: the few nodes the disruption moves are outliers to a median).
2. Response. Over the first `weeks` weeks, each node's volume against its frozen normal, in
   tonnes per day and as a share of the volume lost at the source.
3. Placebo test. The same measurement at random normal dates, per node, gives the
   distribution of responses when nothing happened. An edge exists only if the response is
   outside it (two-sided p below `alpha`) and at least `min_effect` in size.

Edges: `substitute` (the node gains while the source loses: traffic moved there) and
`co-disrupted` (the node loses too: same route, or the same shock). Comparing the edge sets
before and after an event is the change in the network's structure.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .baseline import SeriesModel
from .config import EPISODES, PRIMARY_METRIC, Settings

Models = dict[str, dict[str, SeriesModel]]


@dataclass(frozen=True)
class NetworkSettings:
    weeks: int = 26
    placebo_draws: int = 300
    level_days: int = Settings.level_days  # same window as the baseline level
    alpha: float = 0.05
    min_effect: float = 0.05
    seed: int = 11


def _ratio(model: SeriesModel, anchor: int, excluded: np.ndarray, days: int) -> tuple[float, float, float]:
    """(observed, expected, n days) over the `days` after `anchor`, on valid days."""
    path = model.path(anchor, excluded)
    if path is None:
        return np.nan, np.nan, 0
    sl = slice(anchor + 1, min(len(model), anchor + 1 + days))
    ok = model.valid[sl] & ~np.isnan(path[sl])
    return float(model.y[sl][ok].sum()), float(path[sl][ok].sum()), int(ok.sum())


def _responses(models: Models, masks: dict, anchor_day: pd.Timestamp, days: int,
               event_nodes: tuple[str, ...] = ()) -> pd.DataFrame:
    rows = []
    for pid, series in models.items():
        m = series[PRIMARY_METRIC]
        if anchor_day not in m.dates:
            continue
        a = m.dates.get_loc(anchor_day)
        obs, exp, n = _ratio(m, a, masks[pid], days)
        # another known episode at this node during the window: its response is not this event's
        other = bool(masks[pid][a + 1: a + 1 + days].any()) and m.portname not in event_nodes
        rows.append({"portid": pid, "portname": m.portname, "observed": obs, "expected": exp,
                     "days": n, "confounded": other})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[(df["days"] >= 0.7 * days) & (df["expected"] > 0)].copy()
    df["raw_ratio"] = df["observed"] / df["expected"]
    donors = df[~df["confounded"] & ~df["portname"].isin(event_nodes)]
    growth = float(donors["raw_ratio"].median()) if len(donors) >= 3 else 1.0
    df["growth"] = growth
    df["growth_donors"] = len(donors)
    df["ratio"] = df["raw_ratio"] / growth
    df["response_per_day"] = (df["observed"] - growth * df["expected"]) / df["days"]
    return df


def _own_busy(models: Models, masks: dict, spells: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per node: days inside its own known episodes or detected spells."""
    out = {}
    for pid, series in models.items():
        m = series[PRIMARY_METRIC]
        busy = masks[pid].copy()
        if not spells.empty:
            for sp in spells[spells["portid"] == pid].itertuples():
                end = sp.end_date if not pd.isna(sp.end_date) else m.dates[-1]
                busy |= (m.dates >= sp.start_date) & (m.dates <= end)
        out[pid] = busy
    return out


def placebo(models: Models, masks: dict, spells: pd.DataFrame, days: int, s: NetworkSettings) -> pd.DataFrame:
    """Each node's log ratio at random dates when that node itself was not disrupted.

    The condition is per node: with dozens of alerts across 28 chokepoints, there is hardly a
    half-year in which no node at all is in alert.
    """
    rng = np.random.default_rng(s.seed)
    dates = next(iter(models.values()))[PRIMARY_METRIC].dates
    lo = 400  # a year of history for the baseline
    if len(dates) - days <= lo:
        return pd.DataFrame(columns=["portid", "anchor", "log_ratio"])
    draws = rng.choice(np.arange(lo, len(dates) - days), size=min(s.placebo_draws, len(dates) - days - lo),
                       replace=False)
    busy = _own_busy(models, masks, spells)
    frames = []
    for i in draws:
        r = _responses(models, masks, dates[i], days)
        if r.empty:
            continue
        # what the placebo ratio depends on: the days that set the level at the origin and the
        # response window; alerts outside those do not touch it
        clean = [not busy[pid][max(0, i - s.level_days): i + 1 + days].any() for pid in r["portid"]]
        frames.append(r[clean].assign(anchor=dates[i]))
    if not frames:
        return pd.DataFrame(columns=["portid", "anchor", "log_ratio"])
    out = pd.concat(frames, ignore_index=True)
    out["log_ratio"] = np.log(out["ratio"])
    return out[["portid", "anchor", "log_ratio"]]


def _window_days(start, end, s: NetworkSettings) -> int:
    """Measure over the event plus two weeks, rounded up to whole 4-week blocks (so that
    events share placebo distributions), at most `weeks` weeks."""
    full = 7 * s.weeks
    if end is None or pd.isna(end):
        return full
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 14
    return int(min(full, 28 * int(np.ceil(days / 28))))


def events(models: Models, spells: pd.DataFrame, s: NetworkSettings) -> list[dict]:
    """Disruptions to analyse: each known episode (its largest losing node is the source) and
    each detected drop that no episode explains."""
    out = []
    names = {series[PRIMARY_METRIC].portname: pid for pid, series in models.items()}
    for name in dict.fromkeys(e.name for e in EPISODES):
        eps = [e for e in EPISODES if e.name == name and e.portname in names]
        if not eps or spells.empty:
            continue
        start = pd.Timestamp(min(e.start for e in eps))
        end = None if any(e.end is None for e in eps) else pd.Timestamp(max(e.end for e in eps))
        sp = spells[spells["portid"].isin([names[e.portname] for e in eps])
                    & (spells["direction"] == "down")
                    & (spells["start_date"] >= start - pd.Timedelta(days=30))
                    & (spells["start_date"] <= (end if end is not None else spells["start_date"].max()))]
        if sp.empty:
            continue
        src = sp.sort_values("cumulative_gap", ascending=False).iloc[0]
        out.append({"event": name, "source": src["portname"], "anchor": src["anchor_date"],
                    "days": _window_days(start, end, s), "nodes": tuple(e.portname for e in eps)})
    detected = spells[(spells["trigger"] == "detected") & (spells["direction"] == "down")] if not spells.empty else spells
    for sp in detected.itertuples():
        out.append({"event": f"detected:{sp.portname}:{sp.start_date.date()}", "source": sp.portname,
                    "anchor": sp.anchor_date, "days": _window_days(sp.start_date, sp.end_date, s),
                    "nodes": (sp.portname,)})
    return out


def network_response(models: Models, masks: dict, spells: pd.DataFrame,
                     s: NetworkSettings | None = None) -> pd.DataFrame:
    """One row per (event, node): response to the event and whether it is an edge."""
    s = s or NetworkSettings()
    if spells is None or spells.empty:
        return pd.DataFrame()
    nulls: dict[int, pd.DataFrame] = {}
    frames = []
    for ev in events(models, spells, s):
        days = ev["days"]
        if days not in nulls:
            nulls[days] = placebo(models, masks, spells, days, s)
        null = nulls[days]
        r = _responses(models, masks, ev["anchor"], days, ev["nodes"])
        if r.empty:
            continue
        src = r[r["portname"] == ev["source"]]
        lost = float(-src["response_per_day"].iloc[0]) if len(src) else np.nan
        r["share_of_source_loss"] = r["response_per_day"] / lost if lost and lost > 0 else np.nan
        p_values = []
        for row in r.itertuples():
            ref = null.loc[null["portid"] == row.portid, "log_ratio"].dropna()
            if len(ref) < 20:
                p_values.append(np.nan)
                continue
            centre = ref.median()
            observed = np.log(max(row.ratio, 1e-6))
            p_values.append(float(np.mean(np.abs(ref - centre) >= abs(observed - centre))))
        r["p_value"] = p_values
        material = (r["ratio"] - 1).abs() >= s.min_effect
        significant = r["p_value"] < s.alpha
        r["edge"] = np.where(~(material & significant), "none",
                             np.where(r["ratio"] > 1, "substitute", "co-disrupted"))
        r.loc[r["p_value"].isna(), "edge"] = "untested"  # too few clean placebo windows
        r.loc[r["confounded"], "edge"] = "confounded"
        r.loc[r["portname"] == ev["source"], "edge"] = "source"
        r.insert(0, "event", ev["event"])
        r.insert(1, "source", ev["source"])
        r.insert(2, "anchor", ev["anchor"])
        r.insert(3, "window_days", days)
        r["in_episode_config"] = r["portname"].isin(ev["nodes"])
        frames.append(r)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def network_tables(models: Models, masks: dict, spells: pd.DataFrame,
                   s: NetworkSettings | None = None) -> dict[str, pd.DataFrame]:
    response = network_response(models, masks, spells, s)
    edges = response[response["edge"].isin(["substitute", "co-disrupted"])] if not response.empty else response
    return {"network_response": response, "network_edges": edges}
