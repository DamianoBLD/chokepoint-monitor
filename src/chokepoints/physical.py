"""The physical network: where ships can go, from the `searoute` maritime graph.

Nodes are macro-regions (one representative port each) and the chokepoints routes pass
through; a route is the shortest sea path between two regions. Closing a passage and routing
again gives, for every chokepoint, a prediction of where traffic should go and how much
longer the trips get. That prediction is then checked against what the network analysis
measured (`network.py`).

Simplifications, stated where the results are shown:
- every pair of regions has the same weight (no origin-destination volumes);
- shortest distance, not cost: canal tolls, draft and size limits, insurance and speed are
  ignored. A scenario that also excludes Panama is given for Asia-Europe trade, whose largest
  ships cannot use it.
"""
from __future__ import annotations

import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

# representative port, on the water, for each macro-region (lon, lat)
REGIONS: dict[str, tuple[float, float]] = {
    "North Europe": (4.0, 51.95),          # Rotterdam
    "West Mediterranean": (-0.3, 39.45),   # Valencia
    "East Mediterranean": (23.6, 37.9),    # Piraeus
    "Black Sea": (37.8, 44.7),             # Novorossiysk
    "US East Coast": (-74.0, 40.5),        # New York
    "US Gulf": (-94.8, 29.3),              # Houston
    "US West Coast": (-118.3, 33.7),       # Los Angeles
    "Brazil": (-46.3, -24.0),              # Santos
    "West Africa": (3.4, 6.4),             # Lagos
    "South Africa": (31.0, -29.9),         # Durban
    "Red Sea": (39.1, 21.5),               # Jeddah
    "Persian Gulf": (50.2, 26.6),          # Ras Tanura
    "India": (72.8, 18.9),                 # Mumbai
    "Southeast Asia": (103.8, 1.25),       # Singapore
    "China": (122.0, 31.0),                # Shanghai
    "North Asia": (129.0, 35.0),           # Busan
    "Australia": (118.6, -20.3),           # Port Hedland
}

# chokepoints matched by distance to the route (lon, lat, radius km); names as in PortWatch
CHOKEPOINTS: dict[str, tuple[float, float, float]] = {
    "Suez Canal": (32.35, 30.6, 80),
    "Bab el-Mandeb Strait": (43.4, 12.6, 120),
    "Strait of Hormuz": (56.5, 26.5, 120),
    "Malacca Strait": (100.4, 3.0, 200),
    "Cape of Good Hope": (19.0, -35.5, 450),
    "Panama Canal": (-79.7, 9.1, 80),
    "Gibraltar Strait": (-5.6, 35.95, 80),
    "Bosporus Strait": (29.05, 41.1, 60),
    "Dover Strait": (1.5, 51.0, 80),
    "Taiwan Strait": (119.5, 24.5, 150),
    "Korea Strait": (129.0, 34.3, 120),
    "Luzon Strait": (121.0, 20.5, 200),
    "Sunda Strait": (105.8, -6.0, 100),
    "Lombok Strait": (115.7, -8.7, 100),
    "Makassar Strait": (118.0, -2.0, 150),
    "Torres Strait": (142.5, -10.5, 120),
    "Magellan Strait": (-70.5, -53.5, 150),
    "Yucatan Channel": (-85.8, 21.8, 120),
    "Windward Passage": (-73.8, 20.0, 100),
    "Mona Passage": (-67.9, 18.3, 80),
    "Oresund Strait": (12.7, 55.95, 60),
    "Tsugaru Strait": (140.6, 41.55, 60),
    "Ombai Strait": (125.0, -8.4, 100),
    "Balabac Strait": (117.0, 7.8, 80),
    "Mindoro Strait": (120.5, 12.5, 100),
    "Bohai Strait": (121.0, 38.3, 80),
    "Kerch Strait": (36.5, 45.3, 40),
    "Bering Strait": (-169.0, 65.8, 100),
}
PASSAGES = {  # searoute's own passage names
    "suez": "Suez Canal", "babalmandab": "Bab el-Mandeb Strait", "ormuz": "Strait of Hormuz",
    "panama": "Panama Canal", "gibraltar": "Gibraltar Strait", "bosporus": "Bosporus Strait",
    "malacca": "Malacca Strait",
}
# A scenario reroutes only the pairs whose baseline route crosses a closed passage; `avoid`
# lists passages those rerouted ships cannot use either (Panama is too small for the largest
# Asia-Europe ships, and was itself restricted in 2023-24).
SCENARIOS: dict[str, dict[str, tuple[str, ...]]] = {
    "red_sea_closed": {"closed": ("babalmandab",), "avoid": ()},
    "red_sea_closed_no_panama": {"closed": ("babalmandab",), "avoid": ("panama",)},
    "hormuz_closed": {"closed": ("ormuz",), "avoid": ()},
    "panama_closed": {"closed": ("panama",), "avoid": ()},
}
NM_PER_KM = 1 / 1.852


def _distance_to_route_km(point: tuple[float, float], coords: list) -> float:
    """Shortest distance from a point to a lon/lat polyline, in a local flat projection."""
    lon0, lat0 = point
    c = np.asarray(coords, dtype=float)
    dlon = (c[:, 0] - lon0 + 180) % 360 - 180
    x = dlon * np.cos(np.radians(lat0)) * 111.32
    y = (c[:, 1] - lat0) * 110.57
    if len(c) == 1:
        return float(np.hypot(x[0], y[0]))
    ax, ay, bx, by = x[:-1], y[:-1], x[1:], y[1:]
    dx, dy = bx - ax, by - ay
    seg = dx * dx + dy * dy
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.clip(np.where(seg > 0, -(ax * dx + ay * dy) / seg, 0.0), 0, 1)
    return float(np.min(np.hypot(ax + u * dx, ay + u * dy)))


def route(origin: str, destination: str, restrictions: tuple[str, ...]) -> dict:
    import searoute as sr

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        feature = sr.searoute(list(REGIONS[origin]), list(REGIONS[destination]), units="naut",
                              return_passages=True, restrictions=["northwest", *restrictions])
    length = float(feature.properties.get("length", 0) or 0)
    coords = feature.geometry["coordinates"] if length > 0 else []
    passed = {PASSAGES[p] for p in feature.properties.get("traversed_passages", []) if p in PASSAGES}
    if coords:
        passed |= {name for name, (lon, lat, radius) in CHOKEPOINTS.items()
                   if _distance_to_route_km((lon, lat), coords) <= radius}
    return {"origin": origin, "destination": destination, "reachable": length > 0,
            "nm": length if length > 0 else np.nan, "chokepoints": sorted(passed)}


def route_table(cache: str | Path | None = None) -> pd.DataFrame:
    """Every region pair under every scenario. Cached: the maritime graph does not change."""
    if cache and Path(cache).exists():
        df = pd.read_parquet(cache)
        df["chokepoints"] = df["chokepoints"].map(list)
        return df
    base = {(a, b): route(a, b, ()) for a, b in combinations(REGIONS, 2)}
    rows = [{"scenario": "baseline", **r} for r in base.values()]
    for scenario, spec in SCENARIOS.items():
        closed_names = {PASSAGES[p] for p in spec["closed"]}
        for (a, b), r in base.items():
            hit = closed_names & set(r["chokepoints"])
            new = route(a, b, spec["closed"] + spec["avoid"]) if hit else r
            rows.append({"scenario": scenario, **new})
    df = pd.DataFrame(rows)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
    return df


def node_impact(routes: pd.DataFrame) -> pd.DataFrame:
    """Per scenario and chokepoint: how many region pairs route through it, against baseline."""
    base = routes[routes["scenario"] == "baseline"].set_index(["origin", "destination"])
    n_pairs = len(base)
    rows = []
    for scenario, g in routes[routes["scenario"] != "baseline"].groupby("scenario", sort=False):
        g = g.set_index(["origin", "destination"])
        changed = g.index[[set(g.at[i, "chokepoints"]) != set(base.at[i, "chokepoints"]) or
                           not g.at[i, "reachable"] for i in g.index]]
        for name in CHOKEPOINTS:
            before = sum(name in c for c in base["chokepoints"])
            after = sum(name in c for c in g.loc[g["reachable"], "chokepoints"])
            delta = after - before
            rows.append({
                "scenario": scenario, "chokepoint": name,
                "pairs_before": before, "pairs_after": after, "delta_pairs": delta,
                "betweenness_before": before / n_pairs, "betweenness_after": after / n_pairs,
                "predicted": "up" if delta > 0 else ("down" if delta < 0 else "none"),
            })
        rerouted = g.loc[changed]
        reach = rerouted["reachable"]
        extra = rerouted.loc[reach, "nm"] - base.loc[rerouted.index[reach], "nm"]
        rows.append({
            "scenario": scenario, "chokepoint": "(all pairs)", "pairs_before": n_pairs,
            "pairs_after": int(g["reachable"].sum()), "delta_pairs": int(len(rerouted)),
            "stranded_pairs": int((~reach).sum()),
            "mean_extra_nm": float(extra.mean()) if len(extra) else 0.0,
            "mean_extra_pct": float((extra / base.loc[rerouted.index[reach], "nm"]).mean()) if len(extra) else 0.0,
        })
    return pd.DataFrame(rows)


def rerouted_pairs(routes: pd.DataFrame, scenario: str) -> pd.DataFrame:
    base = routes[routes["scenario"] == "baseline"].set_index(["origin", "destination"])
    g = routes[routes["scenario"] == scenario].set_index(["origin", "destination"])
    out = g.join(base[["nm", "chokepoints"]], rsuffix="_before")
    moved = [set(a) != set(b) or not r for a, b, r in zip(out["chokepoints"], out["chokepoints_before"],
                                                          out["reachable"], strict=True)]
    out = out[moved].reset_index()
    out["extra_nm"] = out["nm"] - out["nm_before"]
    return out


OBSERVED_DIRECTION = {"substitute": "up", "co-disrupted": "down", "source": "down", "none": "none"}


def predicted_vs_observed(impact: pd.DataFrame, response: pd.DataFrame, scenario: str, event: str) -> pd.DataFrame:
    """Does the shortest-path prediction match the measured response, node by node?"""
    pred = impact[(impact["scenario"] == scenario) & (impact["chokepoint"] != "(all pairs)")]
    obs = response[response["event"] == event][["portname", "ratio", "p_value", "edge"]] if len(response) else None
    if obs is None or obs.empty:
        return pd.DataFrame()
    out = pred.merge(obs, left_on="chokepoint", right_on="portname", how="inner")
    out = out[~out["edge"].isin(["confounded", "untested"])].copy()
    out["observed"] = out["edge"].map(OBSERVED_DIRECTION)
    out["agree"] = out["predicted"] == out["observed"]
    return out[["chokepoint", "pairs_before", "pairs_after", "predicted", "ratio", "p_value", "observed", "agree"]]


def extra_tonne_miles(rerouted_tonnes_per_day: float, pairs: pd.DataFrame) -> dict:
    """Extra tonne-miles per year if the rerouted volume makes the average detour of the
    rerouted pairs (equal weights)."""
    detour = pairs.loc[pairs["reachable"], "extra_nm"]
    mean_nm = float(detour.mean()) if len(detour) else np.nan
    per_year = rerouted_tonnes_per_day * mean_nm * 365
    return {"rerouted_t_per_day": rerouted_tonnes_per_day, "mean_extra_nm": mean_nm,
            "extra_billion_tonne_miles_per_year": per_year / 1e9}
