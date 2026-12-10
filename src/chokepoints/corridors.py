"""Corridor balance: of the volume lost at a chokepoint, how much reappears on the alternatives.

    lost(t)     = sum over the window of (baseline - observed) at the primary node
    rerouted(t) = sum over the window of (observed - baseline) at the alternative nodes
    share(t)    = rerouted / lost

The remainder (lost - rerouted) did not move by sea on that corridor in the window: shifted
to other routes or modes, delayed, or not traded at all.

Long disruptions need one more step. A baseline anchored before the disruption freezes the
pre-crisis level; after three years that ignores how much world shipping grew meanwhile, and
the error does not cancel: it understates `lost` and overstates `rerouted`. So, while the
primary node is anchored, baselines are scaled by a growth index built from donor
chokepoints: observed / baseline frozen at the same anchor, over donors that are neither on
the corridor (they absorb the spillover, which would bias the index) nor disrupted
themselves since the anchor.

Uncertainty: what each node would have carried without the disruption is uncertain. For each
node the log ratio under normal conditions is drawn from its calibrated quantiles at the
current horizon and the share is recomputed for every draw. Draws are independent across
nodes and 7-day errors are applied to the longer window: both make the interval wider, not
narrower.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import SeriesModel
from .calibration import Band
from .config import CORRIDORS, Corridor, Settings

Models = dict[str, dict[str, SeriesModel]]


def growth_index(
    models: Models,
    masks: dict[str, np.ndarray],
    spells: pd.DataFrame,
    metric: str,
    anchor_date: pd.Timestamp,
    exclude: set[str],
    window: int,
) -> tuple[pd.Series, list[str]]:
    """Donors' observed volume over their own baseline frozen at `anchor_date`.

    A donor's own disrupted days (known episodes, detected spells) are left out day by day:
    over a multi-year disruption nearly every chokepoint has some alert, so dropping whole
    donors would leave none.
    """
    num, den, donors = None, None, []
    for pid, series in models.items():
        if pid in exclude or metric not in series:
            continue
        m = series[metric]
        if anchor_date not in m.dates:
            continue
        a = m.dates.get_loc(anchor_date)
        path = m.path(a, masks[pid])
        if path is None:
            continue
        own = masks[pid].copy()
        if not spells.empty:
            for sp in spells[spells["portid"] == pid].itertuples():
                end = sp.end_date if not pd.isna(sp.end_date) else m.dates[-1]
                own |= (m.dates >= sp.start_date) & (m.dates <= end)
        ok = m.valid & ~np.isnan(path) & ~own
        if not ok[a + 1:].any():
            continue
        o = pd.Series(np.where(ok, m.y, 0.0), index=m.dates)
        e = pd.Series(np.where(ok, path, 0.0), index=m.dates)
        num = o if num is None else num.add(o, fill_value=0.0)
        den = e if den is None else den.add(e, fill_value=0.0)
        donors.append(m.portname)
    if num is None:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([])), donors
    den_w = den.rolling(window, min_periods=window).sum()
    index = num.rolling(window, min_periods=window).sum() / den_w.where(den_w > 0)
    return index[index.index > anchor_date + pd.Timedelta(days=window)], donors


def _node(daily, portname, metric, window, multiplier=None) -> pd.DataFrame:
    g = daily[(daily["portname"] == portname) & (daily["metric"] == metric)].set_index("date").sort_index()
    ok = g["observed"].notna() & g["expected"].notna()
    expected = g["expected"] if multiplier is None else g["expected"] * multiplier.reindex(g.index).fillna(1.0)
    out = pd.DataFrame(index=g.index)
    out["observed"] = g["observed"].where(ok, 0.0).rolling(window, min_periods=window).sum()
    out["expected"] = expected.where(ok, 0.0).rolling(window, min_periods=window).sum()
    out["n_valid"] = ok.astype(int).rolling(window, min_periods=window).sum()
    out["horizon"] = g["horizon_days"]
    out["regime"] = g["regime"]
    out["portid"] = g["portid"]
    return out


def corridor_balance(
    daily: pd.DataFrame,
    band: Band,
    settings: Settings,
    models: Models | None = None,
    masks: dict[str, np.ndarray] | None = None,
    spells: pd.DataFrame | None = None,
    corridors: tuple[Corridor, ...] = CORRIDORS,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w, n_sims = settings.corridor_window_days, settings.corridor_simulations
    spells = spells if spells is not None else pd.DataFrame()
    frames = []
    for c in corridors:
        nodes = {c.primary, *c.alternatives}
        node_ids = set(daily.loc[daily["portname"].isin(nodes), "portid"].astype(str))
        primary_id = daily.loc[daily["portname"] == c.primary, "portid"].astype(str)
        primary_spells = (spells[spells["portid"] == primary_id.iloc[0]]
                          if len(primary_id) and not spells.empty else pd.DataFrame())
        for metric in sorted(daily["metric"].unique()):
            multiplier = pd.Series(dtype=float)
            donors: list[str] = []
            if models is not None and masks is not None:
                parts = []
                for sp in primary_spells.itertuples():
                    idx, donors = growth_index(models, masks, spells, metric, sp.anchor_date, node_ids, settings.window_days)
                    end = sp.end_date if not pd.isna(sp.end_date) else idx.index.max() if len(idx) else sp.start_date
                    if len(idx):
                        parts.append(idx[(idx.index >= sp.start_date) & (idx.index <= end)])
                if parts:
                    multiplier = pd.concat(parts)
            primary = _node(daily, c.primary, metric, w, multiplier)
            alts = [_node(daily, a, metric, w, multiplier) for a in c.alternatives]
            if primary.empty or any(a.empty for a in alts):
                continue
            idx = primary.index
            for a in alts:
                idx = idx.intersection(a.index)
            p = primary.loc[idx]
            al = [a.loc[idx] for a in alts]
            lost = p["expected"] - p["observed"]
            rerouted = sum(a["observed"] - a["expected"] for a in al)
            # the same balance against the frozen baselines, without the growth index
            p0 = _node(daily, c.primary, metric, w).loc[idx]
            lost0 = p0["expected"] - p0["observed"]
            rerouted0 = sum((n := _node(daily, a, metric, w).loc[idx])["observed"] - n["expected"]
                            for a in c.alternatives)
            df = pd.DataFrame({
                "corridor": c.name,
                "metric": metric,
                "date": idx,
                "lost_per_day": (lost / w).to_numpy(),
                "rerouted_per_day": (rerouted / w).to_numpy(),
                "net_loss_per_day": ((lost - rerouted) / w).to_numpy(),
                "primary_ratio": (p["observed"] / p["expected"]).to_numpy(),
                "primary_regime": p["regime"].to_numpy(),
                "growth_index": multiplier.reindex(idx).to_numpy() if len(multiplier) else np.nan,
                "lost_per_day_unadjusted": (lost0 / w).to_numpy(),
                "rerouted_share_unadjusted": (rerouted0 / lost0.where(lost0 > 0)).to_numpy(),
                "donors": ", ".join(sorted(donors)),
            })

            share = np.full(len(df), np.nan)
            lo, hi = share.copy(), share.copy()
            enough = (p["n_valid"] >= 0.7 * w).to_numpy().copy()
            for a in al:
                enough &= (a["n_valid"] >= 0.7 * w).to_numpy()
            for i in np.nonzero(enough & (lost.to_numpy() > 0))[0]:
                pi = p.iloc[i]
                draws = band.sample(pi["portid"], metric, int(pi["horizon"]), n_sims, rng)
                sim_lost = np.expm1(np.log1p(pi["expected"]) + draws) - pi["observed"]
                sim_rer = np.zeros(n_sims)
                for a in al:
                    ai = a.iloc[i]
                    draws = band.sample(ai["portid"], metric, int(ai["horizon"]), n_sims, rng)
                    sim_rer += ai["observed"] - np.expm1(np.log1p(ai["expected"]) + draws)
                if np.isnan(sim_lost).any() or np.isnan(sim_rer).any():
                    continue
                valid = sim_lost > 0
                if valid.mean() < 0.95:  # the loss itself is not clearly above zero
                    continue
                shares = sim_rer[valid] / sim_lost[valid]
                share[i] = rerouted.iloc[i] / lost.iloc[i]
                lo[i], hi[i] = np.quantile(shares, [0.05, 0.95])
            df["rerouted_share"], df["share_p05"], df["share_p95"] = share, lo, hi
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
