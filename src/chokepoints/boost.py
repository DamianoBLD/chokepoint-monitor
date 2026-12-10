"""Challenger baseline: one gradient-boosted model across every chokepoint and metric.

It answers the same question as the harmonic champion (what would this series carry on day t,
given only data up to the origin?) through the same interface, so the backtest, the band
calibration, the monitor and the promotion rule treat the two identically.

Causality: boosters are retrained every `refit_months` on samples whose target day is before
the cutoff, and an origin uses the latest booster whose cutoff is not after it. Features are
built by one function at training and scoring time, so they cannot drift apart.

Target: log1p(value on the target day) minus the log level of the 28 usable days before the
origin. Features: recent levels, last year's seasonal change between origin and target,
year-on-year growth, horizon, calendar of the target day, chokepoint and metric.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .baseline import SeriesModel, days_from_cny

FEATURES = [
    "lvl7", "lvl91", "yoy", "season_ly", "horizon", "t_doy_sin", "t_doy_cos", "t_doy_sin2",
    "t_doy_cos2", "t_dow", "t_cny", "o_doy_sin", "o_doy_cos", "series", "metric_id",
]
CATEGORICAL = ["t_dow", "series", "metric_id"]


@dataclass(frozen=True)
class BoostParams:
    """Fixed before any result on real data was seen (see README, model selection)."""

    num_leaves: int = 31
    learning_rate: float = 0.05
    n_estimators: int = 300
    min_child_samples: int = 100
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    refit_months: int = 6
    origin_step_days: int = 14
    horizons: tuple[int, ...] = (*range(1, 15), *range(21, 366, 14))
    seed: int = 7


def _window_means(y: np.ndarray, usable: np.ndarray):
    v = np.where(usable, y, 0.0)
    cs = np.concatenate([[0.0], np.cumsum(v)])
    cn = np.concatenate([[0], np.cumsum(usable.astype(int))])

    def mean(lo, hi, min_count=1):
        """Mean of usable values in [lo, hi] (arrays or ints); NaN when too few."""
        lo = np.clip(lo, 0, len(y))
        hi = np.clip(hi + 1, 0, len(y))
        s, c = cs[hi] - cs[lo], cn[hi] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c >= min_count, s / np.maximum(c, 1), np.nan)

    return mean


def features(model: SeriesModel, origin: int, excluded: np.ndarray, targets: np.ndarray,
             series_code: int, metric_code: int) -> pd.DataFrame | None:
    """Feature rows for (origin, each target day), from data up to the origin only."""
    usable = model.valid & ~excluded
    usable = usable & (np.arange(len(usable)) <= origin)
    mean = _window_means(model.y, usable)
    base = mean(origin - 27, origin, 10)
    if np.isnan(base):
        return None
    lvl = np.log1p(base)
    o = origin
    t = np.asarray(targets)
    ly_t = mean(t - 367, t - 361, 3)  # around the target day, a year earlier
    ly_o = mean(o - 378, o - 350, 10)  # around the origin, a year earlier
    ly_t = np.where(t - 361 <= o, ly_t, np.nan)
    dates = model.dates[t]
    doy = 2 * np.pi * dates.day_of_year.to_numpy() / 365.25
    odoy = 2 * np.pi * model.dates[o].day_of_year / 365.25
    cny = days_from_cny(dates).astype(float)
    return pd.DataFrame({
        "lvl7": np.log1p(mean(o - 6, o, 3)) - lvl,
        "lvl91": np.log1p(mean(o - 90, o, 30)) - lvl,
        "yoy": np.log1p(mean(o - 90, o, 30)) - np.log1p(mean(o - 455, o - 365, 30)),
        "season_ly": np.log1p(ly_t) - np.log1p(ly_o),
        "horizon": (t - o).astype(float),
        "t_doy_sin": np.sin(doy), "t_doy_cos": np.cos(doy),
        "t_doy_sin2": np.sin(2 * doy), "t_doy_cos2": np.cos(2 * doy),
        "t_dow": dates.day_of_week.to_numpy(),
        "t_cny": np.where(np.abs(cny) <= 30, cny, np.nan),
        "o_doy_sin": np.sin(odoy), "o_doy_cos": np.cos(odoy),
        "series": series_code, "metric_id": metric_code,
        "_level": lvl,
    })


def _smearing(resid: pd.Series, key: pd.Series) -> dict[str, float]:
    """Duan's smearing factor per series, on residuals within 4 robust sigmas.

    Same rule as the harmonic champion. One factor for all series would be dominated by
    zero-inflated series, where a target day far above a near-zero level gives exp(+12).
    """
    out = {}
    for k, r in resid.groupby(key):
        mad = 1.4826 * np.median(np.abs(r - np.median(r)))
        kept = r[np.abs(r - np.median(r)) <= 4 * mad] if mad > 0 else r
        out[k] = float(np.mean(np.exp(kept)))
    return out


class GlobalBoost:
    """The trained boosters, one per cutoff, plus the codes of series and metrics."""

    def __init__(self, params: BoostParams | None = None):
        self.params = params or BoostParams()
        self.boosters: dict[pd.Timestamp, lgb.Booster] = {}
        self.smear: dict[pd.Timestamp, dict[str, float]] = {}
        self.series_codes: dict[str, int] = {}
        self.metric_codes: dict[str, int] = {}

    # ---------------------------------------------------------------- training
    def _codes(self, model: SeriesModel) -> tuple[int, int]:
        s = self.series_codes.setdefault(model.portid, len(self.series_codes))
        m = self.metric_codes.setdefault(model.metric, len(self.metric_codes))
        return s, m

    def samples(self, models: list[SeriesModel], excluded: dict) -> pd.DataFrame:
        p = self.params
        horizons = np.array(p.horizons)
        frames = []
        for model in models:
            s_code, m_code = self._codes(model)
            exc = excluded[(model.portid, model.metric)]
            usable = model.valid & ~exc
            for o in range(60, len(model) - 1, p.origin_step_days):
                if exc[o]:
                    continue
                t = o + horizons
                t = t[t < len(model)]
                t = t[usable[t]]
                if not len(t):
                    continue
                f = features(model, o, exc, t, s_code, m_code)
                if f is None:
                    continue
                f["target"] = model.z[t] - f["_level"]
                f["target_day"] = model.dates[t]
                frames.append(f)
        return pd.concat(frames, ignore_index=True)

    def cutoffs(self, first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
        start = pd.Timestamp(first.year + 1, 1, 1)
        return list(pd.date_range(start, last, freq=f"{self.params.refit_months}MS"))

    def fit(self, models: list[SeriesModel], excluded: dict) -> GlobalBoost:
        data = self.samples(models, excluded)
        first = min(m.dates[0] for m in models)
        last = max(m.dates[-1] for m in models)
        p = self.params
        for cut in self.cutoffs(first, last):
            train = data[data["target_day"] < cut]
            if len(train) < 1000:
                continue
            booster = lgb.train(
                {
                    "objective": "l2", "num_leaves": p.num_leaves, "learning_rate": p.learning_rate,
                    "min_child_samples": p.min_child_samples, "bagging_fraction": p.subsample,
                    "bagging_freq": p.subsample_freq, "feature_fraction": p.colsample_bytree,
                    "seed": p.seed, "verbose": -1, "num_threads": 0, "deterministic": True,
                },
                lgb.Dataset(train[FEATURES], train["target"], categorical_feature=CATEGORICAL),
                num_boost_round=p.n_estimators,
            )
            resid = pd.Series(train["target"].to_numpy() - booster.predict(train[FEATURES]), index=train.index)
            self.boosters[cut] = booster
            self.smear[cut] = _smearing(resid, train["series"].astype(str) + "|" + train["metric_id"].astype(str))
        return self

    # ---------------------------------------------------------------- scoring
    def booster_for(self, origin_day: pd.Timestamp):
        usable = [c for c in self.boosters if c <= origin_day + pd.Timedelta(days=1)]
        if not usable:
            return None, None
        cut = max(usable)
        return self.boosters[cut], self.smear[cut]

    def wrap(self, model: SeriesModel) -> BoostSeries:
        return BoostSeries(model.portid, model.portname, model.metric, model.dates, model.y,
                           model.settings, booster=self)

    # ---------------------------------------------------------------- persistence
    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        meta = {
            "params": {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self.params).items()},
            "cutoffs": {str(c.date()): self.smear[c] for c in self.boosters},
            "series_codes": self.series_codes, "metric_codes": self.metric_codes,
        }
        (folder / "boost.json").write_text(json.dumps(meta, indent=2))
        for cut, booster in self.boosters.items():
            booster.save_model(str(folder / f"booster_{cut.date()}.txt"))

    @classmethod
    def load(cls, folder: str | Path) -> GlobalBoost:
        folder = Path(folder)
        meta = json.loads((folder / "boost.json").read_text())
        params = {k: tuple(v) if isinstance(v, list) else v for k, v in meta["params"].items()}
        out = cls(BoostParams(**params))
        out.series_codes, out.metric_codes = meta["series_codes"], meta["metric_codes"]
        for day, smear in meta["cutoffs"].items():
            cut = pd.Timestamp(day)
            out.boosters[cut] = lgb.Booster(model_file=str(folder / f"booster_{day}.txt"))
            out.smear[cut] = smear
        return out


class BoostSeries(SeriesModel):
    """A series whose baseline comes from the global booster instead of the harmonic fit."""

    kind = "lightgbm"

    def __init__(self, *args, booster: GlobalBoost, **kwargs):
        self.booster = booster
        super().__init__(*args, **kwargs)

    def with_values(self, y: np.ndarray) -> BoostSeries:
        return BoostSeries(self.portid, self.portname, self.metric, self.dates, y, self.settings,
                           booster=self.booster)

    def _forecast(self, origin: int, excluded: np.ndarray, end: int) -> np.ndarray | None:
        booster, smear = self.booster.booster_for(self.dates[origin])
        if booster is None or self.portid not in self.booster.series_codes:
            return None
        # rolling origins need two weeks ahead, backtests a year, anchored origins everything
        if end <= origin + 35:
            end = origin + 35
        elif end <= origin + 366:
            end = origin + 366
        else:
            end = len(self.y) - 1
        end = min(end, len(self.y) - 1)
        t = np.arange(origin + 1, end + 1)
        if not len(t):
            return np.array([])
        f = features(self, origin, excluded, t, self.booster.series_codes[self.portid],
                     self.booster.metric_codes.get(self.metric, -1))
        if f is None:
            return None
        key = f"{self.booster.series_codes[self.portid]}|{self.booster.metric_codes.get(self.metric, -1)}"
        z = f["_level"].to_numpy() + booster.predict(f[FEATURES])
        return np.clip(np.exp(z) * smear.get(key, 1.0) - 1.0, 0.0, None)
