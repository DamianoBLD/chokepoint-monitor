"""What is monitored, how chokepoints are connected, and the known disruption episodes.

Everything that an analyst may want to change without touching the code lives here.
"""
from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path

# Daily series modelled for every chokepoint. In PortWatch, `capacity*` columns are estimated
# transit trade volumes in metric tons; `n_*` columns are vessel counts.
METRICS: tuple[str, ...] = (
    "capacity",
    "capacity_tanker",
    "capacity_container",
    "capacity_dry_bulk",
    "n_total",
)
# The metric that drives the state of a chokepoint (normal / disrupted). All the other metrics
# of the same chokepoint share its baseline origin, so they stay comparable.
PRIMARY_METRIC = "capacity"


@dataclass(frozen=True)
class Settings:
    """Model and alerting parameters. Defaults are the values used in production."""

    # Baseline model
    train_days: int = 3 * 365  # history used at each refit
    min_train_days: int = 365  # at least one full seasonal cycle
    level_days: int = 28  # recent normal days that set the level at the origin
    fourier_order: int = 3  # annual seasonality harmonics
    refit_every_days: int = 7  # rolling origins are refitted weekly

    # Monitoring unit: rolling window sums, never single days (AIS daily counts are noisy)
    window_days: int = 7
    min_valid_days: int = 5  # fewer valid days in the window -> insufficient data

    # Normal band and alerting
    band: tuple[float, float] = (0.025, 0.975)
    min_effect: float = 0.15  # a breach must also be material: at least 15% off the baseline
    confirm_days: int = 3  # consecutive breaches before a disruption is declared
    recover_days: int = 21  # consecutive normal days before the baseline is released
    severe_below: float = 0.5  # ratio to baseline
    critical_below: float = 0.2

    # Calibration
    max_horizon_days: int = 365  # beyond this the band of the last bucket is reused (flagged)
    calibration_split: str = "2022-07-01"  # out-of-sample evaluation starts here
    min_calibration_errors: int = 200  # fewer -> quantiles pooled across chokepoints

    # Corridors
    corridor_window_days: int = 28
    corridor_simulations: int = 1000


@dataclass(frozen=True)
class PromotionRule:
    """When a challenger replaces the champion. Fixed before any result on real data.

    Scored out of sample (origins after `Settings.calibration_split`), on the primary metric,
    as the median across chokepoints, in every horizon bucket listed. All three must hold.
    """

    buckets: tuple[int, ...] = (0, 2, 4)  # 7-13, 28-55 and 91-181 days ahead
    min_wape_gain: float = 0.05  # challenger WAPE at most 95% of the champion's
    coverage_95: tuple[float, float] = (0.92, 0.98)  # challenger band must stay honest
    interval_score_not_worse: bool = True


@dataclass(frozen=True)
class HealthThresholds:
    """Production checks run after every scoring. FAIL stops the daily job; coverage and
    drift failures trigger a retrain."""

    max_snapshot_age_days: int = 2
    max_publication_lag_days: int = 14
    window_days: int = 56  # recent period the band is checked on
    min_coverage_95: float = 0.90
    max_psi: float = 0.25
    max_missing_share: float = 0.25  # chokepoints with no data in the last 7 published days


@dataclass(frozen=True)
class Runtime:
    """Where things live on the machine that runs the monitor (see chokepoints.toml)."""

    data_dir: str = "data"
    tracking_uri: str = "sqlite:///data/mlflow.db"
    experiment: str = "chokepoint-monitor"
    registered_model: str = "chokepoint-baseline"
    model_kinds: tuple[str, ...] = ("harmonic", "lightgbm")
    site_dir: str = "docs"

    @property
    def raw(self) -> Path:
        return Path(self.data_dir) / "raw"

    @property
    def silver(self) -> Path:
        return Path(self.data_dir) / "silver"

    @property
    def gold(self) -> Path:
        return Path(self.data_dir) / "gold"

    @property
    def reports(self) -> Path:
        return Path(self.data_dir) / "reports"

    @property
    def artifacts(self) -> Path:
        return Path(self.data_dir) / "mlartifacts"

    @property
    def site(self) -> Path:
        """The static dashboard (GitHub Pages serves this folder)."""
        return Path(self.site_dir)


def load_runtime(path: str | Path = "chokepoints.toml") -> Runtime:
    path = Path(path)
    if not path.exists():
        return Runtime()
    data = tomllib.loads(path.read_text()).get("runtime", {})
    if "model_kinds" in data:
        data["model_kinds"] = tuple(data["model_kinds"])
    return Runtime(**data)


@dataclass(frozen=True)
class Episode:
    """A known disruption. Used to keep training data clean and to anchor baselines."""

    name: str
    portname: str
    start: dt.date
    end: dt.date | None  # None: still ongoing
    note: str
    source: str


# Dates checked against public sources (see `source`). Windows are deliberately generous:
# masking a few normal days costs little, training on disrupted days biases the baseline.
EPISODES: tuple[Episode, ...] = (
    Episode(
        "ever_given", "Suez Canal", dt.date(2021, 3, 23), dt.date(2021, 3, 29),
        "Canal blocked by the grounded Ever Given.",
        "Suez Canal Authority; widely reported",
    ),
    Episode(
        "panama_drought", "Panama Canal", dt.date(2023, 6, 1), dt.date(2024, 8, 31),
        "Draft limits from mid-2023, daily transit caps from late July 2023 (down to 22/day), "
        "36/day and 50 ft draft restored in August 2024.",
        "Panama Canal Authority advisories A-48-2023, A-54-2023; Bloomberg, Aug 2024",
    ),
    Episode(
        "red_sea", "Bab el-Mandeb Strait", dt.date(2023, 11, 19), None,
        "Attacks on merchant ships from November 2023 (Galaxy Leader seized on 19 Nov).",
        "IMF PortWatch blog, Mar 2024",
    ),
    Episode(
        "red_sea", "Suez Canal", dt.date(2023, 11, 19), None,
        "Same route as Bab el-Mandeb: traffic diverted around Africa.",
        "IMF PortWatch blog, Mar 2024",
    ),
    Episode(
        "red_sea", "Cape of Good Hope", dt.date(2023, 11, 19), None,
        "Receives the diverted traffic: an abnormal surge, not a new normal.",
        "IMF PortWatch blog, Mar 2024",
    ),
    Episode(
        "hormuz", "Strait of Hormuz", dt.date(2026, 2, 28), None,
        "US-Israeli strikes on Iran on 28 Feb 2026, IRGC formal closure on 2 Mar 2026.",
        "S&P Global, 28 Feb 2026; Maritime Reporter, Jun 2026",
    ),
)


@dataclass(frozen=True)
class Corridor:
    """Where traffic lost at a chokepoint can reappear.

    Only one node per route is the `primary`: Suez and Bab el-Mandeb sit on the same
    Asia-Europe route, so adding their losses would count the same ship twice.
    """

    name: str
    primary: str
    alternatives: tuple[str, ...]
    description: str


CORRIDORS: tuple[Corridor, ...] = (
    Corridor(
        "red_sea", "Bab el-Mandeb Strait", ("Cape of Good Hope",),
        "Asia-Europe trade: Red Sea and Suez vs. around Africa.",
    ),
)


def episodes_for(portname: str, episodes: tuple[Episode, ...] = EPISODES) -> list[Episode]:
    return [e for e in episodes if e.portname == portname]


def check_portnames(available: set[str], episodes=EPISODES, corridors=CORRIDORS) -> None:
    """Fail loudly if the configuration names a chokepoint that is not in the data."""
    wanted = {e.portname for e in episodes}
    for c in corridors:
        wanted |= {c.primary, *c.alternatives}
    missing = sorted(wanted - available)
    if missing:
        raise ValueError(
            f"Chokepoints in config but not in data: {missing}. Available: {sorted(available)}"
        )
