"""Baseline, calibration, monitor and corridors on series with known truth."""
import numpy as np
import pandas as pd
import pytest

from chokepoints.baseline import SeriesModel, design_matrix, window_sums
from chokepoints.calibration import Band, backtest_errors, calibrate, horizon_bucket, interval_score
from chokepoints.config import Corridor, Settings
from chokepoints.corridors import corridor_balance
from chokepoints.monitor import classify, monitor_chokepoint

S = Settings()
DATES = pd.date_range("2019-01-01", "2026-06-30", freq="D")


def normal_level(dates=DATES):
    doy = dates.day_of_year.to_numpy()
    return 1e6 * (1 + 0.1 * np.sin(2 * np.pi * doy / 365.25)) * np.where(dates.day_of_week >= 5, 0.95, 1.02)


def noisy(level, seed=0, sigma=0.1):
    return level * np.random.default_rng(seed).lognormal(0, sigma, len(level))


def model(y, name="Test Strait", pid="cp1", metric="capacity"):
    return SeriesModel(pid, name, metric, DATES, y, S)


@pytest.fixture(scope="module")
def band_for_noise():
    """Calibration of a clean series; reused for series with the same noise."""
    m = model(noisy(normal_level(), seed=1))
    calib, _ = calibrate([m], {("cp1", "capacity"): np.zeros(len(DATES), bool)}, S)
    return calib


def band_for(calib, *pids):
    rows = [calib.assign(portid=p) for p in pids]
    return Band(pd.concat(rows, ignore_index=True))


def test_design_matrix_has_expected_columns():
    X = design_matrix(DATES[:30], fourier_order=3)
    assert X.shape == (30, 1 + 6 + 6 + 3)


def test_window_sums_skip_missing_days():
    values = np.array([1, 2, np.nan, 4, 5], dtype=float)
    sums, counts = window_sums(values, ~np.isnan(values), 3)
    assert np.isnan(sums[:2]).all()
    assert sums[2:].tolist() == [3, 6, 9] and counts[2:].tolist() == [2, 2, 2]


def test_baseline_recovers_the_seasonal_normal():
    m = model(noisy(normal_level()))
    origin = len(DATES) - 200
    path = m.path(origin, np.zeros(len(DATES), bool))
    truth = normal_level()[origin + 1: origin + 180] * np.exp(0.1**2 / 2)  # mean of the lognormal
    err = np.abs(path[origin + 1: origin + 180] / truth - 1)
    assert np.median(err) < 0.03


def test_window_overlapping_the_training_data_is_not_scored():
    m = model(noisy(normal_level()))
    excluded = np.zeros(len(DATES), bool)
    assert np.isnan(m.expected_window(1000, excluded, 1003, 7))
    assert not np.isnan(m.expected_window(1000, excluded, 1007, 7))


def test_band_is_calibrated_out_of_sample(band_for_noise):
    m = model(noisy(normal_level(), seed=2))
    _, backtest = calibrate([m], {("cp1", "capacity"): np.zeros(len(DATES), bool)}, S)
    short = backtest[backtest["bucket"] == 0].iloc[0]
    assert 0.9 <= short["coverage_95"] <= 0.99
    assert short["skill_vs_flat_naive"] > 0  # beats "same as last month"


def test_backtest_never_scores_windows_inside_known_episodes():
    m = model(noisy(normal_level()))
    excluded = np.zeros(len(DATES), bool)
    excluded[1500:1600] = True
    err = backtest_errors(m, excluded)
    windows = np.stack([err["target"] - k for k in range(7)], axis=1)
    assert not excluded[windows].any()


def test_horizon_buckets_and_interval_score():
    assert horizon_bucket([7, 13, 14, 365, 900]).tolist() == [0, 0, 1, 5, 5]
    assert interval_score([0.0], [-1.0], [1.0], 0.05)[0] == 2.0
    assert interval_score([2.0], [-1.0], [1.0], 0.05)[0] == 2.0 + 40 * 1.0


def test_classify_needs_both_significance_and_size():
    assert classify(0.9, -0.2, -0.1, 0.1, S) == "normal"  # significant but only -10%
    assert classify(0.7, -0.4, -0.1, 0.1, S) == "degraded"
    assert classify(0.3, -1.2, -0.1, 0.1, S) == "severe"
    assert classify(0.05, -3.0, -0.1, 0.1, S) == "critical"
    assert classify(1.5, 0.4, -0.1, 0.1, S) == "surge"


def test_monitor_detects_a_drop_and_keeps_the_pre_disruption_baseline(band_for_noise):
    level = normal_level()
    onset = DATES.get_loc(pd.Timestamp("2025-03-01"))
    shocked = level.copy()
    shocked[onset:] *= 0.4
    m = model(noisy(shocked, seed=3))
    daily, spells = monitor_chokepoint({"capacity": m}, band_for(band_for_noise, "cp1"),
                                       np.zeros(len(DATES), bool), S)

    assert len(spells) == 1 and spells.iloc[0]["trigger"] == "detected"
    assert abs((spells.iloc[0]["start_date"] - DATES[onset]).days) <= 7
    assert spells.iloc[0]["anchor_date"] < DATES[onset]
    # a year later the baseline has not learnt the disruption as the new normal
    late = daily[daily["date"] == DATES[onset] + pd.Timedelta(days=365)].iloc[0]
    assert late["regime"] == "anchored" and 0.3 < late["ratio_7d"] < 0.5
    assert late["status"] == "severe"


def test_monitor_releases_the_baseline_after_recovery(band_for_noise):
    level = normal_level()
    onset = DATES.get_loc(pd.Timestamp("2024-03-01"))
    shocked = level.copy()
    shocked[onset: onset + 60] *= 0.3
    m = model(noisy(shocked, seed=4))
    daily, spells = monitor_chokepoint({"capacity": m}, band_for(band_for_noise, "cp1"),
                                       np.zeros(len(DATES), bool), S)
    spell = spells.iloc[0]
    assert not spell["ongoing"]
    assert DATES[onset + 60] <= spell["end_date"] <= DATES[onset + 60] + pd.Timedelta(days=30)
    assert daily["regime"].iloc[-1] == "rolling"


def test_known_episode_anchors_on_its_first_day(band_for_noise):
    m = model(noisy(normal_level(), seed=5))
    mask = np.zeros(len(DATES), bool)
    start = DATES.get_loc(pd.Timestamp("2025-01-10"))
    mask[start:] = True
    _, spells = monitor_chokepoint({"capacity": m}, band_for(band_for_noise, "cp1"), mask, S)
    assert spells.iloc[0]["trigger"] == "episode" and spells.iloc[0]["start_date"] == DATES[start]


def test_no_alarm_on_a_normal_series(band_for_noise):
    m = model(noisy(normal_level(), seed=6))
    _, spells = monitor_chokepoint({"capacity": m}, band_for(band_for_noise, "cp1"),
                                   np.zeros(len(DATES), bool), S)
    assert spells.empty


def test_corridor_share_and_growth_index(band_for_noise):
    """Primary loses 50% from the onset; the alternative receives 60% of it. All nodes grow 3%/yr."""
    years = (DATES - DATES[0]).days.to_numpy() / 365.25
    growth = 1.03 ** years
    onset = DATES.get_loc(pd.Timestamp("2024-01-01"))
    hit = np.arange(len(DATES)) >= onset
    lost = 0.5 * normal_level() * growth * hit
    series = {
        "cp1": ("Primary", normal_level() * growth - lost),
        "cp2": ("Alternative", 0.8 * normal_level() * growth + 0.6 * lost),
        "cp3": ("Donor A", 1.2 * normal_level() * growth),
        "cp4": ("Donor B", 0.7 * normal_level() * growth),
    }
    models = {pid: {"capacity": model(noisy(y, seed=i, sigma=0.05), name, pid)}
              for i, (pid, (name, y)) in enumerate(series.items())}
    mask = np.zeros(len(DATES), bool)
    masks = {pid: (hit if pid in ("cp1", "cp2") else mask) for pid in models}
    band = band_for(band_for_noise, *models)
    daily, spells = [], []
    for pid, m in models.items():
        d, s = monitor_chokepoint(m, band, masks[pid], S)
        daily.append(d)
        spells.append(s)
    daily = pd.concat(daily, ignore_index=True)
    spells = pd.concat([s for s in spells if not s.empty], ignore_index=True)

    corridor = Corridor("test", "Primary", ("Alternative",), "")
    out = corridor_balance(daily, band, S, models, masks, spells, corridors=(corridor,))
    last = out.iloc[-1]
    assert set(last["donors"].split(", ")) == {"Donor A", "Donor B"}
    assert last["growth_index"] == pytest.approx(1.03 ** 2.5, rel=0.03)
    assert last["rerouted_share"] == pytest.approx(0.6, abs=0.06)
    assert last["share_p05"] < 0.6 < last["share_p95"]
    # without the growth index the frozen baselines overstate the share
    assert last["rerouted_share_unadjusted"] > last["rerouted_share"]


def test_boost_smearing_is_per_series_and_ignores_zero_inflated_outliers():
    from chokepoints.boost import _smearing

    rng = np.random.default_rng(0)
    normal = pd.Series(rng.normal(0, 0.1, 1000))
    spiky = pd.Series(np.r_[rng.normal(0, 0.1, 990), np.full(10, 12.0)])  # traffic back after zeros
    resid = pd.concat([normal, spiky], ignore_index=True)
    key = pd.Series(["a"] * 1000 + ["b"] * 1000)
    smear = _smearing(resid, key)
    assert smear["a"] == pytest.approx(np.exp(0.1**2 / 2), rel=0.02)
    assert smear["b"] < 1.1  # one pooled factor would be exp(12) / 100, about 1600
