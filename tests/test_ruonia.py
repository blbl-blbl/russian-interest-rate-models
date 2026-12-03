"""RUONIA Vasicek simulation tests: calendar, events, shapes and units."""

import numpy as np
import pandas as pd
import pytest

from russian_rates.models.ruonia import (
    VasicekSpreadModel,
    expected_spread_paths,
    fit_ruonia_spread,
    simulate_ruonia_paths,
)


def model(*, with_events=True):
    return VasicekSpreadModel(
        a=42.0,
        b=-0.002,
        sigma=0.0295,
        initial_date=pd.Timestamp("2026-12-04"),  # Friday
        initial_spread_decimal=0.0007,
        innovations_all=np.array([-2.0, -0.5, 0.1, 0.8, 1.6]),
        innovations_normal=np.array([-0.5, -0.2, 0.3, 0.4]),
        innovations_policy_change=(
            np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
            if with_events else np.array([])
        ),
    )


def test_gaussian_reproducibility_and_daily_alignment():
    dates = pd.date_range("2026-12-07", "2026-12-15", freq="D")
    key = np.full((len(dates), 8), 14.0)
    key[2:] += 1.0  # changed on 9 Dec
    sim = simulate_ruonia_paths(dates, key, model(), seed=42)
    same = simulate_ruonia_paths(dates, key, model(), seed=42)

    assert sim.spread_pp.shape == key.shape
    assert sim.ruonia_pct.shape == key.shape
    np.testing.assert_array_equal(sim.spread_pp, same.spread_pp)
    np.testing.assert_allclose(sim.ruonia_pct, sim.key_rate_pct + sim.spread_pp)
    # First day after Friday has had a Monday OU transition, not stale Friday.
    assert not np.all(sim.spread_pp[0] == 0.07)
    # Weekend RUONIA spread stays at the most recent simulated business fixing.
    np.testing.assert_array_equal(sim.spread_pp[5], sim.spread_pp[4])
    np.testing.assert_array_equal(sim.spread_pp[6], sim.spread_pp[4])
    assert np.all(sim.event_count_per_path == 1)


def test_conditional_bootstrap_sees_only_changed_paths():
    dates = pd.date_range("2026-12-07", "2026-12-11", freq="D")
    key = np.full((len(dates), 20), 14.0)
    key[1:, :6] = 15.0  # only six paths have a change
    sim = simulate_ruonia_paths(
        dates, key, model(), method="conditional_bootstrap", seed=3
    )
    assert np.all(sim.event_count_per_path[:6] == 1)
    assert np.all(sim.event_count_per_path[6:] == 0)
    assert np.isfinite(sim.ruonia_pct).all()

    with pytest.raises(ValueError, match="Too few"):
        simulate_ruonia_paths(
            dates, key, model(with_events=False), method="conditional_bootstrap"
        )


def test_expectation_and_exact_custom_observation_schedule():
    dates = pd.date_range("2026-12-07", "2026-12-13", freq="D")
    key = np.full((len(dates), 5), 14.0)
    observed = [pd.Timestamp("2026-12-08"), pd.Timestamp("2026-12-11")]
    sim = simulate_ruonia_paths(
        dates, key, model(), observation_dates=observed, seed=2
    )
    np.testing.assert_allclose(
        sim.spread_pp[0], np.full(5, 0.07), atol=1e-12
    )
    np.testing.assert_array_equal(sim.spread_pp[2], sim.spread_pp[1])
    np.testing.assert_array_equal(sim.spread_pp[-1], sim.spread_pp[4])

    expected = expected_spread_paths(
        dates, model(), observation_dates=observed
    )
    assert expected.shape == (len(dates),)
    assert expected[0] == pytest.approx(0.07)
    assert expected[1] < expected[0]
    assert expected[2] == expected[1]


def test_simulation_input_validation():
    good = pd.date_range("2026-12-07", periods=5, freq="D")
    key = np.full((5, 2), 14.0)
    for bad_dates in [
        good.delete(2),
        good.append(pd.DatetimeIndex([good[-1]])),
    ]:
        with pytest.raises(ValueError):
            simulate_ruonia_paths(bad_dates, key[:len(bad_dates)], model())

    with pytest.raises(ValueError, match="n_paths"):
        simulate_ruonia_paths(good, np.ones((5, 0)), model())
    with pytest.raises(ValueError, match="later"):
        simulate_ruonia_paths(
            pd.date_range("2026-12-01", periods=5),
            key,
            model(),
        )
    with pytest.raises(ValueError, match="Unknown"):
        simulate_ruonia_paths(good, key, model(), method="fantasy")


def test_fit_on_synthetic_observations_and_calendar_changes():
    rng = np.random.default_rng(2026)
    days = pd.bdate_range("2024-01-02", periods=500)
    key = np.full(len(days), 14.0)
    key[80:] = 15.0
    key[150:] = 14.0
    key[230:] = 16.0
    key[310:] = 15.0
    key[400:] = 14.0
    spread = np.empty(len(days))
    spread[0] = -0.2
    for i in range(1, len(days)):
        dt = (days[i] - days[i - 1]).days / 365.0
        mu = -0.20 + (spread[i - 1] + 0.20) * np.exp(-35 * dt)
        sigma_pp = 2.8 * np.sqrt((1 - np.exp(-70 * dt)) / (70))
        spread[i] = mu + sigma_pp * rng.standard_normal()
    aligned = pd.DataFrame({
        "date": days, "spread_pp": spread, "key_rate_pct": key,
    })
    fit = fit_ruonia_spread(aligned, start="2024-01-01")
    assert fit.a > 0 and fit.sigma > 0
    assert fit.b < 0
    assert len(fit.innovations_all) == len(days) - 1
    assert len(fit.innovations_policy_change) == 5
    assert fit.initial_date == days[-1]
    assert 0 < fit.half_life_days < 80
    assert abs(fit.innovations_normal.mean()) < 1e-10
    assert abs(fit.innovations_policy_change.mean()) < 1e-10
