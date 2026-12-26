"""Checks of the frozen macro tilt and relative-size expectation recursion."""
import numpy as np
import pandas as pd
import pytest

from russian_rates.models.macro_policy import (
    PolicyForecast, calibration_sample, fit_slopes, forecast_at, macro_changes,
)
from russian_rates.models.policy_rate import DECISIONS, fit_policy_rate


@pytest.fixture
def events():
    move = np.array([.25, -.5, 0, .25, .75, 0, -.5, -.25, .25, 0., .5, 0.])
    return pd.DataFrame({
        "date": pd.date_range("2021-01-01", periods=len(move), freq="2MS"),
        "meeting_type": "regular",
        "delta_pp": move,
        "rate_before_pct": 10 + np.r_[0., move.cumsum()[:-1]],
    })


def test_release_cut_excludes_day_and_handles_missing():
    series = pd.Series([1., 3., 2., 1.5, 9.], pd.date_range("2021-01-01", periods=5, freq="MS"))
    z = macro_changes(series, -series * 3, "2021-05-01")
    np.testing.assert_allclose(z, [.5, -1.])
    assert np.isnan(macro_changes(series, series, "2021-04-01")).all()
    with pytest.raises(ValueError):
        macro_changes(series[::-1], series, "2021-05-01")


def test_calibration_is_as_of(events):
    dates = pd.date_range("2020-12-01", periods=30, freq="MS")
    x = pd.Series(np.sin(np.arange(len(dates))), dates)
    cut = pd.Timestamp("2022-07-01")
    sample = calibration_sample(events, x, -x)
    before = forecast_at(events, sample, x, -x, cut, 10.)
    assert abs(before.tilt) > .001
    events.loc[events.date >= cut, "delta_pp"] = 4.
    x.loc[cut:] = -500.
    updated = calibration_sample(events, x, -x)
    assert not updated.equals(sample)
    after = forecast_at(events, updated, x, -x, cut, 10.)
    np.testing.assert_allclose(before.expected_rates(8), after.expected_rates(8))
    np.testing.assert_allclose(fit_slopes(sample, cut), fit_slopes(updated, cut))


def test_zero_tilt_and_two_step_enumeration(events):
    model = fit_policy_rate(events, temperature=.70)
    plain = PolicyForecast(model, 14.)
    np.testing.assert_allclose(plain.probabilities(), model.probabilities())
    shifted = PolicyForecast(model, 14., .6)
    assert shifted.probabilities()[0] > plain.probabilities()[0]
    delta, p = shifted.distribution()
    second = 0.
    for step, weight in zip(delta, p):
        rate = 14. + step
        last = DECISIONS[1 - int(np.sign(step))]
        v, w = model.distribution(rate, last)
        second += weight * (rate + v @ w)
    np.testing.assert_allclose(shifted.expected_rates(2), [14., 14. + delta @ p, second])
    np.testing.assert_allclose(shifted.expected_rates(0), [14.])


def test_weighted_paths_and_effective_dates(events):
    forecast = PolicyForecast(fit_policy_rate(events, temperature=.70), 14., -.95)
    dates, paths, weights = forecast.simulate(
        "2023-01-01", "2023-01-10", ["2023-01-04", "2023-01-09"], n_paths=25000, seed=38,
    )
    assert len(dates) == 10 and np.all(paths[:3] == 14.)
    np.testing.assert_allclose(weights.sum(), 1.)
    np.testing.assert_allclose([weights[np.sign(paths[3]-14.) == j].sum() for j in [1, 0, -1]],
                               forecast.probabilities())
    np.testing.assert_allclose(paths[[0, 3, -1]] @ weights, forecast.expected_rates(2), atol=.035)
    _, unchanged, w = forecast.simulate("2023-01-01", "2023-01-10", [], n_paths=30)
    assert (unchanged == 14.).all() and np.isclose(w.sum(), 1.)
    with pytest.raises(ValueError, match="stratum"):
        forecast.simulate("2023-01-01", "2023-01-10", ["2023-01-04"], n_paths=1)


def test_reject_invalid_setup(events):
    with pytest.raises(ValueError):
        PolicyForecast(fit_policy_rate(events, size_model="Absolute"), 14.)
    with pytest.raises(ValueError):
        PolicyForecast(fit_policy_rate(events), 14., np.nan)
    with pytest.raises(ValueError):
        PolicyForecast(fit_policy_rate(events), 14.).expected_rates(-1)
