"""Policy-rate model regression tests: state timing, finite mixtures and paths."""

import numpy as np
import pandas as pd
import pytest

from russian_rates.models.policy_rate import (
    DECISIONS,
    direction_probabilities,
    discrete_crps,
    fit_policy_rate,
    forecast_weights,
    predictive_distribution,
    prepare_policy_history,
    simulate_policy_paths,
    temperature_scale,
    weighted_quantiles,
)


def observations():
    rows = [
        ("2016-01-01", "regular", 8.00, 8.00),
        ("2016-02-01", "regular", 8.00, 9.00),
        ("2016-02-15", "extraordinary", 9.00, 8.00),
        ("2016-03-01", "regular", 8.00, 7.00),
        ("2016-04-01", "regular", 7.00, 7.00),
        ("2016-05-01", "regular", 7.00, 7.50),
        ("2016-06-01", "regular", 7.50, 7.00),
        ("2016-07-01", "regular", 7.00, 7.00),
        ("2016-08-01", "extraordinary", 7.00, 7.00),
    ]
    return pd.DataFrame([
        {
            "date": date, "meeting_type": kind,
            "status": "matched" if after != before else "hold_inferred",
            "rate_before_pct": before, "rate_after_pct": after,
            "delta_pp": after - before,
        }
        for date, kind, before, after in rows
    ])


def history():
    return prepare_policy_history(observations(), as_of="2016-08-31")


def test_prepare_full_chronology_before_regular_filtering():
    events = history()
    regular = events.loc[events["meeting_type"].eq("regular")]
    march = regular.loc[regular["date"].eq(pd.Timestamp("2016-03-01"))].iloc[0]
    assert march["previous_any"] == "Снижение"  # extraordinary cut
    assert march["previous_regular"] == "Повышение"
    assert len(regular) == 7
    assert events["decision"].iloc[-1] == "Сохранение"


def test_reject_incomplete_or_unreviewed_history():
    frame = observations()
    frame.loc[2, "status"] = "review_lag"
    with pytest.raises(ValueError, match="Unreviewed"):
        prepare_policy_history(frame, as_of="2016-08-31")
    reviewed = prepare_policy_history(
        frame, as_of="2016-08-31", reviewed_lag_dates=["2016-02-15"]
    )
    assert len(reviewed) == 9

    frame.loc[3, "status"] = "pending"
    with pytest.raises(ValueError, match="Unreviewed"):
        prepare_policy_history(frame, as_of="2016-08-31")

    frame = observations()
    frame.loc[0, "delta_pp"] = 1.0
    with pytest.raises(ValueError, match="inconsistent"):
        prepare_policy_history(frame, as_of="2016-08-31")


def test_future_pending_excluded_without_hiding_historical_holes():
    frame = observations()
    future = {
        "date": "2027-01-01", "meeting_type": "regular", "status": "pending",
        "rate_before_pct": np.nan, "rate_after_pct": np.nan,
        "delta_pp": np.nan,
    }
    out = prepare_policy_history(
        pd.concat([frame, pd.DataFrame([future])], ignore_index=True),
        as_of="2016-08-31",
    )
    assert len(out) == 9


def test_full_vs_regular_conditions_on_extraordinary_event():
    events = history()
    fitted_full = fit_policy_rate(events)
    fitted_regular = fit_policy_rate(events, direction_model="Markov Regular")
    train = fitted_full.regular_history
    march = train.loc[train["date"].eq(pd.Timestamp("2016-03-01"))].iloc[0]
    pf = direction_probabilities(train.iloc[:4], march, "Markov Full History")
    pr = direction_probabilities(train.iloc[:4], march, "Markov Regular")
    assert not np.allclose(pf, pr)
    assert pf.shape == (3,) and pf.sum() == pytest.approx(1.0)
    assert fitted_full.last_decision == "Сохранение"
    assert fitted_full.transition_matrix().shape == (3, 3)
    assert np.allclose(fitted_regular.transition_matrix().sum(axis=1), 1)


def test_one_step_distribution_matches_empirical_relative_sizes():
    events = history()
    model = fit_policy_rate(events)
    x, w = model.distribution(10.0, previous_decision="Сохранение")
    train = model.regular_history
    ups = train.loc[train["delta_pp"] > 0]
    downs = train.loc[train["delta_pp"] < 0]
    assert len(x) == len(ups) + len(downs) + 1
    assert w.sum() == pytest.approx(1)
    assert np.any(np.isclose(x, 1.25))  # 8 -> 9, scaled to 10
    assert np.any(np.isclose(x, -(10 / 8)))  # 8 -> 7, scaled to 10
    assert np.any(x == 0)
    assert x.min() < 0 < x.max()
    uncond, _ = predictive_distribution(
        train, {"rate_before_pct": 10.0}, "Always hold", None
    )
    np.testing.assert_array_equal(uncond, [0.0])


def test_relative_and_absolute_differ_but_produce_signed_sizes():
    events = history()
    rel = fit_policy_rate(events, size_model="Relative")
    absolute = fit_policy_rate(events, size_model="Absolute")
    r, _ = rel.distribution(20, previous_decision="Снижение")
    a, _ = absolute.distribution(20, previous_decision="Снижение")
    assert not np.allclose(r, a)
    assert np.all(r[(r > 0)] > 0)
    assert np.all(r[(r < 0)] < 0)


def test_temperature_and_smoothing_validation():
    base = np.array([0.2, 0.6, 0.2])
    np.testing.assert_allclose(temperature_scale(base, 1.0), base)
    cold = temperature_scale(base, 0.6)
    assert cold[1] > base[1]
    with pytest.raises(ValueError, match="temperature"):
        temperature_scale(base, 0)
    with pytest.raises(ValueError, match="alpha"):
        fit_policy_rate(history(), alpha=0)
    with pytest.raises(ValueError, match="Unverified"):
        fit_policy_rate(pd.concat([history(), pd.DataFrame([{
            "date": "2016-09-01", "meeting_type": "regular", "status": "pending",
            "rate_before_pct": 7, "rate_after_pct": 7, "delta_pp": 0,
        }])], ignore_index=True))


def test_crps_weighted_quantile_and_invalid_distribution():
    assert discrete_crps([0], [1], 0.5) == pytest.approx(0.5)
    assert discrete_crps([0, 1], [.5, .5], 0) == pytest.approx(.25)
    assert discrete_crps([0, 1], [.5, .5], .5) == pytest.approx(.25)
    assert discrete_crps([1, 0, 1], [1, 1, 2], 0) == pytest.approx(
        discrete_crps([0, 1], [.25, .75], 0)
    )
    np.testing.assert_array_equal(
        weighted_quantiles([1, 0, 2], [.4, .4, .2], [.1, .6, .9]),
        [0, 1, 2],
    )
    with pytest.raises(ValueError):
        discrete_crps([0, 1], [-1, 2], 0)
    with pytest.raises(ValueError):
        weighted_quantiles([1], [1], [1.01])


def test_paths_determinism_effective_date_application_and_relative_positive():
    model = fit_policy_rate(history(), size_model="Relative")
    inputs = dict(
        start_date="2027-01-01", end_date="2027-01-12",
        effective_dates=["2027-01-05", "2027-01-09"],
        initial_rate_pct=12.0, n_paths=2000, seed=13,
    )
    dates, paths = simulate_policy_paths(model, **inputs)
    dates2, paths2 = simulate_policy_paths(model, **inputs)
    np.testing.assert_array_equal(dates, dates2)
    np.testing.assert_array_equal(paths, paths2)
    assert paths.shape == (12, 2000)
    np.testing.assert_array_equal(paths[:4], np.full((4, 2000), 12.0))
    assert np.any(paths[4] != paths[3])
    assert np.isfinite(paths).all()
    assert paths.min() > 0
    assert not np.all(paths[-1] == 12)

    _, constant = simulate_policy_paths(
        model, start_date="2027-01-01", end_date="2027-01-03",
        effective_dates=[], initial_rate_pct=12, n_paths=10,
    )
    np.testing.assert_array_equal(constant, np.full((3, 10), 12.0))


def test_path_dates_must_be_explicit_and_unambiguous():
    model = fit_policy_rate(history())
    kw = dict(
        model=model, start_date="2027-01-01", end_date="2027-01-10",
        initial_rate_pct=14, n_paths=10,
    )
    for bad in [
        ["2027-01-05", "2027-01-05"],
        ["2027-01-06", "2027-01-05"],
        ["2026-12-31"],
        ["2027-01-11"],
    ]:
        with pytest.raises(ValueError, match="effective"):
            simulate_policy_paths(effective_dates=bad, **kw)


def test_soft_forecast_weights_are_normalized_without_hard_clipping():
    w = forecast_weights([10.0, 13.0, 17.0], 12.5, 13.5, tolerance_pp=1.0)
    assert w.sum() == pytest.approx(1)
    assert np.all(w > 0)
    assert w[1] > w[0] and w[1] > w[2]
    with pytest.raises(ValueError):
        forecast_weights([1, 2], 15, 10)


def test_phase_size_pools_and_first_simulated_move():
    # Five starts at +10% and five continuations at +2%. A single cut
    # must fall back to the full same-sign pool after either state.
    changes = [0, 0.1, 0.02] * 5 + [-0.05]
    history = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=len(changes)),
        "meeting_type": "regular", "rate_before_pct": 10.0,
        "delta_pp": np.array(changes) * 10,
    })
    model = fit_policy_rate(history, size_model="Relative by phase")
    for previous, expected_up in [("Сохранение", 1.0), ("Повышение", 0.2)]:
        support, weights = model.distribution(10.0, previous)
        assert np.allclose(support[support > 0], expected_up)
        assert np.allclose(support[support < 0], -0.5)
        assert np.isclose(weights.sum(), 1)
        _, paths = simulate_policy_paths(
            model, start_date="2020-02-01", end_date="2020-02-02",
            effective_dates=["2020-02-02"], initial_rate_pct=10.0,
            initial_decision=previous, n_paths=1000, seed=10,
        )
        assert np.allclose(np.unique(paths[-1] - 10), [-0.5, 0, expected_up])
