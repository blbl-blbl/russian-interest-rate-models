"""Floater coupon, fixing lag, amortization and reinvestment regression tests."""

import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.floater import (
    CouponPeriod,
    FloaterTerms,
    calculate_floater_cashflows,
    equal_day_periods,
    reinvest_coupon_cashflows,
)


def grid():
    dates = pd.date_range("2026-01-01", "2026-01-15", freq="D")
    rates = np.full((len(dates), 2), 10.0)
    return dates, rates


def test_four_90_day_coupons_match_notebook07():
    dates = pd.date_range("2026-01-01", periods=362, freq="D")
    ruonia = np.full((len(dates), 3), 10.0)
    key_rate = np.full_like(ruonia, 12.0)
    periods = equal_day_periods("2026-01-01", days_per_period=90, count=4)
    terms = FloaterTerms(1000, margin_pp=2)
    result = calculate_floater_cashflows(terms, periods, dates, ruonia)
    coupon = 1000 * (10 + 2) / 100 * 90 / 365

    np.testing.assert_allclose(result.coupons_rub, coupon)
    np.testing.assert_allclose(result.total_coupons_rub, coupon * 4)
    np.testing.assert_allclose(result.total_payments_rub, coupon * 4)
    assert np.all(result.amortizations_rub == 0)
    assert len(result.payment_dates) == 4

    accumulated = reinvest_coupon_cashflows(
        result, dates, key_rate, through_date=periods[-1].payment_date
    )
    expected = sum(
        coupon * (1 + 12 / (100 * 365)) ** (90 * i)
        for i in [3, 2, 1, 0]
    )
    np.testing.assert_allclose(accumulated, expected)


def test_amortization_reduces_later_coupon_and_returns_principal_only_if_scheduled():
    dates, ruonia = grid()
    periods = [
        CouponPeriod("2026-01-01", "2026-01-03", "2026-01-03",
                     amortization_rub=100),
        CouponPeriod("2026-01-03", "2026-01-05", "2026-01-05",
                     amortization_rub=900),
    ]
    cash = calculate_floater_cashflows(
        FloaterTerms(1000, margin_pp=2), periods, dates, ruonia
    )
    one_day = 0.12 / 365
    np.testing.assert_allclose(cash.coupons_rub[0], 1000 * 2 * one_day)
    np.testing.assert_allclose(cash.coupons_rub[1], 900 * 2 * one_day)
    assert cash.opening_principal_rub.tolist() == [1000, 900]
    np.testing.assert_allclose(
        cash.total_payments_rub,
        1000 + (1000 + 900) * 2 * one_day,
    )


def test_known_coupon_overrides_index_and_rate_floor_cap():
    dates, ruonia = grid()
    ruonia[:] = 15.0
    periods = [
        CouponPeriod("2026-01-01", "2026-01-03", "2026-01-03",
                     known_coupon_rub=12.34),
        CouponPeriod("2026-01-03", "2026-01-05", "2026-01-05",
                     known_coupon_rate_pct=7.5),
        CouponPeriod("2026-01-05", "2026-01-07", "2026-01-07"),
    ]
    terms = FloaterTerms(
        1000, margin_pp=2, coupon_floor_pct=10.0,
        coupon_cap_pct=12.0,
    )
    cash = calculate_floater_cashflows(terms, periods, dates, ruonia)
    np.testing.assert_allclose(cash.coupons_rub[0], 12.34)
    # The known rate is still subject to the term-wide floor/cap.
    np.testing.assert_allclose(cash.coupons_rub[1], 1000 * 0.10 * 2 / 365)
    np.testing.assert_allclose(cash.coupons_rub[2], 1000 * 0.12 * 2 / 365)


def test_lag_and_missing_pre_coupon_fixings_raise_instead_of_guessing():
    dates, ruonia = grid()
    ruonia[:, 0] = np.arange(len(dates))
    ruonia[:, 1] = 2 * np.arange(len(dates))
    period = CouponPeriod("2026-01-03", "2026-01-05", "2026-01-05")
    terms = FloaterTerms(1000, observation_lag_days=2)
    cash = calculate_floater_cashflows(terms, [period], dates, ruonia)
    # Accrual 4 Jan uses fixing from 2 Jan (row 1); 5 Jan from 3 Jan (row 2).
    np.testing.assert_allclose(
        cash.coupons_rub[0],
        1000 * np.array([3, 6]) / (100 * 365),
    )
    missing_period = CouponPeriod(
        "2026-01-01", "2026-01-03", "2026-01-03",
    )
    with pytest.raises(ValueError, match="Missing exact"):
        calculate_floater_cashflows(terms, [missing_period], dates, ruonia)


def test_business_day_lag_honors_holidays_with_explicit_fixings():
    dates, ruonia = grid()
    ruonia[:, :] = 10.0
    # Mon Jan 5 (2026) has prior business day Fri Jan 2, unless holiday.
    terms = FloaterTerms(
        1000, observation_lag_days=1, lag_unit="business",
        holidays=("2026-01-02",),
    )
    # With Fri 2 Jan a holiday and weekend between, prior business = Thu 1 Jan.
    period = CouponPeriod("2026-01-04", "2026-01-05", "2026-01-05")
    cash = calculate_floater_cashflows(terms, [period], dates, ruonia)
    np.testing.assert_allclose(cash.coupons_rub[0], 1000 * .10 / 365)


def test_compounded_two_days_and_intra_period_amortization_rejection():
    dates, ruonia = grid()
    periods = [CouponPeriod("2026-01-01", "2026-01-03", "2026-01-03")]
    cash = calculate_floater_cashflows(
        FloaterTerms(1000, margin_pp=2, formula="compounded"),
        periods, dates, ruonia,
    )
    expected = 1000 * ((1 + .12 / 365) ** 2 - 1)
    np.testing.assert_allclose(cash.coupons_rub, expected)

    # Amortization paid within a later coupon period is not silently
    # processed with a single principal in the compounded formula.
    periods_with_amort = [
        CouponPeriod("2026-01-01", "2026-01-03", "2026-01-04",
                     amortization_rub=200),
        CouponPeriod("2026-01-03", "2026-01-07", "2026-01-07"),
    ]
    with pytest.raises(ValueError, match="intra-period"):
        calculate_floater_cashflows(
            FloaterTerms(1000, formula="compounded"),
            periods_with_amort, dates, ruonia,
        )


def test_invalid_coupon_schedule_and_limits():
    dates, ruonia = grid()
    with pytest.raises(ValueError, match="floor"):
        calculate_floater_cashflows(
            FloaterTerms(1000, coupon_floor_pct=12, coupon_cap_pct=10),
            [CouponPeriod("2026-01-01", "2026-01-03", "2026-01-03")],
            dates, ruonia,
        )
    with pytest.raises(ValueError, match="nominal"):
        calculate_floater_cashflows(
            FloaterTerms(1000),
            [CouponPeriod("2026-01-01", "2026-01-03", "2026-01-03",
                          amortization_rub=1500)],
            dates, ruonia,
        )
    with pytest.raises(ValueError, match="OR"):
        calculate_floater_cashflows(
            FloaterTerms(1000),
            [CouponPeriod("2026-01-01", "2026-01-03", "2026-01-03",
                          known_coupon_rub=1, known_coupon_rate_pct=10)],
            dates, ruonia,
        )


def test_reinvestment_rejects_mismatched_paths_and_missing_calendar_days():
    dates, ruonia = grid()
    result = calculate_floater_cashflows(
        FloaterTerms(1000),
        [CouponPeriod("2026-01-01", "2026-01-03", "2026-01-03")],
        dates, ruonia,
    )
    with pytest.raises(ValueError, match="widths"):
        reinvest_coupon_cashflows(
            result, dates, ruonia[:, :1], through_date="2026-01-10",
        )
    with pytest.raises(ValueError, match="every day"):
        reinvest_coupon_cashflows(
            result, dates.delete(5), ruonia[np.arange(len(dates)) != 5],
            through_date="2026-01-10",
        )


def test_act_act_uses_lagged_fixing_year_across_new_year():
    dates = pd.date_range("2024-12-31", periods=2)
    terms = FloaterTerms(1000, day_count_basis="act/act-fixing", observation_lag_days=7)
    period = CouponPeriod("2025-01-06", "2025-01-08", "2025-01-08")
    flows = calculate_floater_cashflows(terms, [period], dates, np.array([[12.0], [15.0]]))
    assert flows.coupons_rub[0, 0] == pytest.approx(120 / 366 + 150 / 365)
