"""Scenario cashflows for RUONIA-indexed floating-rate bonds.

This is a configurable coupon CASHFLOW engine, not a universal Russian-bond
legal formula, trade-price model, yield calculator or tax calculator.

Conventions are explicit:
* Coupon accrues for calendar dates (start_date, end_date], ACT / day_count.
* With act/act-fixing, each day uses the year length of its lagged fixing date.
* Simulated daily RUONIA inputs are percent per annum (14.0 = 14%).
* Calendar/working-day observation lag is shifted BACKWARD; any fixing not
  supplied in the daily fixing grid raises an error (no look-ahead/guess).
* A period-specific known coupon amount or known annual coupon rate overrides
  the modeled index formula. Known annual coupon rate already includes margin.
* 'simple' accrues daily on the principal outstanding on each accrual date.
* 'compounded' multiplies 1+(RUONIA+margin)/(100*basis) daily, and requires
  a constant principal within that coupon period. It is an illustrative
  compounding convention; issuer-specific rules often differ.
* Floor/cap apply to the annualized coupon rate for the WHOLE period.
* Principal is returned ONLY for explicitly scheduled amortization/redemption.
* Reinvestment is optional and separate from issuer cashflows.

Consult the issuance terms for historical RUONIA publication/fixing lags,
business-day calendars, index averaging/rounding, coupon caps/floors, stub
periods, payment-date adjustment and amortization dates before production use.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FloaterTerms:
    nominal_rub: float
    margin_pp: float = 0.0
    day_count_basis: int | Literal["act/act-fixing"] = 365
    formula: str = "simple"
    observation_lag_days: int = 0
    lag_unit: str = "calendar"
    holidays: tuple[str, ...] = ()
    coupon_floor_pct: float | None = None
    coupon_cap_pct: float | None = None


@dataclass(frozen=True)
class CouponPeriod:
    start_date: str | date | pd.Timestamp
    end_date: str | date | pd.Timestamp
    payment_date: str | date | pd.Timestamp
    known_coupon_rub: float | None = None
    known_coupon_rate_pct: float | None = None
    amortization_rub: float = 0.0


@dataclass(frozen=True)
class FloaterCashflows:
    """One row per period, one column per path; principal is explicit."""

    periods: tuple[CouponPeriod, ...]
    payment_dates: pd.DatetimeIndex
    coupons_rub: np.ndarray
    amortizations_rub: np.ndarray
    opening_principal_rub: np.ndarray

    @property
    def total_coupons_rub(self) -> np.ndarray:
        return self.coupons_rub.sum(axis=0)

    @property
    def total_payments_rub(self) -> np.ndarray:
        return (self.coupons_rub + self.amortizations_rub[:, None]).sum(axis=0)


def _day(value, name: str) -> pd.Timestamp:
    d = pd.Timestamp(value)
    if pd.isna(d) or d.tz is not None or d != d.normalize():
        raise ValueError(f"{name} must be a timezone-naive calendar date")
    return d


def _number(value, name: str, *, nonnegative: bool = False) -> float:
    v = float(value)
    if not np.isfinite(v) or (nonnegative and v < 0):
        raise ValueError(f"{name} must be finite" + (" and >= 0" if nonnegative else ""))
    return v


def _validate_terms(terms: FloaterTerms) -> None:
    if not isinstance(terms, FloaterTerms):
        raise TypeError("terms must be FloaterTerms")
    if _number(terms.nominal_rub, "nominal_rub") <= 0:
        raise ValueError("nominal_rub must be positive")
    _number(terms.margin_pp, "margin_pp")
    if terms.day_count_basis != "act/act-fixing" and (
        not isinstance(terms.day_count_basis, int)
        or terms.day_count_basis not in (360, 365, 366)
    ):
        raise ValueError("day_count_basis must be 360, 365, 366 or act/act-fixing")
    if terms.formula not in ("simple", "compounded"):
        raise ValueError("formula must be simple or compounded")
    if (
        not isinstance(terms.observation_lag_days, int)
        or terms.observation_lag_days < 0
        or terms.observation_lag_days > 365
    ):
        raise ValueError("observation_lag_days must be an integer in [0, 365]")
    if terms.lag_unit not in ("calendar", "business"):
        raise ValueError("lag_unit must be calendar or business")
    floor = terms.coupon_floor_pct
    cap = terms.coupon_cap_pct
    if floor is not None:
        _number(floor, "coupon_floor_pct")
    if cap is not None:
        _number(cap, "coupon_cap_pct")
    if floor is not None and cap is not None and floor > cap:
        raise ValueError("Coupon floor cannot exceed cap")
    for holiday in terms.holidays:
        _day(holiday, "holiday")


def _validate_periods(
    periods: Sequence[CouponPeriod], nominal_rub: float
) -> tuple[tuple[CouponPeriod, ...], pd.DatetimeIndex, np.ndarray]:
    periods = tuple(periods)
    if not periods or not all(isinstance(p, CouponPeriod) for p in periods):
        raise ValueError("periods must be nonempty CouponPeriod instances")
    previous_end = None
    previous_payment = None
    paid_principal = 0.0
    payment_dates: list[pd.Timestamp] = []
    amortizations: list[float] = []

    for period in periods:
        start = _day(period.start_date, "coupon start_date")
        end = _day(period.end_date, "coupon end_date")
        pay = _day(period.payment_date, "coupon payment_date")
        if not start < end <= pay:
            raise ValueError("Coupon dates must satisfy start < end <= payment")
        if previous_end is not None and start != previous_end:
            raise ValueError("Coupon periods must be adjacent and nonoverlapping")
        if previous_payment is not None and pay <= previous_payment:
            raise ValueError("Coupon payment dates must strictly increase")
        amortization = _number(
            period.amortization_rub, "amortization_rub", nonnegative=True
        )
        paid_principal += amortization
        if paid_principal > nominal_rub + 1e-8:
            raise ValueError("Total amortization exceeds nominal")
        if (
            period.known_coupon_rub is not None
            and period.known_coupon_rate_pct is not None
        ):
            raise ValueError("Specify known coupon amount OR known annual rate")
        if period.known_coupon_rub is not None:
            _number(period.known_coupon_rub, "known_coupon_rub", nonnegative=True)
        if period.known_coupon_rate_pct is not None:
            _number(period.known_coupon_rate_pct, "known_coupon_rate_pct")
        previous_end = end
        previous_payment = pay
        payment_dates.append(pay)
        amortizations.append(amortization)

    return periods, pd.DatetimeIndex(payment_dates), np.asarray(amortizations)


def equal_day_periods(
    first_start_date: str | date | pd.Timestamp,
    *,
    days_per_period: int,
    count: int,
    payment_lag_calendar_days: int = 0,
) -> tuple[CouponPeriod, ...]:
    """Illustrative equal-length schedule, NOT an issuer payment calendar."""
    if (
        not isinstance(days_per_period, int) or days_per_period < 1
        or not isinstance(count, int) or count < 1
        or not isinstance(payment_lag_calendar_days, int)
        or payment_lag_calendar_days < 0
    ):
        raise ValueError("Invalid period count, length or payment lag")
    start = _day(first_start_date, "first_start_date")
    periods = []
    for _ in range(count):
        end = start + pd.Timedelta(days=days_per_period)
        periods.append(CouponPeriod(
            start_date=start,
            end_date=end,
            payment_date=end + pd.Timedelta(days=payment_lag_calendar_days),
        ))
        start = end
    return tuple(periods)


def _calendar_and_paths(
    fixing_dates: Sequence[str | date | pd.Timestamp],
    index_rate_pct: np.ndarray,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    dates = pd.DatetimeIndex(pd.to_datetime(fixing_dates))
    if (
        dates.empty or dates.hasnans or dates.tz is not None
        or dates.has_duplicates or not dates.is_monotonic_increasing
        or (dates != dates.normalize()).any()
    ):
        raise ValueError("fixing_dates must be a sorted, unique daily calendar")
    rates = np.asarray(index_rate_pct, dtype=float)
    if (
        rates.ndim != 2 or rates.shape[0] != len(dates)
        or rates.shape[1] < 1 or not np.isfinite(rates).all()
    ):
        raise ValueError("index_rate_pct must be finite [dates, n_paths]")
    return dates, rates


def _observation_dates(
    accrual_dates: pd.DatetimeIndex, terms: FloaterTerms
) -> pd.DatetimeIndex:
    lag = terms.observation_lag_days
    if lag == 0:
        return accrual_dates
    if terms.lag_unit == "calendar":
        return accrual_dates - pd.Timedelta(days=lag)
    offset = pd.offsets.CustomBusinessDay(n=lag, holidays=list(terms.holidays))
    return pd.DatetimeIndex([day - offset for day in accrual_dates])


def calculate_floater_cashflows(
    terms: FloaterTerms,
    periods: Sequence[CouponPeriod],
    fixing_dates: Sequence[str | date | pd.Timestamp],
    index_rate_pct: np.ndarray,
) -> FloaterCashflows:
    """Calculate scenario coupons, explicit amortizations, and principal levels.

    index_rate_pct is a 2-D DAILY series (including weekends if needed),
    typically RUONIASimulation.ruonia_pct. Rate for any requested observation
    date MUST exist exactly in the series: supply historical fixings before the
    first coupon date when a lag requires them.
    """
    _validate_terms(terms)
    periods, payment_dates, amortizations = _validate_periods(
        periods, float(terms.nominal_rub)
    )
    fixing_dates, index = _calendar_and_paths(fixing_dates, index_rate_pct)
    n_paths = index.shape[1]
    coupons = np.empty((len(periods), n_paths))
    opening_balances = np.empty(len(periods))
    current_nominal = float(terms.nominal_rub)

    for i, period in enumerate(periods):
        start = _day(period.start_date, "start")
        end = _day(period.end_date, "end")
        payment = payment_dates[i]
        accrual = pd.date_range(
            start + pd.Timedelta(days=1), end, freq="D"
        )
        # All cash principal payments strictly BEFORE accrual day have taken
        # effect; an amortization on the accrual day takes effect afterward.
        notionals = np.full(len(accrual), terms.nominal_rub, dtype=float)
        for previous_period, paid in enumerate(payment_dates):
            if amortizations[previous_period] > 0:
                notionals -= amortizations[previous_period] * (
                    accrual > paid
                )
        if (notionals < -1e-8).any():
            raise ValueError("Outstanding principal became negative")
        opening_balances[i] = notionals[0]

        if period.known_coupon_rub is not None:
            coupon = np.full(n_paths, float(period.known_coupon_rub))
        else:
            required = _observation_dates(accrual, terms)
            if terms.day_count_basis == "act/act-fixing":
                year_fractions = 1.0 / np.where(required.is_leap_year, 366, 365)
            else:
                year_fractions = np.full(len(accrual), 1.0 / terms.day_count_basis)
            weights = notionals * year_fractions
            principal_years = weights.sum()
            if period.known_coupon_rate_pct is not None:
                annual_rate = np.full(
                    n_paths, float(period.known_coupon_rate_pct)
                )
            else:
                positions = fixing_dates.get_indexer(required)
                if (positions < 0).any():
                    missing = required[positions < 0][:5].strftime("%Y-%m-%d")
                    raise ValueError(
                        "Missing exact index fixings: " + ", ".join(missing)
                    )
                daily_rates = index[positions] + float(terms.margin_pp)
                if terms.formula == "simple":
                    if principal_years <= 0:
                        raise ValueError("No outstanding principal in coupon")
                    annual_rate = (
                        daily_rates * weights[:, None]
                    ).sum(axis=0) / principal_years
                else:
                    if not np.allclose(notionals, notionals[0]):
                        raise ValueError(
                            "Compounded formula with intra-period amortization "
                            "requires issuer-specific handling"
                        )
                    factors = 1.0 + daily_rates * year_fractions[:, None] / 100
                    if np.any(factors <= 0):
                        raise ValueError("Invalid daily compounding factor")
                    annual_rate = (
                        np.prod(factors, axis=0) - 1
                    ) * 100 / year_fractions.sum()
            if terms.coupon_floor_pct is not None:
                annual_rate = np.maximum(annual_rate, terms.coupon_floor_pct)
            if terms.coupon_cap_pct is not None:
                annual_rate = np.minimum(annual_rate, terms.coupon_cap_pct)
            coupon = annual_rate * principal_years / 100

        coupons[i] = coupon
        # An amortization is a cash payment; principal reductions for accrual
        # dates above are based on its separate payment date.
        current_nominal -= amortizations[i]

    return FloaterCashflows(
        periods=periods,
        payment_dates=payment_dates,
        coupons_rub=coupons,
        amortizations_rub=amortizations,
        opening_principal_rub=opening_balances,
    )


def reinvest_coupon_cashflows(
    flows: FloaterCashflows,
    daily_dates: Sequence[str | date | pd.Timestamp],
    reinvestment_rates_pct: np.ndarray,
    *,
    through_date: str | date | pd.Timestamp,
    basis: int = 365,
    include_amortizations: bool = False,
) -> np.ndarray:
    """Future value of received coupons (and optionally principal payments).

    Cash is received on payment_date; accrual starts the NEXT calendar day.
    The reinvestment rate must be provided for every calendar day through the
    horizon. It is an assumed investable rate, not guaranteed key-rate yield.
    """
    if basis not in (360, 365, 366):
        raise ValueError("Unsupported reinvestment day-count basis")
    dates, rates = _calendar_and_paths(daily_dates, reinvestment_rates_pct)
    through = _day(through_date, "through_date")
    if through < flows.payment_dates[-1] or through > dates[-1]:
        raise ValueError("through_date must include all cash payments")
    if flows.coupons_rub.shape[1] != rates.shape[1]:
        raise ValueError("Scenario paths must have matching widths")

    total = np.zeros(rates.shape[1], dtype=float)
    for i, payment in enumerate(flows.payment_dates):
        if payment < dates[0]:
            raise ValueError("Reinvestment dates must include payment dates")
        selected = (dates > payment) & (dates <= through)
        actual_days = pd.date_range(
            payment + pd.Timedelta(days=1), through, freq="D"
        )
        if not dates[selected].equals(actual_days):
            raise ValueError("Reinvestment rate grid must contain every day")
        factor = 1.0 + rates[selected] / (100 * basis)
        if np.any(factor <= 0):
            raise ValueError("Invalid daily reinvestment factor")
        cashflow = flows.coupons_rub[i].copy()
        if include_amortizations:
            cashflow += flows.amortizations_rub[i]
        total += cashflow * np.prod(factor, axis=0)
    return total


__all__ = [
    "FloaterTerms",
    "CouponPeriod",
    "FloaterCashflows",
    "equal_day_periods",
    "calculate_floater_cashflows",
    "reinvest_coupon_cashflows",
]
