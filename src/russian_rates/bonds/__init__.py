"""Scenario coupon cashflows for floating-rate Russian bonds."""

from .floater import (
    CouponPeriod,
    FloaterCashflows,
    FloaterTerms,
    calculate_floater_cashflows,
    equal_day_periods,
    reinvest_coupon_cashflows,
)

__all__ = [
    "CouponPeriod",
    "FloaterCashflows",
    "FloaterTerms",
    "calculate_floater_cashflows",
    "equal_day_periods",
    "reinvest_coupon_cashflows",
]
