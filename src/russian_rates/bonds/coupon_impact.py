"""Compare coupon paths on one regular bullet at a common quote and zero curve."""

from dataclasses import replace
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .spreads import SpreadModel


def coupons(model: SpreadModel) -> pd.Series:
    """Strip the terminal principal from projected cash amounts, in RUB."""
    values = model.curve_cash.astype(float).copy()
    values.iloc[-1] -= model.face
    return values.round(10)


def compare_coupons(model: SpreadModel, clean_pct: float,
                    alternatives: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Re-solve yields and spreads at the quote, then separately hold Z fixed.

    model.curve_cash is the market baseline, including face at maturity.
    Alternatives are coupon amounts only, on exactly the same payment dates.
    All scenarios share the same accrued and annual-effective discount curve.
    Positive pv_delta_rub means more valuable than the baseline at its fitted Z.
    No scenario changes settlement, redemption, or any option exercise date.
    """
    if "market" in alternatives:
        raise ValueError("The market baseline is reserved")
    base = coupons(model)
    target = clean_pct * model.face / 100 + model.accrued
    z0 = model.spreads_bp(clean_pct)[1]
    t = (base.index - model.settlement).days.to_numpy() / 365
    factors = (1 + model.zero_pct.to_numpy() / 100 + z0 / 10000) ** (-t)
    rows = []
    for label, coupon in {"market": base, **alternatives}.items():
        if not isinstance(coupon, pd.Series) or not coupon.index.equals(base.index):
            raise ValueError("Coupon dates must equal the full payment schedule")
        amounts = coupon.to_numpy(dtype=float, copy=True)
        if not np.isfinite(amounts).all() or (amounts < 0).any():
            raise ValueError("Expected finite nonnegative coupons")
        delta = amounts - base.to_numpy()
        amounts[-1] += model.face
        scenario = replace(model, curve_cash=pd.Series(amounts, index=base.index))
        z = z0 if label == "market" else scenario.spreads_bp(clean_pct)[1]

        # Solve in log(1 + y) so the effective annual yield cannot cross -100%.
        def residual(log_rate):
            return amounts @ np.exp(-t * log_rate) - target

        ytm = 100 * np.expm1(brentq(residual, -20., 20., xtol=1e-14))
        pv = scenario.dirty_z(z0)
        if (abs(scenario.dirty_z(z) - target) > 1e-6
                or abs(pv - target - delta @ factors) > 1e-6):
            raise ArithmeticError("Inconsistent spread or present value")
        rows.append(dict(scenario=label, first_rub=float(coupon.iloc[0]),
                         coupons_rub=float(coupon.sum()), ytm_pct=ytm, z_bp=z,
                         pv_delta_rub=float(delta @ factors),
                         first_pv_delta_rub=float(delta[0]*factors[0])))
    result = pd.DataFrame(rows).set_index("scenario")
    result["ytm_delta_bp"] = (result.ytm_pct - result.at["market", "ytm_pct"]) * 100
    result["z_delta_bp"] = result.z_bp - result.at["market", "z_bp"]
    return result
