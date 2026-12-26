"""Combine published RUONIA and scenario fixings on a bond's observation dates.

The cutoff is exclusive (Moscow calendar dates). A fixing for a past date may
still need a forecast if it was not published by the cutoff. Callers supply a
calendar of planned fixing dates, including the last fixing before the window.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .corporate import RuoniaBullet


@dataclass(frozen=True)
class CouponWindow:
    """Calendar dates used in the coupon and the fixing assigned to each date."""
    days: pd.DatetimeIndex
    fixing_dates: pd.DatetimeIndex
    known: pd.Series

    @property
    def missing(self) -> pd.DatetimeIndex:
        return self.fixing_dates.unique().difference(self.known.index)

    @property
    def known_days(self) -> int:
        return int(self.fixing_dates.isin(self.known.index).sum())

    def path(self, projection: pd.Series) -> pd.Series:
        """Require all unpublished fixings. Forecasts never overwrite published ones."""
        if not projection.index.is_unique:
            raise ValueError("Duplicate forecast dates")
        future = projection.reindex(self.missing)
        values = pd.concat([self.known, future]).reindex(self.fixing_dates).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Missing or invalid RUONIA fixing or forecast")
        return pd.Series(values, index=self.days, name="ruonia_pct")


def coupon_window(bond: RuoniaBullet, end, cutoff, observations: pd.DataFrame,
                  calendar: pd.DatetimeIndex) -> CouponWindow:
    """Prepare a contractual window for a regular coupon, with no future values.

    observations has columns date, published and ruonia_pct. calendar must
    cover the last contractual observation day (extend to its next fixing if
    that day is a holiday). No payment-date adjustment enters the calculation.
    """
    end, cutoff = pd.Timestamp(end), pd.Timestamp(cutoff)
    if pd.isna(end) or pd.isna(cutoff) or end != end.normalize() or cutoff != cutoff.normalize():
        raise ValueError("Expected calendar dates")
    if end > bond.maturity or (bond.maturity - end).days % bond.period_days:
        raise ValueError("End is not on the regular contractual schedule")
    shift = bond.lag_days + (bond.period_days if bond.previous_period else 0)
    days = pd.date_range(end=end - pd.Timedelta(days=shift), periods=bond.period_days, freq="D")
    cal = pd.DatetimeIndex(calendar)
    if (cal.empty or cal.hasnans or not cal.is_unique or not cal.is_monotonic_increasing
            or cal[0] > days[0] or cal[-1] < days[-1] or not cal.equals(cal.normalize())):
        raise ValueError("Incomplete or invalid fixing calendar")
    dates = cal[cal.searchsorted(days, side="right") - 1]
    past = observations.loc[observations.published < cutoff]
    if (past.date.isna().any() or past.date.duplicated().any()
            or (past.published <= past.date).any()):
        raise ValueError("Invalid published history")
    known = past.loc[past.date.isin(dates)].set_index("date").ruonia_pct
    return CouponWindow(days, dates, known)
