"""Price and invert flat discount margins and annual-effective RUONIA Z-spreads.

All dates are calendar dates, ACT/365F. Inputs ending in _pct are percentages,
spreads are in basis points, cash flows and dirty prices are per bond in RUB.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .corporate import RuoniaBullet


def _dates(settlement, payments):
    s = pd.Timestamp(settlement)
    d = pd.DatetimeIndex(payments)
    if (pd.isna(s) or s.tz is not None or s != s.normalize() or d.empty or d.hasnans
            or d.tz is not None or not d.equals(d.normalize()) or d[0] <= s
            or not d.is_unique or not d.is_monotonic_increasing):
        raise ValueError("Expected strictly increasing payment dates after settlement")
    return s, d


def zero_rates_pct(settlement, payments, overnight_pct):
    """Annualized effective zero rates from daily forwards on [settlement, payment)."""
    s, d = _dates(settlement, payments)
    grid = pd.date_range(s, d[-1], inclusive="left")
    if not isinstance(overnight_pct.index, pd.DatetimeIndex) or not overnight_pct.index.is_unique:
        raise ValueError("Expected unique daily rates")
    r = overnight_pct.reindex(grid).to_numpy(dtype=float) / 36500
    if not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("Missing or invalid overnight forwards")
    days = (d-s).days.to_numpy()
    log_growth = np.log1p(r).cumsum()[days-1]
    return pd.Series(100 * np.expm1(log_growth * 365 / days), index=d, name="zero_pct")


def _cash(settlement, flows):
    s, dates = _dates(settlement, flows.index)
    values = flows.to_numpy(dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or (values < 0).any() or values[-1] <= 0:
        raise ValueError("Need nonnegative cash flows and a positive final payment")
    return (dates-s).days.to_numpy()/365, values


def _discounted(amounts, log_growth):
    return float(amounts @ np.exp(-log_growth))


@dataclass(frozen=True)
class SpreadModel:
    """DM and Z use different projected cash flows but the same settlement and accrued."""
    settlement: pd.Timestamp
    face: float
    accrued: float
    base_pct: float
    flat_cash: pd.Series
    curve_cash: pd.Series
    zero_pct: pd.Series

    def __post_init__(self):
        _cash(self.settlement, self.flat_cash)
        _cash(self.settlement, self.curve_cash)
        if (not self.flat_cash.index.equals(self.curve_cash.index)
                or not self.zero_pct.index.equals(self.curve_cash.index)
                or not np.isfinite(self.zero_pct.to_numpy()).all()
                or (self.zero_pct <= -100).any() or self.face <= 0
                or not np.isfinite([self.base_pct, self.accrued, self.face]).all()):
            raise ValueError("Invalid input or mismatched payment dates")

    @classmethod
    def from_bullet(cls, bond: RuoniaBullet, settlement, known_pct, forward_pct,
                    *, discount_forward_pct=None):
        """Supply known daily fixings through trade-1 and daily forwards from trade.

        The last known calendar day's value must be the last published fixing
        carried forward. No unpublished observation is used in the flat scenario.
        Optionally supply a separate daily path for discounting.
        """
        s = pd.Timestamp(settlement)
        if (known_pct.empty or forward_pct.empty or not isinstance(known_pct.index, pd.DatetimeIndex)
                or not isinstance(forward_pct.index, pd.DatetimeIndex)):
            raise ValueError("Need known and projected daily RUONIA")
        path = pd.concat([known_pct, forward_pct])
        if (not path.index.equals(pd.date_range(path.index[0], path.index[-1]))
                or not np.isfinite(path.to_numpy()).all() or s < forward_pct.index[0]):
            raise ValueError("Expected contiguous daily rates with no overlap or missing dates")
        base = float(known_pct.iloc[-1])
        flat = path.copy()
        flat.loc[forward_pct.index[0]:] = base
        # Preserve the issue's rounding, fixing window and accrued conventions.
        ai = bond.accrued(s, known_pct)
        step = pd.Timedelta(days=bond.period_days)
        if s >= bond.maturity:
            raise ValueError("Bond must be live at settlement")
        count = (bond.maturity - s - pd.Timedelta(days=1)) // step + 1
        dates = pd.date_range(end=bond.maturity, periods=count, freq=step)

        def cash(rates):
            flows = pd.Series([bond.coupon(d, rates) for d in dates], index=dates)
            flows.iloc[-1] += bond.face
            return flows

        discount = forward_pct if discount_forward_pct is None else discount_forward_pct
        return cls(s, bond.face, ai, base, cash(flat), cash(path),
                   zero_rates_pct(s, dates, discount))

    def dirty_dm(self, dm_bp):
        """Flat nominal reference plus margin, compounded at coupon dates."""
        times, amounts = _cash(self.settlement, self.flat_cash)
        increments = np.diff(times, prepend=0.) * (self.base_pct/100 + dm_bp/10000)
        if not np.isfinite(increments).all() or (increments <= -1).any():
            raise ValueError("Invalid DM discount factors")
        return _discounted(amounts, np.log1p(increments).cumsum())

    def dirty_z(self, z_bp):
        """Parallel additive shift of annual effective zero rates."""
        times, amounts = _cash(self.settlement, self.curve_cash)
        rates = self.zero_pct.to_numpy()/100 + z_bp/10000
        if not np.isfinite(rates).all() or (rates <= -1).any():
            raise ValueError("Invalid shifted zero rates")
        return _discounted(amounts, times * np.log1p(rates))

    def spreads_bp(self, clean_pct):
        """Return (flat DM, Z) in bp. Both solve against the full cash price."""
        target = clean_pct*self.face/100 + self.accrued
        if clean_pct <= 0 or not np.isfinite(target) or target <= 0:
            raise ValueError("Invalid clean or dirty price")

        def solve(price, lower):
            lo = max(-1000., lower + 1e-5)
            while price(lo) < target:
                if lo-lower < 1e-6:
                    raise ValueError("Spread too close to discount singularity")
                lo = (lo+lower)/2
            hi = max(1000., lo+1000.)
            while price(hi) > target:
                hi *= 2
                if hi > 1e10:
                    raise ValueError("No finite spread bracket")
            return brentq(lambda x: price(x)-target, lo, hi, xtol=1e-9)

        times, _ = _cash(self.settlement, self.flat_cash)
        max_period = np.diff(times, prepend=0.).max()
        return (solve(self.dirty_dm, -10000/max_period - self.base_pct*100),
                solve(self.dirty_z, -10000 - self.zero_pct.min()*100))
