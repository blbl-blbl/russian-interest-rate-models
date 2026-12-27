"""Issuer credit scenarios for bullet bonds.

PDs and recovery fractions are decimals. Prices are dirty RUB, yield and
holding returns are percentages. ACT/365F. No recovery on unpaid interest.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class DefaultCurve:
    """Cumulative 1/2/3-year PD. Interpolate log survival between knots."""
    pd1: float
    pd2: float
    pd3: float

    def __post_init__(self):
        if not 0 <= self.pd1 <= self.pd2 <= self.pd3 < 1:
            raise ValueError("Invalid default probabilities")

    @classmethod
    def flat(cls, annual):
        if not 0 <= annual < 1:
            raise ValueError("Invalid annual PD")
        return cls(annual, 1-(1-annual)**2, 1-(1-annual)**3)

    def survival(self, days):
        years = np.asarray(days, dtype=float)/365
        if not np.isfinite(years).all() or (years < 0).any():
            raise ValueError("Expected nonnegative elapsed days")
        log_s = np.log1p(-np.array([0., self.pd1, self.pd2, self.pd3]))
        base = np.interp(years, [0., 1., 2., 3.], log_s)
        # Extrapolate at the average intensity of the first three years.
        return np.exp(base + np.maximum(years-3., 0.)*log_s[-1]/3.)


def bracket(maturity, maturities):
    """Match calendar maturity by linear weights. Flag outside-support cases."""
    if (not maturities.is_unique or not maturities.is_monotonic_increasing
            or maturities.empty or maturities.isna().any() or not maturities.index.is_unique):
        raise ValueError("Need distinct ordered maturities")
    j = int(maturities.searchsorted(maturity))
    if j == len(maturities) or j == 0 or maturities.iloc[j] == maturity:
        i = min(j, len(maturities)-1)
        return maturities.index[i], maturities.index[i], 0., maturities.iloc[i] != maturity
    w = (maturity-maturities.iloc[j-1])/(maturities.iloc[j]-maturities.iloc[j-1])
    return maturities.index[j-1], maturities.index[j], float(w), False


@dataclass(frozen=True)
class Exposure:
    """Pay coupons and terminal principal or net sale only if still performing.

    Default at day d precedes that day's cash. Recovery is a fraction of face
    paid delay_days later. The horizon method values the outstanding claim
    at the horizon, not as immediate liquid cash. No coupon reinvestment.
    """
    days: int
    outlay: float
    coupon_days: tuple
    coupons: tuple
    terminal: float
    face: float = 1000.

    def __post_init__(self):
        d = np.asarray(self.coupon_days)
        c = np.asarray(self.coupons)
        if (not isinstance(self.days, (int, np.integer)) or self.days < 1
                or not np.isfinite([self.outlay, self.terminal, self.face]).all()
                or self.outlay <= 0 or self.terminal <= 0 or self.face <= 0
                or d.ndim != 1 or d.shape != c.shape or not np.isfinite(c).all()
                or (c < 0).any() or not np.isfinite(d).all() or (d != np.floor(d)).any()
                or (d <= 0).any() or (np.diff(d) <= 0).any() or (d > self.days).any()):
            raise ValueError("Invalid exposure")

    def expected(self, curve, recovery, delay_days):
        if not 0 <= recovery <= 1 or not isinstance(delay_days, (int, np.integer)) or delay_days < 0:
            raise ValueError("Invalid recovery assumption")
        s = curve.survival(np.arange(self.days+1))
        paydays = np.asarray(self.coupon_days, dtype=int)
        # Later claims do not affect coupons already collected.
        cf = np.asarray(self.coupons)*s[paydays]
        proceeds = self.terminal*s[-1]
        mass = -np.diff(s)
        recovery_cash = self.face*recovery*mass
        dates = np.arange(1, self.days+1)+delay_days
        return cf, proceeds, recovery_cash, dates, 1-s[-1]

    def horizon(self, curve, recovery, delay_days, discount):
        """discount[k] is the price at exit of a ruble paid k days after exit."""
        cf, sale, rec, dates, pd = self.expected(curve, recovery, delay_days)
        df = np.asarray(discount)
        if (df.ndim != 1 or len(df) <= delay_days or df[0] != 1 or
                not np.isfinite(df).all() or (df <= 0).any()):
            raise ValueError("Invalid claim discount factors")
        claim = rec @ df[np.maximum(dates-self.days, 0)]
        total = cf.sum()+sale+claim
        shortfall = sum(self.coupons)+self.terminal-total
        return dict(pd_pct=100*pd, face_el_rub=self.face*pd*(1-recovery),
                    claim_value_rub=claim, loss_rub=shortfall, loss_bp=10000*shortfall/self.outlay,
                    expected_pct=100*(total/self.outlay-1))

    def cash_irr(self, curve, recovery, delay_days):
        """IRR of probability-weighted payments to maturity, not mean path IRR."""
        cf, principal, rec, dates, _ = self.expected(curve, recovery, delay_days)
        times = np.r_[self.coupon_days, self.days, dates]/365
        cash = np.r_[cf, principal, rec]
        def diff(log_y):
            return cash @ np.exp(-times*log_y) - self.outlay
        return 100*np.expm1(brentq(diff, -10., 10., xtol=1.e-13))

    def threshold(self, benchmark_pct, recovery, delay_days, discount):
        """Flat annual PD for parity with a holding return. No default alpha -> 0.

        NaN means the benchmark remains below the result throughout the
        bracket. For a monotonically falling PV, the break-even is unique.
        """
        def excess(p):
            x = self.horizon(DefaultCurve.flat(p), recovery, delay_days, discount)
            return x["expected_pct"]-benchmark_pct
        if excess(0.) <= 0:
            return 0.
        if excess(.999) > 0:
            return np.nan
        return 100*brentq(excess, 0., .999)
