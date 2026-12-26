"""Two observed coupon conventions for regular bullet RUONIA notes, ACT/365F.

Use only where the issue's terms support the selected rule. Dates are contractual
(no business-day adjustment). Amounts in RUB, prices and annual rates in percent.
"""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
from scipy.optimize import brentq

DAY = pd.Timedelta(days=1)


def _round2(value):
    return float(Decimal(str(round(float(value), 10))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class RuoniaBullet:
    maturity: pd.Timestamp
    period_days: int
    spread_pp: float
    previous_period: bool
    lag_days: int = 7
    face: float = 1000.

    def __post_init__(self):
        object.__setattr__(self, "maturity", pd.Timestamp(self.maturity))
        if (pd.isna(self.maturity) or self.period_days <= 0 or self.lag_days < 0
                or not np.isfinite([self.spread_pp, self.face]).all() or self.face <= 0):
            raise ValueError("Invalid RUONIA note terms")

    def _rate(self, start, end, rates):
        shift = self.lag_days + (self.period_days if self.previous_period else 0)
        first, last = start + (1-shift)*DAY, end - shift*DAY
        sample = rates.loc[first:last]
        if (len(sample) != (end-start).days or sample.empty or sample.index[0] != first
                or sample.index[-1] != last or not np.isfinite(sample.to_numpy()).all()
                or not sample.index.is_unique or not sample.index.is_monotonic_increasing):
            raise ValueError(f"Missing or invalid daily fixings from {first} to {last}")
        rate = sample.mean() + self.spread_pp
        return _round2(rate) if self.previous_period else rate

    def coupon(self, end, rates):
        end = pd.Timestamp(end)
        rate = self._rate(end-self.period_days*DAY, end, rates)
        return _round2(self.face*rate*self.period_days/36500)

    def accrued(self, settlement, rates):
        settlement = pd.Timestamp(settlement)
        if settlement > self.maturity:
            raise ValueError("Settlement after maturity")
        elapsed = (settlement-self.maturity).days % self.period_days
        if elapsed == 0:
            return 0.
        start = settlement-elapsed*DAY
        # Previous-period rate is fixed for the entire current coupon.
        end = start+self.period_days*DAY if self.previous_period else settlement
        return _round2(self.face*self._rate(start, end, rates)*elapsed/36500)

    def value(self, settlement, clean_pct, rates):
        """Return accrued, projected cash flows and effective ACT/365F YTM."""
        settlement = pd.Timestamp(settlement)
        if settlement >= self.maturity or not np.isfinite(clean_pct) or clean_pct <= 0:
            raise ValueError("Need a live bond and a positive clean price")
        accrued = self.accrued(settlement, rates)
        n = ((self.maturity-settlement).days-1)//self.period_days + 1
        dates = pd.date_range(end=self.maturity, periods=n, freq=f"{self.period_days}D")
        flows = pd.DataFrame({"coupon": [self.coupon(d, rates) for d in dates],
                              "principal": np.zeros(n)}, index=dates)
        flows.loc[self.maturity, "principal"] = self.face
        dirty = clean_pct*self.face/100 + accrued
        times = (dates-settlement).days.to_numpy()/365
        amounts = flows.sum(axis=1).to_numpy()
        ytm = brentq(lambda y: amounts @ (1+y/100)**(-times)-dirty, -90, 1000)
        return accrued, flows, ytm
