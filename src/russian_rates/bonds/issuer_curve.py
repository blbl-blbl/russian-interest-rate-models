"""Same-issuer, single-close relative valuation of comparable bullet bonds.

Years are ACT/365F to the contractual redemption. All spreads are in bp.
The caller groups one date, currency, rank, coupon convention and issuer.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IssuerCurve:
    intercept_bp: float
    slope_bp_per_year: float
    years: tuple[float, ...]
    spreads: tuple[float, ...]

    def predict(self, years: float) -> dict:
        """A diagnostic OLS value outside support is explicitly flagged."""
        if not np.isfinite(years) or years <= 0:
            raise ValueError("Expected positive finite years")
        interior = self.years[0] < years < self.years[-1]
        return {
            "n_peers": len(self.spreads),
            "interior": interior,
            "linear": self.intercept_bp + self.slope_bp_per_year * years,
            "median": float(np.median(self.spreads)),
            "local": float(np.interp(years, self.years, self.spreads)) if interior else np.nan,
            "slope": self.slope_bp_per_year,
        }


def fit_curve(years, spreads_bp) -> IssuerCurve:
    """Equally weighted OLS. Require at least three distinct peer tenors.

    This first version deliberately rejects repeated maturities. They would
    otherwise give one tenor extra weight and make interpolation ambiguous.
    """
    x, z = np.asarray(years, dtype=float), np.asarray(spreads_bp, dtype=float)
    if (x.ndim != 1 or x.size < 3 or x.shape != z.shape or not np.isfinite(x).all()
            or not np.isfinite(z).all() or (x <= 0).any() or np.unique(x).size != x.size):
        raise ValueError("Expected at least three distinct positive tenors and finite spreads")
    order = np.argsort(x)
    x, z = x[order], z[order]
    centered = x - x.mean()
    slope = float((centered @ (z - z.mean())) / (centered @ centered))
    return IssuerCurve(float(z.mean() - slope * x.mean()), slope, tuple(x), tuple(z))


def leave_one_out(years: pd.Series, spreads_bp: pd.Series) -> pd.DataFrame:
    """Predict each ISIN using its maturity and the other ISINs' quotes only."""
    if (not years.index.is_unique or years.index.hasnans or years.empty
            or not years.index.equals(spreads_bp.index) or not spreads_bp.index.is_unique):
        raise ValueError("Expected matching, unique issue indices")
    rows = []
    for isin, tenor in years.items():
        curve = fit_curve(years.drop(isin), spreads_bp.drop(isin))
        rows.append(curve.predict(tenor))
    return pd.DataFrame(rows, index=years.index)
