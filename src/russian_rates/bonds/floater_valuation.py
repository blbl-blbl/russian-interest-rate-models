"""Quote-aware valuation of regular RUB 1,000 bullet floaters.

Clean prices and yields are in percent. Coupons, accrued and dirty amounts are
RUB per bond. Spreads and fees are bp. The future quote is always a scenario.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .corporate import DAY, _round2
from .issuer_curve import leave_one_out
from .spreads import zero_rates_pct


def ruonia_index(observations):
    """Index levels from sparse observation dates, normalized at the first.

    Accrue simply during a gap, compound at the next observation. The rate
    applies to actual days in each year. The absolute scale cancels in ratios.
    """
    x = observations
    if (not isinstance(x.index, pd.DatetimeIndex) or x.empty or
            not x.index.is_monotonic_increasing or not x.index.is_unique or
            not np.isfinite(x).all() or (x < 0).any()):
        raise ValueError("Invalid index fixings")
    daily = x.asfreq("D")
    count = daily.notna().cumsum()
    fractions = daily.ffill()/100/np.where(daily.index.is_leap_year, 366, 365)
    simple = 1 + fractions.groupby(count).cumsum()
    start = simple.groupby(count).last().cumprod().shift(1, fill_value=1.)
    levels = simple * start.reindex(count).to_numpy()
    levels.index += DAY
    levels.loc[x.index[0]] = 1.
    return levels.sort_index()


def index_cash(start, end, index, spread_pp=1.75, lag=7):
    """Index variation + simple ACT/365F fixed leg for VEB 53."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start or lag < 0:
        raise ValueError("Invalid accrual window")
    growth = index.loc[end-lag*DAY]/index.loc[start-lag*DAY]-1
    return _round2(1000*(growth+spread_pp*(end-start).days/36500))


def issuer_levels(maturity, current, history, window=60):
    """Relative Z targets conditional on the current level of other issues.

    Interior: leave-one-out OLS plus trailing median residual.
    Edge: nearest peer plus median pair difference, explicitly a proxy.
    History is strictly prior to the snapshot, in bp, one issuer at a time.
    """
    if (not current.index.equals(maturity.index) or not history.columns.equals(maturity.index)
            or not maturity.is_monotonic_increasing or not maturity.is_unique
            or not history.index.is_monotonic_increasing or not history.index.is_unique
            or len(history) < window or window < 1 or not np.isfinite(current).all()
            or not np.isfinite(history.tail(window)).all().all()):
        raise ValueError("Invalid issuer panel")
    tenor = (maturity-history.index[-1]).dt.days/365
    hist = history.tail(window)

    def peers(z):
        pred = leave_one_out(tenor, z).linear.copy()
        pred.iloc[0], pred.iloc[-1] = z.iloc[1], z.iloc[-2]
        return pred

    fitted = peers(current)
    residual = hist - hist.apply(peers, axis=1)
    premium = residual.median()
    target = fitted + premium
    out = pd.DataFrame(dict(peer_bp=fitted, premium_bp=premium,
                            target_bp=target, gap_bp=current-target))
    out["basis"] = "interior"
    out.loc[maturity.index[[0,-1]], "basis"] = "edge_proxy"
    return out


def _stream(coupons, settlement):
    dates = coupons.index
    if (not isinstance(dates, pd.DatetimeIndex) or dates.empty or dates.hasnans
            or not dates.is_unique or not dates.is_monotonic_increasing
            or dates[0] <= settlement or not np.isfinite(coupons).all() or (coupons < 0).any()):
        raise ValueError("Need future ordered nonnegative coupon amounts")
    cash = coupons.to_numpy(dtype=float, copy=True)
    cash[-1] += 1000.
    return cash, (dates-settlement).days.to_numpy()/365


def effective_yield(coupons, settlement, dirty):
    """Effective annual IRR, cash at contractual dates, no default."""
    if not np.isfinite(dirty) or dirty <= 0:
        raise ValueError("Need positive investment")
    cash, years = _stream(coupons, settlement)
    log_rate = brentq(lambda x: cash @ np.exp(-years*x)-dirty, -20, 20, xtol=1e-14)
    return 100*np.expm1(log_rate)


def pv(coupons, settlement, forwards, z_bp):
    """Annual effective OIS zero rates plus Z. Returns a dirty value."""
    cash, years = _stream(coupons, settlement)
    factors = 1 + zero_rates_pct(settlement, coupons.index, forwards).to_numpy()/100 + z_bp/10000
    if not np.isfinite(factors).all() or (factors <= 0).any():
        raise ValueError("Invalid discount curve")
    return float(cash @ np.power(factors, -years))


def fitted_z(coupons, settlement, forwards, dirty):
    if not np.isfinite(dirty) or dirty <= 0:
        raise ValueError("Invalid price")
    return brentq(lambda z: pv(coupons, settlement, forwards, z)-dirty, -5000., 50000.)


def quote_cost(bid, ask, ai, fee_bp):
    """Per-side fee on dirty notional. bid and ask in percent of par."""
    if (not np.isfinite([bid, ask, ai, fee_bp]).all() or not 0 < bid <= ask
            or ai < 0 or not 0 <= fee_bp < 10000):
        raise ValueError("Invalid quote or costs")
    fee = fee_bp/10000
    buy = (10*ask+ai)*(1+fee)
    proceeds = (10*bid+ai)*(1-fee)
    return dict(outlay_rub=buy, bid_net_rub=proceeds,
                immediate_loss_bp=10000*(1-proceeds/buy))


def holding(coupons, record, entry, exit_date, forwards, z_exit_bp,
            bid, ask, ai, fee_bp=5.):
    """Price sale on settlement date using the rolled curve and entry width.

    Coupons are post-entry entitlements only. A record date on the sale
    settlement belongs to the new holder. Cash is held without interest.
    """
    if (not record.index.equals(coupons.index) or record.isna().any() or
            (record < entry).any() or (record >= record.index).any() or
            not entry < exit_date < coupons.index[-1]):
        raise ValueError("Invalid payment or entitlement dates")
    _stream(coupons, entry)
    cost = quote_cost(bid, ask, ai, fee_bp)["outlay_rub"]
    paid = float(coupons[record < exit_date].sum())
    future = coupons[record >= exit_date]
    dirty_mid = pv(future, exit_date, forwards, z_exit_bp)
    sale = dirty_mid - 5*(ask-bid)
    if sale <= 0:
        raise ValueError("Invalid exit quote")
    net = sale*(1-fee_bp/10000)
    return dict(cash_rub=paid, exit_mid_dirty_rub=dirty_mid,
                exit_bid_dirty_rub=sale, proceeds_rub=net,
                return_pct=100*((net+paid)/cost-1))
