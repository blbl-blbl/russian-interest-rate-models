"""Point-in-time relative spreads and holding-period return comparisons.

One issuer, a fixed universe of non-amortising RUB notes, sorted by maturity.
Quotes are clean percent of par. Accrued and cash amounts are RUB per note.
All gaps, relative returns and costs in the output are in basis points.
"""
import numpy as np
import pandas as pd

from .issuer_curve import leave_one_out


def gap_panel(z_bp, maturity, lookback=60):
    """Leave the current issue out. Never include today in its reference level.

    Z is sessions x ISIN. Use the last lookback complete cross-sections.
    An incomplete date remains missing and still counts as a session.
    """
    if (not z_bp.columns.equals(maturity.index) or not z_bp.index.is_unique
            or not z_bp.index.is_monotonic_increasing or not isinstance(z_bp.index, pd.DatetimeIndex)
            or not maturity.is_monotonic_increasing or not maturity.is_unique
            or maturity.min() <= z_bp.index.max() or lookback < 1):
        raise ValueError("Need ordered sessions and matching, distinct live maturities")
    # A common translation of tenors leaves the OLS fit with intercept unchanged.
    tenor = (maturity-z_bp.index[0]).dt.days/365
    values = z_bp.replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        raise ValueError("No complete cross-sections")
    # Each column of the operator is the prediction for a unit basis vector.
    operator = np.column_stack([
        leave_one_out(tenor, pd.Series(v, index=tenor.index)).linear.to_numpy()
        for v in np.eye(len(tenor))
    ])
    raw = values - values.to_numpy() @ operator.T
    premium = raw.shift(1).rolling(lookback, min_periods=lookback).median()
    return raw.reindex(z_bp.index), premium.reindex(z_bp.index)


def coupon_balance(sessions, issues, coupons):
    """Value of all vested coupons strictly before each settlement date.

    With record date D a buy settling on D includes the coupon and a sale
    settling on D excludes it. An accrued entitlement is valued at par.
    """
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Unordered settlements")
    if coupons.duplicated(["issue", "end"]).any():
        raise ValueError("Duplicate coupon")
    cash = pd.DataFrame(0., index=sessions, columns=issues)
    for i in issues:
        c = coupons.loc[coupons.issue == i]
        if c.empty or c.record.isna().any() or c.end.isna().any() or (c.record >= c.end).any():
            raise ValueError("Missing or invalid record dates")
        c = c[(c.record >= sessions.min()) & (c.record < sessions.max())]
        if not np.isfinite(c.rub).all() or (c.rub < 0).any():
            raise ValueError("Missing or negative coupon entitlement")
        for x in c.itertuples():
            cash.loc[sessions > x.record, i] += x.rub
    return cash


def holding_returns(clean, accrued, balance, horizon, face=1000.):
    """Session t signal, WAP of t+1 through t+1+h, both settled one session later.

    Returns are simple gross holding-period bp. No reinvestment or annualization.
    No endpoint price or missing T+1 settlement is ever forward filled.
    """
    if (not isinstance(horizon, int) or horizon < 1 or face <= 0 or
            any(not x.index.equals(clean.index) or not x.columns.equals(clean.columns)
                for x in (accrued, balance))):
        raise ValueError("Need aligned panels, positive face and positive integer horizon")
    dirty = clean.where(clean > 0) * (face/100) + accrued.shift(-1)
    vested = balance.shift(-1)
    entry = dirty.shift(-1)
    delta = dirty.shift(-1-horizon) - entry + vested.shift(-1-horizon) - vested.shift(-1)
    return 10000 * delta / entry


def relative_returns(total, maturity, issue):
    """Compare against equal starting capital in all peers, and bracketing neighbours."""
    j = maturity.index.get_loc(issue)
    if j == 0 or j == len(maturity)-1:
        raise ValueError("No bracketing neighbours")
    others = total.drop(columns=issue).mean(axis=1, skipna=False)
    lo, hi = maturity.index[[j-1, j+1]]
    weight = (maturity[issue]-maturity[lo])/(maturity[hi]-maturity[lo])
    near = total[lo]*(1-weight) + total[hi]*weight
    return total[issue]-others, total[issue]-near


def evaluate(quotes, maturity, coupons, horizons=(5, 10, 20), lookback=60):
    """All eligible interior observations before applying signal thresholds.

    Retain censored signals. Measure convergence at t+h relative to the premium
    frozen at t AND the rolling premium at t+h. Reprice a delayed trade separately.
    """
    def panel(col):
        return quotes.pivot(index="date", columns="issue", values=col).reindex(columns=maturity.index)

    sessions = panel("close").index
    active = (panel("n") > 0) & (panel("turnover") > 0) & (panel("close") > 0)
    liquid = (panel("n") >= 5) & (panel("turnover") >= 1_000_000)
    raw, prem = gap_panel((100*panel("z_pct")).where(active), maturity, lookback)
    g = raw-prem
    balance = coupon_balance(sessions, maturity.index, coupons)
    times = pd.Series(sessions, index=sessions)
    wap = panel("wap").where(active)
    frames = []
    for h in horizons:
        ret = holding_returns(wap, panel("ai"), balance, h)
        close = holding_returns(panel("close").where(active), panel("ai"), balance, h)
        for issue in maturity.index[1:-1]:
            rel, near = relative_returns(ret, maturity, issue)
            rel_close, _ = relative_returns(close, maturity, issue)
            change = raw[issue]-raw[issue].shift(-h)
            x = pd.DataFrame(dict(
                issue=issue, horizon=h, t=np.arange(len(sessions)), gap=g[issue],
                raw=raw[issue], premium=prem[issue], future_fixed=g[issue]-change,
                future_moving=g[issue].shift(-h), narrowing=change,
                entry_narrowing=raw[issue].shift(-1)-raw[issue].shift(-1-h),
                entry_gap=g[issue].shift(-1), signal_liquid=liquid[issue],
                all_liquid=liquid.all(axis=1), entry_date=times.shift(-1),
                exit_date=times.shift(-1-h), buy_settle=times.shift(-2),
                sell_settle=times.shift(-2-h), total=ret[issue],
                peers=ret.drop(columns=issue).mean(axis=1, skipna=False),
                excess=rel, near=near, close_excess=rel_close,
            ), index=sessions)
            frames.append(x.dropna(subset=["gap"]))
    return pd.concat(frames).rename_axis("date").reset_index().sort_values(
        ["horizon", "date", "issue"], ignore_index=True)


def independent_entries(frame):
    """One position at a time, highest current gap first. No filter on future fills.

    Input is a thresholded frame, one issuer and horizon. Require a new
    signal no earlier than the exit trade date of the previous selection.
    """
    if frame.empty:
        return frame
    if frame.horizon.nunique() != 1:
        raise ValueError("Use a single holding period")
    chosen, free = [], -1
    ordered = frame.sort_values(["t", "gap", "issue"], ascending=[True, False, True])
    for pos, row in enumerate(ordered.itertuples()):
        if row.t >= free:
            chosen.append(pos)
            free = row.t + 1 + row.horizon
    return ordered.iloc[chosen].copy()
