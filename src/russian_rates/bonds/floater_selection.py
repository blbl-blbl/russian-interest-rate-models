"""Compare four mandatory-purchase rules on a fixed universe of RUONIA bullets.

A decision uses the signal session close. Entry is the next session and exit
is h sessions after entry. Money weights are initial dirty-value weights.
"""
import numpy as np
import pandas as pd

from .spread_reversion import coupon_balance, gap_panel, holding_returns

RULES = ("max_z", "model", "liquid", "equal")


def _best(scores):
    """Maturity-sorted columns give deterministic shortest-maturity tie breaks."""
    return scores.round(10).idxmax(axis=1)


def rank_issues(z_bp, turnover, maturity, *, core_only=False, lookback=60, liquidity_days=20):
    """Choose at every close, including closes with no future return yet.

    The model compares only interior tenors. core_only applies that same
    constraint to every other rule. A nonpositive maximum still ranks first.
    A fixed regular panel is required, rather than carrying stale quotes.
    """
    if (not turnover.index.equals(z_bp.index) or not turnover.columns.equals(z_bp.columns)
            or not np.isfinite(z_bp.to_numpy()).all() or not np.isfinite(turnover.to_numpy()).all()
            or (turnover <= 0).any().any() or len(maturity) < 4
            or liquidity_days < 1 or lookback < 1):
        raise ValueError("Need complete traded panels, four tenors and positive lookbacks")
    raw, premium = gap_panel(z_bp, maturity, lookback=lookback)
    core = maturity.index[1:-1]
    eligible = core if core_only else maturity.index
    gap = (raw - premium)[core]
    liq = turnover.rolling(liquidity_days).median()
    ready = gap.notna().all(axis=1) & liq.notna().all(axis=1)
    scores = {"max_z": z_bp.loc[ready, eligible], "model": gap.loc[ready],
              "liquid": liq.loc[ready, eligible]}
    picks = pd.DataFrame({name: _best(frame) for name, frame in scores.items()})
    picks["max_z_bp"] = scores["max_z"].max(axis=1)
    picks["model_gap_bp"] = scores["model"].max(axis=1)
    picks["liquid_median_rub"] = scores["liquid"].max(axis=1)
    return picks


def _picked(frame, choices):
    idx = frame.columns.get_indexer(choices)
    if (idx < 0).any():
        raise ValueError("Missing selected instrument")
    return frame.loc[choices.index].to_numpy()[np.arange(len(choices)), idx]


def selection_panel(quotes, maturity, coupons, *, horizons=(60, 120), cost_bp=30.,
                    core_only=False, lookback=60, liquidity_days=20, price="wap"):
    """Return matched holding-period performance, bp of invested money.

    Fees are the same total bp of initial capital for every portfolio.
    The equal basket divides the initial cash budget, not the bond count.
    capacity_rub is a diagnostic: minimum realised daily turnover divided
    by initial weight across both trade dates, not a signal or a fill guarantee.
    """
    if not np.isfinite(cost_bp) or cost_bp < 0 or price not in ("close", "wap", "open"):
        raise ValueError("Invalid cost or execution price")
    if set(quotes.issue) != set(maturity.index):
        raise ValueError("Quote universe does not match terms")

    def wide(col):
        panel = quotes.pivot(index="date", columns="issue", values=col).reindex(columns=maturity.index)
        if not np.isfinite(panel.to_numpy()).all():
            raise ValueError(f"Missing {col} on fixed calendar")
        return panel

    turnover = wide("turnover")
    clean = wide(price)
    ai = wide("ai")
    if (clean <= 0).any().any() or (wide("n") <= 0).any().any() or (ai < 0).any().any():
        raise ValueError("Invalid traded prices or accrued interest")
    picks = rank_issues(100*wide("z_pct"), turnover, maturity, core_only=core_only,
                        lookback=lookback, liquidity_days=liquidity_days)
    dates = turnover.index
    periods = dates.to_period("M")
    first_day = pd.Series(~periods.duplicated(), index=dates)
    calendar = pd.Series(dates, index=dates)
    balance = coupon_balance(dates, maturity.index, coupons)
    basket = maturity.index[1:-1] if core_only else maturity.index
    frames = []
    for h in horizons:
        total = holding_returns(clean, ai, balance, h)
        valid = picks.index.intersection(dates[:-h-2])
        if valid.empty:
            continue
        out = picks.loc[valid].copy()
        out["horizon"] = h
        out["monthly"] = first_day.loc[valid]
        out["t"] = dates.get_indexer(valid)
        out["standalone"] = ((out.t-out.t.iloc[0]) % (h+1)) == 0
        for field, offset in (("entry", 1), ("buy_settle", 2), ("exit", h+1), ("sell_settle", h+2)):
            out[field] = calendar.shift(-offset).loc[valid]
        cap = pd.DataFrame(np.minimum(turnover.shift(-1), turnover.shift(-h-1)),
                           index=dates, columns=maturity.index)
        for name in RULES:
            if name == "equal":
                gross = total.loc[valid, basket].mean(axis=1, skipna=False)
                capacity = len(basket)*cap.loc[valid, basket].min(axis=1)
            else:
                gross = _picked(total, out[name])
                capacity = _picked(cap, out[name])
            out[name+"_gross_bp"] = gross
            out[name+"_net_bp"] = gross - cost_bp
            out[name+"_capacity_rub"] = capacity
        for name in RULES[:-1]:
            out[name+"_vs_equal"] = out[name+"_net_bp"]-out.equal_net_bp
        if out.isna().any().any():
            raise ValueError("Incomplete outcomes on paired execution dates")
        frames.append(out.reset_index())
    if not frames:
        raise ValueError("Insufficient history for a complete holding period")
    return pd.concat(frames, ignore_index=True)
