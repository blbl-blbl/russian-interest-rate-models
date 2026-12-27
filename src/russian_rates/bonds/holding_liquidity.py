"""Parent company liquidity stress tests. Amounts in RUB bn, rates in fractions."""
from collections import defaultdict
from math import isclose, isfinite

import pandas as pd


def reconcile(f):
    """Back out related-party claims once, before netting the parent's cash."""
    book = f["short"] + f["long"]
    accrued = f["accrued_short"] + f["accrued_long"]
    principal = book - accrued
    related = f["related_bond"] + f["related_dfa"] + f["related_loan"]
    gross = principal - related
    net = gross - f["cash"]
    if not all(isclose(principal, n, abs_tol=1e-6) for n in (
        f["credit"] + f["paper"] + f["other"],
        f["short_principal"] + f["long_principal"],
    )):
        raise ValueError("Principal does not reconcile")
    return dict(book=book, accrued=accrued, principal=principal, related=related,
                gross=gross, net=net, residual=net-f["reported"],
                guaranteed_later=f["guaranteed"] + f["guarantee_change"])


def calendar(bonds, exercise=True):
    """Placed notional, NOT free float. Exercise each put once on remaining balance."""
    rows = []
    for isin, g in bonds.groupby("isin"):
        g = g.sort_values("repay_date")
        a = g.iloc[0]
        if any(g[c].nunique(dropna=False) != 1 for c in
               ("placed_bn", "put_date", "december_bought_bn")):
            raise ValueError(isin)
        if (not isclose(g.repay_pct.sum(), 100) or (g.repay_pct <= 0).any()
                or not 0 <= a.december_bought_bn <= a.placed_bn or a.placed_bn <= 0):
            raise ValueError(isin)
        left = 100.
        for x in g.itertuples():
            put = bool(exercise and pd.notna(a.put_date) and a.put_date < x.repay_date)
            date = a.put_date if put else x.repay_date
            part = (left if put else x.repay_pct) / 100
            rows.append(dict(isin=isin, series=a.series, date=date, kind="put" if put else "principal",
                             placed=part*a.placed_bn,
                             less_dec_buybacks=part*(a.placed_bn-a.december_bought_bn)))
            if put:
                break
            left -= x.repay_pct
    return pd.DataFrame(rows).sort_values(["date","isin"]).reset_index(drop=True)


def bridge(f, due, short_share=1.0):
    """Conditional bridge. Unknown Q4 balance rolls into either 2027 or 2028."""
    if not 0 <= short_share <= 1 or not isclose(sum(f[k] for k in ("share26","share27","share28")), 1):
        raise ValueError("Check maturity shares")
    gross = reconcile(f)["gross"]
    repaid = (f["q4_bond"] + f["q4_dfa"] + f["q4_loan"]
              + (due.placed - due.less_dec_buybacks).sum())
    new = f["new27"] + f["new28a"] + f["new28b"] + f["new_loan"]
    rolled = gross*f["share26"] - repaid
    if rolled < 0:
        raise ValueError("Recheck Q4 maturities")
    # Keep the small 2029 amortization tail inside the rounded total.
    tail = due.loc[due.date.dt.year == 2029, "placed"].sum()
    later = rolled + f["new_loan"]
    d27 = gross*f["share27"] + f["new27"] + short_share*later
    d28 = gross*f["share28"] + f["new28a"] + f["new28b"] + (1-short_share)*later - tail
    return dict(repaid=repaid, new=new, rolled=rolled, opening=gross-repaid+new,
                partial_cash=f["cash"]-repaid+new-f["q4_coupon"],
                maturities=(d27,d28,tail))


def funding(maturities, rates, dividends, overhead, cash, extra_cash_cost, disposals,
            term=2):
    """Minimum annual gross borrowing to finish nonnegative, assuming full access.

    Opening contractual debt matures on the supplied schedule. New financing is a
    bullet after 'term' years. Interest on the average balance including new draws.
    A computed requirement is not a committed credit facility.
    """
    inputs = (maturities, rates, dividends, overhead, extra_cash_cost, disposals)
    if (not maturities or any(len(x) != len(maturities) for x in inputs)
            or type(term) is not int or term < 1 or not isfinite(cash) or cash < 0
            or any(v < 0 or not isfinite(v) for x in inputs for v in x)
            or max(rates) >= 1):
        raise ValueError("Invalid financing path")
    debt = sum(maturities)
    rolled = defaultdict(float)
    out = []
    for t, (old, rate, div, op, cost, sale) in enumerate(zip(*inputs)):
        due = old + rolled[t]
        # closing cash = cash + div + sale - op - cost - interest - due + draw
        available = cash + div + sale - op - cost
        draw = max(0., due + (rate*debt - available)/(1-rate/2))
        end = debt - due + draw
        interest = rate*(debt+end)/2
        balance = max(0., available + draw - due - interest)
        out.append(dict(year=2027+t, debt_start=debt, initial_due=old, repeat_due=rolled[t],
                        due=due, cash_start=cash, rate=rate, interest=interest, dividends=div,
                        overhead=op, extra_cost=cost, sales=sale, need=draw,
                        net_change=draw-due, debt_end=end, cash_end=balance))
        rolled[t+term] += draw
        debt, cash = end, balance
    return pd.DataFrame(out)
