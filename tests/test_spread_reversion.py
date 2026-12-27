import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.spread_reversion import (
    coupon_balance, evaluate, gap_panel, holding_returns, independent_entries, relative_returns,
)


def prices():
    t = pd.bdate_range("2026-03-02", periods=10)
    m = pd.Series(t[0]+pd.to_timedelta([365, 400, 730, 820, 1100], unit="D"),
                  index=list("ABCDE"))
    z = pd.DataFrame(120+np.arange(10)[:, None]+(m-t[0]).dt.days.to_numpy()[None, :]*.15,
                     index=t, columns=m.index)
    return z, m


def test_leave_one_out_and_lag():
    z, m = prices()
    z.iloc[5, 2] += 50.
    raw, premium = gap_panel(z, m, 3)
    assert premium.iloc[:3].isna().all().all()
    assert raw.iloc[5, 2] == pytest.approx(50)
    assert premium.iloc[5, 2] == pytest.approx(0)
    z.iloc[6:] *= -10
    raw2, p2 = gap_panel(z, m, 3)
    pd.testing.assert_frame_equal(raw.iloc[:6], raw2.iloc[:6])
    pd.testing.assert_frame_equal(premium.iloc[:7], p2.iloc[:7])


def test_missing_session_is_not_a_signal_or_a_shorter_horizon():
    z, m = prices()
    z.iloc[2, 1] = np.nan
    raw, premium = gap_panel(z, m, 3)
    assert raw.iloc[2].isna().all()
    assert len(raw) == len(z)
    assert premium.iloc[3].isna().all() and premium.iloc[4].notna().all()


def test_accrual_reset_and_record_boundary():
    t = pd.bdate_range("2026-03-02", periods=6)
    c = pd.DataFrame([dict(issue="B", record=t[2], end=t[3], rub=12.)])
    bal = coupon_balance(t, ["B"], c)
    assert bal.B.tolist() == [0, 0, 0, 12, 12, 12]
    clean = pd.DataFrame({"B": [1., 100., 101., 101., 101., 101.]}, index=t)
    accr = pd.DataFrame({"B": [9., 10., 11., 0., 1., 2.]}, index=t)
    r = holding_returns(clean, accr, bal, 1)
    # Buy settles ON record, sale afterwards: dirty change -1, plus 12.
    assert r.B.iloc[0] == pytest.approx(10000*11/1011)
    assert r.B.iloc[1] == pytest.approx(10000/1010)
    assert r.B.tail(3).isna().all()


def test_missing_coupon_is_not_zero():
    t = pd.bdate_range("2026-03-02", periods=6)
    c = pd.DataFrame([dict(issue="B", record=t[2], end=t[3], rub=np.nan)])
    with pytest.raises(ValueError):
        coupon_balance(t, ["B"], c)


def test_equal_peers_and_maturity_matched_benchmark():
    z, m = prices()
    returns = z*0
    returns.loc[:, "C"] = 80
    returns.loc[:, "D"] = 42
    eq, near = relative_returns(returns, m, "C")
    np.testing.assert_allclose(eq, 80-42/4)
    np.testing.assert_allclose(near, 80-42*(730-400)/(820-400))
    with pytest.raises(ValueError):
        relative_returns(returns, m, "A")


def test_non_overlapping_ex_ante_even_when_largest_gap_later_missing():
    x = pd.DataFrame({"t":[1, 1, 2, 4, 5], "issue":list("BACAB"), "horizon":2,
                      "gap":[23, 30, 54, 33, 44], "excess":[1, np.nan, 5, 6, 9]})
    assert independent_entries(x).index.tolist() == [1, 3]


def test_return_clock_and_future_quotes_do_not_change_signal():
    z, m = prices()
    t = z.index
    q = z.rename_axis("date").reset_index().melt(id_vars="date", var_name="issue", value_name="z_pct")
    q = q.assign(close=100., wap=100., ai=0., n=10, turnover=1e7)
    q.loc[(q.issue=="C") & (q.date==t[4]), "z_pct"] += .3
    q.loc[(q.issue=="C") & (q.date==t[7]), "wap"] += .1
    c = pd.DataFrame({"issue":m.index, "record":t[-1], "end":t[-1]+pd.Timedelta(days=1), "rub":2.})
    def signal():
        out = evaluate(q, m, c, (2,), lookback=3)
        return out.loc[(out.issue=="C") & (out.date==t[4])].iloc[0]
    x = signal()
    assert x.gap == pytest.approx(30) and x.narrowing == pytest.approx(30)
    assert (x.entry_date, x.buy_settle, x.exit_date, x.sell_settle) == (t[5],t[6],t[7],t[8])
    assert x.excess == pytest.approx(10)
    q.loc[q.date>t[4], ["z_pct", "wap"]] = 90
    y = signal()
    assert y.gap == pytest.approx(x.gap)
    assert y.excess != pytest.approx(x.excess)
