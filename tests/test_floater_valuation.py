import pandas as pd
import pytest

from russian_rates.bonds.floater_valuation import (
    effective_yield, fitted_z, holding, index_cash, issuer_levels, pv,
    quote_cost, ruonia_index,
)


def test_index_weekend_then_business_day_and_leap_year():
    r = pd.Series([10., 8.], index=pd.to_datetime(["2023-12-29", "2024-01-02"]))
    idx = ruonia_index(r)
    latest = 1 + .10*(3/365+1/366)
    assert idx.loc["2024-01-02"] == pytest.approx(latest)
    assert idx.loc["2024-01-03"] == pytest.approx(latest*(1+.08/366))
    assert index_cash("2024-01-05", "2024-01-09", idx) == pytest.approx(
        round(1000*(latest-1+.0175*4/365), 2))
    with pytest.raises(ValueError):
        ruonia_index(r.iloc[::-1])


def test_same_issuer_excludes_self_and_handles_edges():
    m = pd.Series(pd.date_range("2028-01-01", periods=4, freq="100D"), index=list("abcd"))
    hist = pd.DataFrame([[100., 120., 155., 160.]]*60, columns=m.index,
                        index=pd.bdate_range("2026-01-01", periods=60))
    now = hist.iloc[0].copy()+10
    now["c"] += 30.
    targets = issuer_levels(m, now, hist)
    assert targets.at["c", "gap_bp"] == pytest.approx(30.)
    assert targets.at["c", "basis"] == "interior"
    assert targets.at["a", "basis"] == "edge_proxy"
    assert targets.at["a", "target_bp"] == pytest.approx(110.)
    now["c"] -= 150.
    assert issuer_levels(m, now, hist).at["c", "target_bp"] == pytest.approx(165.)
    with pytest.raises(ValueError):
        issuer_levels(m, now, hist.iloc[1:])


def test_pv_yield_and_spread_round_trip():
    entry = pd.Timestamp("2026-12-29")
    days = pd.date_range(entry, periods=366)
    fwd = pd.Series(10., index=days)
    c = pd.Series([140.], index=days[-1:])
    assert effective_yield(c, entry, 1000) == pytest.approx(14.)
    z = fitted_z(c, entry, fwd, 1000.)
    assert z == pytest.approx(10000*(1.14-(1+.10/365)**365))
    assert pv(c, entry, fwd, z) == pytest.approx(1000.)
    assert pv(c, entry, fwd, z+20) < 1000.
    assert c.iloc[-1] == 140.


def test_fees_apply_on_dirty_value_and_cross_width_once():
    quote = quote_cost(99.8, 100.2, 14., 5.)
    assert quote["outlay_rub"] == pytest.approx(1016*1.0005)
    assert quote["bid_net_rub"] == pytest.approx(1012*.9995)
    with pytest.raises(ValueError):
        quote_cost(100.1, 100., 0., 5.)


def test_sale_settlement_record_date_and_entitlement_not_double_counted():
    d = pd.date_range("2026-12-29", periods=400)
    rates = pd.Series(0., index=d)
    coupons = pd.Series([30., 35., 40.], index=d[[1, 92, 183]])
    records = pd.Series(d[[0, 91, 182]], index=coupons.index)
    result = holding(coupons, records, d[0], d[91], rates, 0., 99.8, 100., 12.)
    assert result["cash_rub"] == 30.
    assert result["exit_bid_dirty_rub"] == pytest.approx(1074.)
    expected = ((30.+1074*.9995)/(1012.*1.0005)-1)*100
    assert result["return_pct"] == pytest.approx(expected)
    later = holding(coupons, records, d[0], d[92], rates, 0., 99.8, 100., 12.)
    assert later["cash_rub"] == 65.
    assert later["exit_bid_dirty_rub"] == pytest.approx(1039.)
    with pytest.raises(ValueError):
        holding(coupons, records, d[1], d[92], rates, 0., 99.8, 100., 12.)
