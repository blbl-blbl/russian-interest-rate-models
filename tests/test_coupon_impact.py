from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.coupon_impact import compare_coupons, coupons
from russian_rates.bonds.spreads import SpreadModel


def example():
    dates = pd.to_datetime(["2027-03-15", "2027-06-14"])
    cash = pd.Series([38., 1039.], index=dates)
    zero = pd.Series([14., 15.], index=dates)
    return SpreadModel(pd.Timestamp("2026-12-25"), 1000., 4.4, 13.77, cash, cash, zero)


def test_roundtrip_effective_yield_and_fixed_spread():
    m = example()
    baseline = coupons(m)
    up = baseline + [0.72, 0.]
    down = baseline - [0.72, 0.]
    result = compare_coupons(m, 98.7, {"up": up, "down": down, "same": baseline})
    assert m.curve_cash.tolist() == [38., 1039.]
    t = (up.index - m.settlement).days.to_numpy() / 365
    impact = .72 / (1.14 + result.at["market", "z_bp"] / 10000)**t[0]
    for label, change in [("up", impact), ("down", -impact), ("same", 0.)]:
        r = result.loc[label]
        assert r.pv_delta_rub == pytest.approx(change)
        assert r.first_pv_delta_rub == pytest.approx(change)
        assert np.sign(r.z_delta_bp) == np.sign(r.ytm_delta_bp) == np.sign(change)
        amount = np.array([r.first_rub, 1039.])
        assert amount @ (1 + r.ytm_pct / 100)**(-t) == pytest.approx(991.4)
        assert amount @ (1 + m.zero_pct.to_numpy()/100 + r.z_bp/10000)**(-t) == pytest.approx(991.4)


def test_deferred_change_is_not_first_coupon_risk():
    m = example()
    r = compare_coupons(m, 100., {"later": coupons(m) + [0., 2.]}).loc["later"]
    assert r.first_pv_delta_rub == 0.
    assert 0 < r.pv_delta_rub < 2.
    assert r.coupons_rub == 79.


def test_single_payment_with_negative_yield_keeps_principal_once():
    m = example()
    m = replace(m, curve_cash=m.curve_cash.tail(1), flat_cash=m.flat_cash.tail(1),
                zero_pct=m.zero_pct.tail(1))
    r = compare_coupons(m, 105., {"up": coupons(m)+.72})
    assert r.at["market", "ytm_pct"] < 0
    assert r.at["up", "coupons_rub"] == pytest.approx(39.72)
    assert r.at["up", "ytm_delta_bp"] == pytest.approx(r.at["up", "z_delta_bp"])


@pytest.mark.parametrize("label,values", [("market", [12., 1.]), ("bad", [2., np.nan]),
                                          ("bad", [-1., 2.]), ("bad", [1.])])
def test_invalid_coupon_replacement(label, values):
    m = example()
    alt = pd.Series(values, index=m.curve_cash.index[:len(values)])
    with pytest.raises(ValueError):
        compare_coupons(m, 100., {label: alt})
