import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.credit_risk import DefaultCurve, Exposure, bracket


def test_curve_knots_extrapolation_and_monotonicity():
    c = DefaultCurve(.01, .025, .04)
    np.testing.assert_allclose(c.survival([0, 365, 730, 1095, 2190]), [1, .99, .975, .96, .96**2])
    assert np.all(np.diff(c.survival(np.arange(2200))) < 0)
    assert c.survival(50) == pytest.approx(.99**(50/365))
    with pytest.raises(ValueError):
        DefaultCurve(.1, .01, .2)
    with pytest.raises(ValueError):
        c.survival(-1)


def test_one_year_bullet_expected_return_and_timing():
    e = Exposure(365, 900., (365,), (100.,), 1000.)
    c = DefaultCurve.flat(.2)
    out = e.horizon(c, .4, 0, [1.])
    assert out["pd_pct"] == pytest.approx(20.)
    assert out["face_el_rub"] == pytest.approx(120.)
    assert out["claim_value_rub"] == pytest.approx(80.)
    assert out["loss_rub"] == pytest.approx(140.)
    assert out["expected_pct"] == pytest.approx(100*(960/900-1))
    assert e.cash_irr(c, .4, 730) < e.cash_irr(c, .4, 0)
    assert e.cash_irr(DefaultCurve.flat(0.), 0., 730) == pytest.approx(100*(1100/900-1))


def test_coupon_precedes_later_default_and_lagged_recovery():
    c = DefaultCurve.flat(.10)
    e = Exposure(2, 1000., (1,), (20.,), 980.)
    surv = .9**(1/365)
    a = e.horizon(c, .5, 2, np.array([1., .96, .90]))
    claim = 500*((1-surv)*.96+(surv-surv**2)*.90)
    cash = 20*surv+980*surv**2+claim
    assert a["claim_value_rub"] == pytest.approx(claim)
    assert a["expected_pct"] == pytest.approx(100*(cash/1000-1))
    with pytest.raises(ValueError):
        e.horizon(c, .5, 2, [1.])


def test_break_even_and_recovery_cases():
    e = Exposure(365, 1000., (), (), 1100.)
    assert e.threshold(5., 0., 0, [1.]) == pytest.approx(100*(1-1050/1100))
    assert e.threshold(5., .4, 0, [1.]) == pytest.approx(100*50/700)
    assert e.threshold(11., .4, 0, [1.]) == 0.
    with pytest.raises(ValueError):
        Exposure(100, 1000., (110,), (20.,), 1000.)
    with pytest.raises(ValueError):
        e.horizon(DefaultCurve.flat(.1), 1.01, 0, [1.])


def test_matching_by_remaining_days_without_extrapolation():
    dates = pd.Series(pd.to_datetime(["2027-09-22", "2027-10-22"]), index=["x","y"])
    assert bracket(pd.Timestamp("2027-10-02"), dates) == ("x","y",1/3,False)
    assert bracket(pd.Timestamp("2027-09-09"), dates) == ("x","x",0.,True)
    assert bracket(pd.Timestamp("2027-10-22"), dates) == ("y","y",0.,False)
    assert bracket(pd.Timestamp("2027-10-25"), dates) == ("y","y",0.,True)
    with pytest.raises(ValueError):
        bracket(pd.Timestamp("2027-10-25"), dates.iloc[::-1])
