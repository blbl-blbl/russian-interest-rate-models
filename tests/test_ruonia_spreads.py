import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.corporate import RuoniaBullet
from russian_rates.bonds.spreads import SpreadModel, zero_rates_pct
from russian_rates.implied_ruonia import reconstruct


def test_annual_par_with_two_equal_payments():
    dt = pd.Timestamp("2026-01-01")
    flows = pd.Series([120., 1120.], index=[dt+pd.Timedelta(days=n) for n in (365,730)])
    model = SpreadModel(dt, 1000., 0., 10., flows, flows, pd.Series(10., index=flows.index))
    assert model.spreads_bp(100.) == pytest.approx((200., 200.))
    assert model.dirty_dm(0.) == pytest.approx(120./1.1 + 1120./1.1**2)
    assert model.dirty_z(0.) == pytest.approx(model.dirty_dm(0.))


def test_stub_negative_spreads_and_accrued_cash_price():
    dt = pd.Timestamp("2026-03-01")
    flows = pd.Series([1040.], index=[dt+pd.Timedelta(days=150)])
    model = SpreadModel(dt, 1000., 9., 13., flows, flows, pd.Series([12.], index=flows.index))
    # Clean = 1005 RUB, dirty = 1014 RUB. Solve the single payment analytically.
    dm, z = model.spreads_bp(100.5)
    assert dm == pytest.approx(10000*((1040/1014-1)*365/150 - .13))
    assert z == pytest.approx(10000*((1040/1014)**(365/150)-1.12))
    assert dm < 0 and z < 0
    assert model.dirty_dm(dm) == pytest.approx(1014.)
    assert model.dirty_z(z) == pytest.approx(1014.)


def test_unequal_periods_and_nonflat_zero_rates():
    dates = pd.to_datetime(["2026-02-01","2026-05-03"])
    flows = pd.Series([35., 1038.], index=dates)
    model = SpreadModel(pd.Timestamp("2026-01-01"), 1000., 0., 12., flows, flows,
                        pd.Series([13., 14.], index=dates))
    assert model.dirty_dm(50.) == pytest.approx(
        (35+1038/(1+.125*91/365))/(1+.125*31/365))
    assert model.dirty_z(50.) == pytest.approx(
        35/1.135**(31/365)+1038/1.145**(122/365))
    with pytest.raises(ValueError):
        model.spreads_bp(0.)
    with pytest.raises(ValueError):
        model.dirty_z(-12000.)


def test_exact_forward_window_and_missing_day():
    grid = pd.date_range("2028-02-27", periods=5)
    rates = pd.Series([88.,10.,11.,12.,77.], index=grid)
    zeros = zero_rates_pct(grid[1], grid[[2,4]], rates)
    assert (1+zeros.iloc[0]/100)**(1/365) == pytest.approx(1+10/36500, abs=1e-13)
    assert (1+zeros.iloc[1]/100)**(3/365) == pytest.approx(
        np.prod(1+np.array([10,11,12])/36500), abs=1e-13)
    with pytest.raises(ValueError, match="Missing"):
        zero_rates_pct(grid[1], grid[[2,4]], rates.drop(grid[2]))


def test_flat_and_forward_projections_are_separate():
    known = pd.Series(14.,index=pd.date_range("2026-01-01","2026-03-30"))
    fw = pd.Series(12.,index=pd.date_range("2026-03-31","2026-06-30"))
    note = RuoniaBullet("2026-06-30",31,1.3,True)
    s = pd.Timestamp("2026-04-01")
    a = SpreadModel.from_bullet(note,s,known,fw)
    b = SpreadModel.from_bullet(note,s,known,fw+3.)
    c = SpreadModel.from_bullet(note,s,known,fw,discount_forward_pct=fw+3.)
    assert a.flat_cash.iloc[0] == a.curve_cash.iloc[0]
    assert a.flat_cash.equals(b.flat_cash)
    assert not a.curve_cash.equals(b.curve_cash)
    assert a.curve_cash.equals(c.curve_cash)
    assert a.spreads_bp(100.)[0] == b.spreads_bp(100.)[0]
    assert c.spreads_bp(100.)[1] < a.spreads_bp(100.)[1]
    with pytest.raises(ValueError, match="contiguous"):
        SpreadModel.from_bullet(note,s,known,fw.iloc[1:])


def test_saved_short_floater_and_price_direction():
    path = Path(__file__).parent/"fixtures"/"ruonia_2026-12-17.json"
    snap = json.loads(path.read_text())
    raw = pd.DataFrame(snap["fixings"])
    known = raw.set_index(pd.to_datetime(raw.date)).rate_pct.asfreq("D", method="ffill")
    fw = reconstruct(snap)[0].set_index("date").ruonia_forward_pct
    note = RuoniaBullet("2027-01-29",31,1.3,True)
    m = SpreadModel.from_bullet(note,snap["settlement"],known,fw)
    assert m.accrued == 8.37
    assert m.spreads_bp(100.1) == pytest.approx((42.40,44.10), abs=.01)
    assert np.all(np.array(m.spreads_bp(100.)) > m.spreads_bp(100.1))
