import json
from pathlib import Path

import pandas as pd
import pytest

from russian_rates.bonds.corporate import RuoniaBullet
from russian_rates.implied_ruonia import reconstruct


@pytest.fixture
def rates():
    snap = json.loads((Path(__file__).parent / "fixtures/ruonia_2026-12-17.json").read_text())
    past = pd.DataFrame(snap["fixings"])
    past.index = pd.to_datetime(past.date)
    future = reconstruct(snap)[0].set_index("date").ruonia_forward_pct
    return pd.concat([past.rate_pct.asfreq("D", method="ffill"), future])


def test_previous_monthly_period_known_at_start(rates):
    note = RuoniaBullet("2029-08-18", 31, 1.25, True)
    # 31 Dec coupon observes 24 Oct through 23 Nov inclusive.
    fixed = rates.loc[:"2026-11-23"]
    assert note.coupon("2026-12-31", fixed) == 12.93
    assert note.accrued("2026-12-18", fixed) == 7.51
    with pytest.raises(ValueError, match="daily fixings"):
        note.coupon("2026-12-31", fixed.drop(pd.Timestamp("2026-10-24")))


def test_current_quarter_and_clean_price(rates):
    note = RuoniaBullet("2028-11-15", 91, 1.25, False)
    assert RuoniaBullet("2027-12-14", 91, 1.30, False).coupon("2026-12-15", rates) == 38.09
    ai, flows, ytm = note.value("2026-12-18", 99.58, rates)
    assert ai == 12.52
    assert flows.principal.sum() == flows.principal.iloc[-1] == 1000
    assert ytm == pytest.approx(16.4715, abs=0.0001)
    assert note.value("2026-12-18", 100, rates)[2] < ytm


def test_coupon_date_and_maturity(rates):
    note = RuoniaBullet("2027-01-29", 31, 1.30, True)
    ai, flows, _ = note.value("2026-12-29", 100., rates)
    assert ai == 0 and len(flows) == 1
    with pytest.raises(ValueError, match="live bond"):
        note.value("2027-01-29", 100., rates)


def test_leap_day_act365_fixed():
    r = pd.Series(10., index=pd.date_range("2024-01-01", "2024-04-01"))
    bond = RuoniaBullet("2024-04-01", 91, 1., False, lag_days=0)
    assert bond.coupon("2024-04-01", r) == round(1000*.11*91/365, 2)
