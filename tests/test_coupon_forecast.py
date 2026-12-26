import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.corporate import RuoniaBullet
from russian_rates.bonds.coupon_forecast import coupon_window


def sample():
    dates = pd.bdate_range("2024-11-01", "2025-09-01")
    fix = pd.DataFrame({"date": dates, "published": dates + pd.offsets.BDay(),
                        "ruonia_pct": np.full(len(dates), 15.)})
    return dates, fix


def test_mixed_known_and_unpublished_same_day():
    cal, fix = sample()
    bond = RuoniaBullet("2025-05-19", 91, 1.25, False)
    window = coupon_window(bond, "2025-05-19", "2025-02-17", fix, cal)
    assert window.days[0] == pd.Timestamp("2025-02-11")
    assert window.days[-1] == pd.Timestamp("2025-05-12")
    assert window.known_days == 3
    # Friday's fixing is published Monday. At Monday open it is still unknown.
    assert window.missing[0] == pd.Timestamp("2025-02-14")
    scenario = pd.Series(20., index=cal)
    path = window.path(scenario)
    assert (path.iloc[:3] == 15.).all() and (path.iloc[3:] == 20.).all()
    assert path.loc["2025-02-16"] == 20.
    fix.loc[fix.published >= "2025-02-17", "ruonia_pct"] = -99.
    replay = coupon_window(bond, "2025-05-19", "2025-02-17", fix, cal)
    pd.testing.assert_series_equal(path, replay.path(scenario))
    with pytest.raises(ValueError, match="Missing"):
        window.path(scenario.drop(window.missing[0]))


def test_prior_period_is_known_at_start_but_not_one_month_earlier():
    cal, fix = sample()
    b = RuoniaBullet("2025-04-30", 31, 1.3, True)
    today = coupon_window(b, b.maturity, "2025-03-30", fix, cal)
    assert today.missing.empty and today.known_days == 31
    assert today.days[-1] == pd.Timestamp("2025-03-23")
    assert b.coupon(b.maturity, today.path(pd.Series(dtype=float))) == 13.84
    earlier = coupon_window(b, b.maturity, "2025-02-27", fix, cal)
    assert 0 < earlier.known_days < 31


def test_bad_calendar_or_off_schedule_date_rejected():
    cal, fix = sample()
    b = RuoniaBullet("2025-05-19", 91, 1.25, False)
    with pytest.raises(ValueError, match="schedule"):
        coupon_window(b, "2025-05-18", "2025-02-17", fix, cal)
    with pytest.raises(ValueError, match="calendar"):
        coupon_window(b, b.maturity, "2025-02-17", fix, cal[:40])
