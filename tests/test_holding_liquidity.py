from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.holding_liquidity import bridge, calendar, funding, reconcile

INPUTS = Path(__file__).resolve().parents[1]/"notebooks"/"inputs"


@pytest.fixture
def snap():
    facts = pd.read_csv(INPUTS/"afk_facts_20261227.csv").set_index("key").value.to_dict()
    bonds = pd.read_csv(INPUTS/"afk_bonds_20261227.csv", parse_dates=["put_date", "repay_date"])
    return facts, bonds


def test_principal_and_related_exclusions(snap):
    f, _ = snap
    r = reconcile(f)
    assert r["principal"] == pytest.approx(642.843528)
    assert r["net"] == pytest.approx(244.523384)
    assert r["guaranteed_later"] == pytest.approx(335.139331)
    assert reconcile(dict(f, guaranteed=0., resource=0.))["gross"] == r["gross"]
    with pytest.raises(ValueError):
        reconcile(dict(f, short=0.))


def test_calendar_no_double_count(snap):
    _, bonds = snap
    assert bonds["isin"].nunique() == 34
    full = calendar(bonds)
    no_put = calendar(bonds, exercise=False)
    assert full.placed.sum() == no_put.placed.sum() == 363.5
    assert full.less_dec_buybacks.sum() == pytest.approx(340.207603)
    assert full.loc[full.date <= "2027-06-21", "placed"].sum() == 159.5
    assert no_put.loc[no_put.date <= "2027-06-21", "placed"].sum() == 39
    assert len(full.query("series=='002P-04'")) == 8
    assert full.loc[full.date.dt.year == 2029, "placed"].sum() == .75


def test_partial_amortization_before_put(snap):
    _, b = snap
    a = b.query("series=='002P-04'").assign(put_date=pd.Timestamp("2028-01-01"))
    c = calendar(a)
    assert c.kind.tolist() == ["principal", "put"]
    np.testing.assert_allclose(c.placed, [.25, 1.75])
    with pytest.raises(ValueError):
        calendar(a.iloc[1:])


def test_principal_conserved_under_roll(snap):
    f, bonds = snap
    due = calendar(bonds)
    for share in (0., .5, 1.):
        b = bridge(f, due, share)
        assert sum(b["maturities"]) == pytest.approx(265.016982)
        assert b["opening"] == pytest.approx(sum(b["maturities"]))
        assert b["partial_cash"] == pytest.approx(14.647288)
        assert b["rolled"] > 0
    with pytest.raises(ValueError):
        bridge(f, due, 1.1)


def test_repeat_funding_and_balances():
    p = funding([100, 30, 10], [.2]*3, [15]*3, [5]*3, 10, [1]*3, [3,0,0])
    assert p.need[0] == pytest.approx(100+(28-22)/.9)
    assert p.due[2] == pytest.approx(p.need[0]+10)
    np.testing.assert_allclose(p.debt_start+p.need-p.due, p.debt_end)
    np.testing.assert_allclose(p.cash_start + p.dividends + p.sales + p.need - p.interest
                               - p.due - p.overhead - p.extra_cost, p.cash_end, atol=1e-10)


def test_surplus_and_no_negative_borrowing():
    p = funding([20, 5], [0, 0], [2, 2], [0, 0], 25, [0, 0], [1, 0])
    assert not p.need.any()
    assert p.cash_end.tolist() == [8., 5.]
    assert p.debt_end.tolist() == [5., 0.]
    with pytest.raises(ValueError):
        funding([1], [.15], [0], [0], 10, [0], [0], term=0)
