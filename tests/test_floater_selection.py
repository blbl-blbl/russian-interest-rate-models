import numpy as np
import pandas as pd
import pytest

from russian_rates.bonds.floater_selection import RULES, rank_issues, selection_panel


def example():
    d = pd.bdate_range("2026-01-05", periods=250, name="date")
    m = pd.Series(pd.date_range("2028-01-01", periods=4, freq="100D"),
                  index=list("ABCD"))
    z = pd.DataFrame(100., index=d, columns=m.index)
    volume = pd.DataFrame(1000., index=d, columns=m.index)
    return d, m, z, volume


def test_scores_ignore_future_and_use_different_windows():
    d, m, z, v = example()
    z.loc[d[60], ["B", "D"]] += [15, 20]
    v.loc[d[:41], "A"] = 5000
    v.loc[d[41:61], "C"] = 2000
    v.loc[d[60], "B"] = 100000
    row = rank_issues(z, v, m).iloc[0]
    assert row.name == d[60]
    assert (row.max_z, row.model, row.liquid) == ("D", "B", "C")
    assert row.liquid_median_rub == 2000
    assert row.max_z_bp == 120
    assert rank_issues(z, v, m, core_only=True).iloc[0].max_z == "B"
    z.iloc[61:, 0] = 5000
    v.iloc[61:, 0] = 5000
    pd.testing.assert_series_equal(rank_issues(z, v, m).iloc[0], row)
    pd.testing.assert_series_equal(rank_issues(z.iloc[:61], v.iloc[:61], m).iloc[0], row)


def test_purchase_even_if_both_interior_gaps_negative():
    d, m, z, v = example()
    z.loc[d[60], ["A", "D"]] += 35
    row = rank_issues(z, v, m).iloc[0]
    assert row.max_z == row.liquid == "A"
    assert row.model == "B" and row.model_gap_bp < 0
    v.iloc[60, 3] = 0
    with pytest.raises(ValueError):
        rank_issues(z, v, m)


def panel():
    d, m, z, v = example()
    quotes = pd.DataFrame({
        "date": d.repeat(4), "issue": np.tile(m.index, len(d)),
        "n": 10, "wap": np.tile([80., 100., 100., 120.], len(d)),
        "ai": 0., "turnover": v.values.ravel(), "z_pct": z.values.ravel()/100,
    })
    coupons = pd.DataFrame([
        dict(issue=i, record=d[j], end=d[j+1], rub=8. if j == 62 else 40.)
        for i in m.index for j in (62, 122)
    ])
    return d, m, quotes, coupons


def test_inclusive_entry_record_exclusive_sale_and_equal_initial_cash():
    d, m, q, c = panel()
    q.loc[(q.date == d[121]) & (q.issue == "A"), "wap"] = 82.
    q.loc[(q.date == d[122]) & (q.issue == "A"), "ai"] = 4.
    row = selection_panel(q, m, c).iloc[0]
    assert (row.date, row.entry, row.buy_settle, row.exit, row.sell_settle) == tuple(
        d[[60, 61, 62, 121, 122]])
    assert row.max_z == "A"
    assert row.max_z_net_bp == pytest.approx(10000*(20+4+8)/800 - 30)
    expected = 10000*np.mean([32/800, 8/1000, 8/1000, 8/1200])
    assert row.equal_net_bp == pytest.approx(expected - 30)
    assert row.equal_capacity_rub == 4000
    assert row.max_z_vs_equal == pytest.approx(400-expected)
    core = selection_panel(q, m, c, core_only=True).iloc[0]
    assert core.equal_gross_bp == pytest.approx(80)
    assert core.equal_capacity_rub == 2000


def test_all_dates_horizons_and_common_cost():
    d, m, q, c = panel()
    a = selection_panel(q, m, c)
    b = selection_panel(q, m, c, cost_bp=0.)
    assert list(a.groupby("horizon").size()) == [128, 68]
    for h, g in a.groupby("horizon"):
        assert g.sell_settle.iloc[-1] == d[-1]
        assert list(g.loc[g.standalone, "t"]) == list(range(60, len(d)-h-2, h+1))
        assert list(g.loc[g.monthly, "date"]) == list(
            d[(~d.to_period("M").duplicated()) & (d >= d[60]) & (d <= d[-h-3])])
    for r in RULES:
        np.testing.assert_allclose(a[r+"_net_bp"], b[r+"_net_bp"]-30)
        if r != "equal":
            np.testing.assert_allclose(a[r+"_vs_equal"], b[r+"_vs_equal"])
    with pytest.raises(ValueError, match="Missing"):
        selection_panel(q.iloc[1:], m, c)
    with pytest.raises(ValueError, match="Insufficient"):
        selection_panel(q, m, c, horizons=(200,))
