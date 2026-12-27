from datetime import date
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from russian_rates import ruonia_forwards as fw

QUOTES = dict(zip(fw.MATURITIES, (13.99, 13.99, 14.01, 14.03, 14.08, 14.19, 14.55, 14.64)))
AS_OF = date(2026, 12, 7)


def test_daily_curve_reprices_all_swaps_and_stops_at_2y():
    nodes = fw.bootstrap_roisfix(AS_OF, QUOTES)
    daily = fw.daily_forwards(nodes)
    assert daily.index[-1] == pd.Timestamp("2028-12-06")
    dfs = (1 + daily / 36500).cumprod().rdiv(1)
    for node in nodes.itertuples():
        df = dfs.loc[node.end - pd.Timedelta(days=1)]
        assert df == pytest.approx(node.discount_factor)
        annuity = (node.end - node.as_of).days / 365 * df
        if node.tenor == "2Y":
            d1 = nodes.loc[nodes.tenor == "1Y", "discount_factor"].item()
            annuity = d1 + 366 / 365 * df  # leap day in year two
        assert (1 - df) / annuity * 100 == pytest.approx(node.ois_quote_pct)


def test_archived_xml_and_missing_publication():
    session = Mock()
    response = session.get.return_value
    response.content = b'<archive><values><date>07-12-2026</date><value name="1Y">14,55</value></values></archive>'
    assert fw.download_roisfix(session, AS_OF, AS_OF) == {AS_OF: {"1Y": 14.55}}
    with pytest.raises(ValueError, match="Unexpected or duplicate"):
        fw.download_roisfix(session, date(2026, 12, 8), date(2026, 12, 8))
    response.content = b"<archive/>"
    assert fw.download_roisfix(session, AS_OF, AS_OF) == {}


def test_incomplete_and_older_fixings():
    one_year = {term: value for term, value in QUOTES.items() if term != "2Y"}
    nodes = fw.bootstrap_roisfix(AS_OF, one_year)
    assert nodes.tenor.iloc[-1] == "1Y"
    with pytest.raises(ValueError):
        fw.bootstrap_roisfix(AS_OF, {"1Y": 14.55})
    with pytest.raises(ValueError):
        fw.bootstrap_roisfix(AS_OF, {**QUOTES, "1Y": np.nan})


def test_moex_rejects_empty_or_stale_payload():
    session = Mock()
    response = session.get.return_value
    for rows in ([], [["2026-12-04", 14.5]]):
        response.json.return_value = {"curve": {"columns": ["tradedate", "rate"], "data": rows}}
        with pytest.raises(ValueError, match="No dated MOEX"):
            fw.download_moex(session, AS_OF, "test-token")


def test_all_dash_days_in_history_are_skipped_without_substitution():
    session = Mock()
    response = session.get.return_value
    response.content = b"""<archive>
        <values><date>07-05-2025</date><value name="1Y">19,01</value></values>
        <values><date>08-05-2025</date>
          <value name="1W">--</value><value name="1Y"> -- </value></values>
    </archive>"""
    start, end = date(2025, 5, 7), date(2025, 5, 8)
    assert fw.download_roisfix(session, start, end) == {start: {"1Y": 19.01}}
    response.content = response.content.replace(b" -- ", b"19.01")
    with pytest.raises(ValueError, match="Missing ROISfix"):
        fw.download_roisfix(session, start, end)


def test_duplicate_placeholder_cannot_hide_a_date_collision():
    session = Mock()
    session.get.return_value.content = b"""<archive>
        <values><date>07-12-2026</date><value name="1Y">--</value></values>
        <values><date>07-12-2026</date><value name="1Y">14.55</value></values>
    </archive>"""
    with pytest.raises(ValueError, match="duplicate"):
        fw.download_roisfix(session, AS_OF, AS_OF)
