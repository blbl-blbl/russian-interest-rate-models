from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from russian_rates import implied_ruonia as ir


@pytest.fixture
def snapshot():
    path = Path(__file__).parent / "fixtures" / "ruonia_2026-12-17.json"
    return json.loads(path.read_text())


def test_notebook_14_reference_and_boundaries(snapshot):
    daily, segments, checks = ir.reconstruct(snapshot)
    assert daily.date.tolist() == list(pd.date_range("2026-12-17", "2037-08-12"))
    assert segments.ruonia_forward_pct.tolist() == pytest.approx([14.912406, 15.912490, 16.387334])
    d = daily.set_index("date")
    assert d.loc["2028-12-16", "source"] == "ROISfix"
    for r in segments.itertuples():
        assert d.loc[r.start:r.end_inclusive, "ruonia_forward_pct"].eq(r.ruonia_forward_pct).all()
    assert d.loc["2034-08-16", "source"] == "OFZ-PK"
    assert d.loc["2034-08-17":, "source"].eq("extrapolated").all()
    assert checks.query("role == 'anchor'").error_bp.abs().max() < 0.5
    assert len(checks.query("role == 'check'")) == 7
    check = checks.set_index("issue").loc[["29024", "29025"]]
    assert check.replicated_pct.tolist() == pytest.approx([17.090, 17.304], abs=0.0005)
    assert check.accrued_rub.tolist() == [19.53, 8.82]


def test_controls_and_unpublished_fixings_cannot_move_curve(snapshot):
    original = ir.reconstruct(snapshot)[0]
    snapshot["quotes"]["29024"]["ytm_pct"] = 40
    del snapshot["quotes"]["29025"]
    snapshot["fixings"].append(dict(date="2026-12-17", published="2026-12-18", rate_pct=1))
    daily, _, checks = ir.reconstruct(snapshot)
    pd.testing.assert_frame_equal(original, daily)
    assert "29025" not in checks.issue.values


@pytest.mark.parametrize("field", ["turnover", "ytm_pct", "clean_pct"])
def test_invalid_anchor(snapshot, field):
    snapshot["quotes"]["29017"][field] = 0
    with pytest.raises(ValueError, match="29017"):
        ir.reconstruct(snapshot)


def test_no_silent_replacement_of_missing_data(snapshot):
    snapshot["fixings"] = snapshot["fixings"][:-8]
    with pytest.raises(ValueError, match="stale"):
        ir.reconstruct(snapshot)
    snapshot["roisfix"]["2Y"] = np.nan
    with pytest.raises(ValueError, match="2Y"):
        ir.reconstruct(snapshot)


def test_parsers_select_trade_and_keep_update_date():
    dt = date(2026, 12, 17)
    text = """var aTradeResultsData = {"dates":["16.12.2026","17.12.2026"],
        "close":[95.06,95.20],"yield":[17.11,17.08],"values":[42,43]};"""
    assert ir.parse_history(text, dt, dt) == {
        dt: dict(clean_pct=95.2, ytm_pct=17.08, turnover=43)}
    xml = b"""<Ruonia><ro><D0>2026-12-16T00:00:00+03:00</D0><ruo>13.95</ruo>
        <DateUpdate>2026-12-17T14:30:00+03:00</DateUpdate></ro></Ruonia>"""
    assert ir.parse_fixings(xml) == [dict(date="2026-12-16", published="2026-12-17", rate_pct=13.95)]


def test_replay_outputs(snapshot, tmp_path):
    source = tmp_path / "saved.json"
    source.write_text(json.dumps(snapshot))
    ir.main(["--input", str(source), "--output-dir", str(tmp_path)])
    out = tmp_path / snapshot["date"]
    assert json.loads((out / "inputs.json").read_text()) == snapshot
    for name, size in [("segments", 3), ("daily", len(pd.date_range("2026-12-17", "2037-08-12"))), ("repricing", 10)]:
        df = pd.read_csv(out / f"{name}.csv")
        assert len(df) == size


def test_latest_selects_last_swap_date_and_filters_fixings(snapshot, monkeypatch):
    dt = date(2026, 12, 17)
    monkeypatch.setattr(ir, "download_roisfix", lambda *a: {
        dt: snapshot["roisfix"], date(2026, 12, 16): snapshot["roisfix"]})
    monkeypatch.setattr(ir, "download_fixings", lambda *a: snapshot["fixings"] + [
        dict(date="2026-12-17", published="2026-12-18", rate_pct=17.)])

    class Response:
        text = """var aTradeResultsData = {"dates":["17.12.2026"],
            "close":[95.2],"yield":[17.08],"values":[43]};"""

        def raise_for_status(self):
            pass

    monkeypatch.setattr(ir.requests.Session, "get", lambda *a, **k: Response())
    result, = ir.download(date(2026, 12, 14), dt, latest=True)
    assert result["date"] == "2026-12-17"
    assert result["fixings"] == snapshot["fixings"]
    assert set(result["quotes"]) == set(ir.ISSUES)
