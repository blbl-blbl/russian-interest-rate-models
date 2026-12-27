"""CBR calendar scraper tests: no live network access required."""

from datetime import date

import pandas as pd
import pytest

from russian_rates.policy_calendar import (
    CbrCalendarFormatError,
    fetch_policy_calendar,
    parse_policy_calendar,
    save_policy_calendar,
)


def _event(day, desc):
    return f"<article><h3>{day}</h3><p>{desc}</p></article>"


REGULAR = "Заседание Совета директоров Банка России по ключевой ставке"
OLD_REGULAR = "Заседание Совета директоров Банка России по денежно-кредитной политике"
EXTRAORDINARY = "Внеочередное заседание Совета директоров Банка России по ключевой ставке"


def test_parse_newer_and_older_calendar_with_future_dates_and_extraordinary():
    html = (
        "<html><body><nav>2027 год 2026 год 2023 год 2019 год 2018 год 2017 год 2016 год</nav>"
        + _event("12 февраля 2027 года", REGULAR)
        + _event("25 февраля 2027 года", "Резюме обсуждения ключевой ставки")
        + _event("18 декабря 2026 года", REGULAR)
        + _event("19 декабря 2025 года", REGULAR)
        + _event("20 декабря 2024 года", REGULAR)
        + _event("15 августа 2023 года", EXTRAORDINARY)
        + _event("16 декабря 2022 года", REGULAR)
        + _event("17 декабря 2021 года", REGULAR)
        + _event("18 декабря 2020 года", OLD_REGULAR)
        + _event("8 февраля", OLD_REGULAR)
        + _event("13 декабря", OLD_REGULAR)
        + _event("9 февраля", OLD_REGULAR)
        + _event("14 декабря", OLD_REGULAR)
        + _event("3 февраля", OLD_REGULAR)
        + _event("15 декабря", OLD_REGULAR)
        + _event("29 января", OLD_REGULAR)
        + _event("16 декабря", OLD_REGULAR)
        + "</body></html>"
    )
    result = parse_policy_calendar(html, start_year=2016, as_of="2026-11-27")
    assert list(result["date"].dt.year) == (
        [2016] * 2 + [2017] * 2 + [2018] * 2 + [2019] * 2
        + [2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027]
    )
    assert result.loc[result["date"] == pd.Timestamp("2023-08-15"), "meeting_type"].item() == "extraordinary"
    assert result.loc[result["date"] == pd.Timestamp("2027-02-12"), "status"].item() == "scheduled"
    assert result.loc[result["date"] == pd.Timestamp("2023-08-15"), "status"].item() == "past"
    assert pd.Timestamp("2027-02-25") not in set(result["date"])
    assert len(result) == 16



def test_extraordinary_meetings_with_date_split_across_html_nodes():
    # Reproduces incorrect assignment to 21 Feb, 11 May, 31 July when an
    # extraordinary meeting's date spans multiple tags on the CBR page.
    def split_date(day, month, year):
        return (
            f"<article><h3><span>{day}</span><span>{month}</span>"
            f"<span>{year} года</span></h3><p>{EXTRAORDINARY}</p></article>"
        )

    html = (
        "<html><body>"
        + _event("31 июля 2023 года", "Доклад о денежно-кредитной политике")
        + split_date(15, "августа", 2023)
        + _event("21 февраля 2022 года", "Доклад о денежно-кредитной политике")
        + split_date(28, "февраля", 2022)
        + split_date(8, "апреля", 2022)
        + _event("11 мая 2022 года", "Доклад о денежно-кредитной политике")
        + split_date(26, "мая", 2022)
        + "</body></html>"
    )

    result = parse_policy_calendar(html, start_year=2022, as_of="2026-11-30")
    assert result["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2022-02-28",
        "2022-04-08",
        "2022-05-26",
        "2023-08-15",
    ]
    assert result["meeting_type"].eq("extraordinary").all()
    assert pd.Timestamp("2022-02-21") not in set(result["date"])
    assert pd.Timestamp("2022-05-11") not in set(result["date"])
    assert pd.Timestamp("2023-07-31") not in set(result["date"])


def test_date_fragments_split_even_between_day_and_month():
    html = (
        "<article><h3><span>12</span><span>февраля</span>"
        "<span>2027</span><span>года</span></h3>"
        f"<p>{REGULAR}</p></article>"
    )
    parsed = parse_policy_calendar(html, start_year=2027, as_of="2026-11-30")
    assert parsed["date"].iloc[0] == pd.Timestamp("2027-02-12")


def test_parse_rejects_missing_events():
    with pytest.raises(CbrCalendarFormatError, match="No policy-rate meetings"):
        parse_policy_calendar(
            "<html><p>12 февраля 2027 года</p><p>Резюме обсуждения ключевой ставки</p></html>"
        )


def test_parse_rejects_duplicate_meeting_dates():
    html = "<body>" + _event("12 февраля 2027 года", REGULAR) * 2 + "</body>"
    with pytest.raises(CbrCalendarFormatError, match="Duplicate"):
        parse_policy_calendar(html)


def test_parse_rejects_interior_missing_year():
    html = (
        _event("12 февраля 2027 года", REGULAR)
        + _event("11 февраля 2025 года", REGULAR)
    )
    with pytest.raises(CbrCalendarFormatError, match="missing years"):
        parse_policy_calendar(html)


def test_parse_can_filter_years():
    html = (
        _event("12 февраля 2027 года", REGULAR)
        + _event("18 декабря 2026 года", REGULAR)
        + _event("20 декабря 2024 года", REGULAR)
    )
    got = parse_policy_calendar(html, start_year=2026, end_year=2027, as_of=date(2026, 11, 27))
    assert got["year"].tolist() == [2026, 2027]


class _Response:
    text = _event("12 февраля 2027 года", REGULAR)

    def raise_for_status(self):
        pass


class _Session:
    def __init__(self):
        self.urls = []

    def get(self, url, timeout):
        self.urls.append((url, timeout))
        return _Response()


def test_fetch_uses_explicit_source_and_timeout():
    session = _Session()
    result = fetch_policy_calendar(
        start_year=2027, as_of="2026-11-27", session=session
    )
    assert len(result) == 1
    assert session.urls == [("https://www.cbr.ru/dkp/cal_mp/", 30)]


def test_fetch_rejects_missing_start_year():
    with pytest.raises(CbrCalendarFormatError, match="Requested start year"):
        fetch_policy_calendar(
            start_year=2016, as_of="2026-11-27", session=_Session()
        )


def test_save_and_reload_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    frame = parse_policy_calendar(
        _event("12 февраля 2027 года", REGULAR),
        start_year=2027,
        as_of="2026-11-27",
    )
    path = tmp_path / "calendar.parquet"
    assert save_policy_calendar(frame, path) == path
    loaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(frame, loaded)
    assert not (tmp_path / ".calendar.parquet.tmp").exists()


def test_fetch_saved_html_skips_http(tmp_path):
    html_path = tmp_path / "calendar.html"
    html_path.write_text(_event("12 февраля 2027 года", REGULAR), encoding="utf-8")
    session = _Session()
    result = fetch_policy_calendar(
        start_year=2027, as_of="2026-11-30",
        session=session, html_file=html_path,
    )
    assert result["date"].iloc[0] == pd.Timestamp("2027-02-12")
    assert session.urls == []


def test_no_env_proxy_is_opt_in():
    session = _Session()
    session.trust_env = True
    fetch_policy_calendar(
        start_year=2027, session=session, no_env_proxy=True,
    )
    assert session.trust_env is False


def test_cli_can_read_saved_html(tmp_path, capsys):
    from russian_rates.policy_calendar import main
    path = tmp_path / "calendar.html"
    output = tmp_path / "calendar.parquet"
    path.write_text(_event("12 февраля 2027 года", REGULAR), encoding="utf-8")
    pytest.importorskip("pyarrow")
    code = main([
        "--start-year", "2027", "--as-of", "2026-11-30",
        "--html-file", str(path), "--output", str(output),
    ])
    assert code == 0
    assert output.exists()
    assert pd.read_parquet(output)["date"].iloc[0] == pd.Timestamp("2027-02-12")


def test_rejects_bad_timeout_without_html_file():
    with pytest.raises(ValueError, match="timeout_seconds"):
        fetch_policy_calendar(start_year=2027, timeout_seconds=0, session=_Session())
