"""Regression tests for the audited CBR meeting/rate-change alignment."""

import pandas as pd
import pytest

from russian_rates.policy_decisions import (
    reconstruct_policy_decisions,
    save_policy_decisions,
)


def calendar(items):
    return pd.DataFrame(
        [
            {
                "date": pd.Timestamp(d),
                "meeting_type": kind,
                "source_url": "https://www.cbr.ru/dkp/cal_mp/",
            }
            for d, kind in items
        ]
    )


def rates(items):
    return pd.DataFrame(items, columns=["date", "key_rate_pct"]).assign(
        date=lambda f: pd.to_datetime(f["date"])
    )


def test_regular_hold_and_extraordinary_same_day_change():
    meetings = calendar([
        ("2022-02-11", "regular"),
        ("2022-02-28", "extraordinary"),
        ("2022-03-18", "regular"),
    ])
    history = rates([
        ("2022-02-10", 9.5),
        ("2022-02-11", 9.5),
        ("2022-02-14", 9.5),
        ("2022-02-28", 20.0),
        ("2022-03-01", 20.0),
        ("2022-03-18", 20.0),
        ("2022-03-21", 20.0),
        ("2022-03-28", 20.0),
    ])
    decisions, unmatched = reconstruct_policy_decisions(meetings, history)
    assert decisions["status"].tolist() == [
        "hold_inferred", "matched", "hold_inferred"
    ]
    assert decisions["delta_pp"].tolist() == [0, 10.5, 0]
    assert decisions["meeting_type"].tolist()[1] == "extraordinary"
    assert decisions["effective_date_precision"].iloc[1] == "date_window"
    assert decisions["first_observed_change_date"].iloc[1] == pd.Timestamp("2022-02-28")
    assert decisions["effective_date_earliest"].iloc[1] == pd.Timestamp("2022-02-15")
    assert unmatched.empty


def test_change_observed_on_monday_does_not_invent_effective_date():
    meetings = calendar([("2023-02-10", "regular")])
    history = rates([
        ("2023-02-09", 7.5),
        ("2023-02-10", 7.5),
        ("2023-02-13", 8.5),
        ("2023-02-20", 8.5),
    ])
    decisions, unmatched = reconstruct_policy_decisions(meetings, history)
    row = decisions.iloc[0]
    assert row["status"] == "matched"
    assert row["delta_pp"] == 1
    assert row["lag_days"] == 3
    assert row["effective_date_earliest"] == pd.Timestamp("2023-02-11")
    assert row["first_observed_change_date"] == pd.Timestamp("2023-02-13")
    assert row["effective_date_precision"] == "date_window"
    assert unmatched.empty


def test_exact_single_day_transition_is_marked_single_day():
    meetings = calendar([("2023-08-15", "extraordinary")])
    history = rates([
        ("2023-08-14", 8.5),
        ("2023-08-15", 12),
        ("2023-08-16", 12),
    ])
    decisions, unmatched = reconstruct_policy_decisions(meetings, history)
    assert decisions["status"].iloc[0] == "matched"
    assert decisions["effective_date_precision"].iloc[0] == "single_day"
    assert decisions["effective_date_earliest"].iloc[0] == pd.Timestamp("2023-08-15")
    assert unmatched.empty


def test_unassigned_change_and_missing_future_window_reported():
    meetings = calendar([
        ("2024-01-12", "regular"),
        ("2024-02-16", "regular"),
    ])
    history = rates([
        ("2024-01-10", 15),
        ("2024-01-12", 15),
        ("2024-01-22", 16),
        ("2024-02-16", 16),
        ("2024-02-19", 16),
    ])
    decisions, unmatched = reconstruct_policy_decisions(meetings, history)
    assert decisions["status"].tolist() == ["hold_inferred", "pending"]
    assert pd.isna(decisions.loc[1, "delta_pp"])
    assert len(unmatched) == 1
    assert unmatched.loc[0, "delta_pp"] == 1
    assert unmatched.loc[0, "first_observed_change_date"] == pd.Timestamp("2024-01-22")


def test_multiple_changes_for_one_meeting_requires_review():
    meetings = calendar([("2024-01-12", "regular")])
    history = rates([
        ("2024-01-11", 15),
        ("2024-01-12", 15),
        ("2024-01-15", 16),
        ("2024-01-17", 14),
        ("2024-01-22", 14),
    ])
    decisions, unmatched = reconstruct_policy_decisions(meetings, history)
    assert decisions["status"].iloc[0] == "review_multiple"
    assert pd.isna(decisions["delta_pp"].iloc[0])
    assert unmatched.empty


def test_long_lag_requires_review():
    meetings = calendar([("2024-01-12", "regular")])
    history = rates([
        ("2024-01-11", 15),
        ("2024-01-12", 15),
        ("2024-01-18", 16),
        ("2024-01-22", 16),
    ])
    decisions, _ = reconstruct_policy_decisions(
        meetings, history, review_lag_days=3
    )
    assert decisions["status"].iloc[0] == "review_lag"
    assert decisions["lag_days"].iloc[0] == 6


def test_invalid_duplicate_dates_and_invalid_rate():
    meetings = calendar([("2024-01-12", "regular")])
    history = rates([("2024-01-10", 14), ("2024-01-11", 14)])
    with pytest.raises(ValueError, match="duplicate dates"):
        reconstruct_policy_decisions(pd.concat([meetings, meetings]), history)
    with pytest.raises(ValueError, match="positive"):
        reconstruct_policy_decisions(meetings, rates([("2024-01-10", -1)]))
    with pytest.raises(ValueError, match="max_lag_days"):
        reconstruct_policy_decisions(meetings, history, max_lag_days=0)


def test_save_and_read_both_outputs(tmp_path):
    pytest.importorskip("pyarrow")
    meetings = calendar([("2024-01-12", "regular")])
    history = rates([
        ("2024-01-11", 15),
        ("2024-01-12", 15),
        ("2024-01-22", 16),
    ])
    decisions, unmatched = reconstruct_policy_decisions(meetings, history)
    a, b = save_policy_decisions(
        decisions,
        unmatched,
        tmp_path / "decisions.parquet",
        tmp_path / "unmatched.parquet",
    )
    pd.testing.assert_frame_equal(pd.read_parquet(a), decisions)
    pd.testing.assert_frame_equal(pd.read_parquet(b), unmatched)
