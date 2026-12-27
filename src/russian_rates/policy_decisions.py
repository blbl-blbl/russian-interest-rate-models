"""Audit policy-rate decisions against dated CBR key-rate observations.

Inputs (from the existing ingestion tools):
- cbr_policy_meetings.parquet: official dates of regular/extraordinary meetings.
- key_rate.parquet: observations of the key rate in percent per annum.

Unlike a seven-day rate difference, each nonzero change in the key-rate
series is detected first and then linked to the closest preceding meeting.
The table reports the FIRST OBSERVED date of a new rate, NOT necessarily
the legally effective date. If the CBR series omits weekends/holidays, the
true effective date can be anywhere after the previous observation and up
to the first observation of the new rate. Use the original press release to
verify exact effective dates when precision matters.

No rate changes are silently discarded: unmatched changes and ambiguous
meeting matches are explicitly reported.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd

DECISION_COLUMNS = [
    "date", "meeting_type", "status", "rate_before_pct",
    "rate_after_pct", "delta_pp", "first_observed_change_date",
    "previous_observation_date", "effective_date_earliest",
    "lag_days", "effective_date_precision", "source_url",
]
CHANGE_COLUMNS = [
    "first_observed_change_date", "previous_observation_date",
    "rate_before_pct", "rate_after_pct", "delta_pp",
    "closest_prior_meeting", "days_since_meeting",
]


def _prepare_inputs(
    meetings: pd.DataFrame,
    key_rates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    needed_meetings = {"date", "meeting_type"}
    needed_rates = {"date", "key_rate_pct"}
    if missing := needed_meetings.difference(meetings.columns):
        raise ValueError(f"Missing meeting columns: {sorted(missing)}")
    if missing := needed_rates.difference(key_rates.columns):
        raise ValueError(f"Missing key-rate columns: {sorted(missing)}")

    calendar = meetings.copy()
    rates = key_rates.copy()
    if calendar.empty or rates.empty:
        raise ValueError("Both calendar and key-rate series must be nonempty")

    calendar["date"] = pd.to_datetime(calendar["date"], errors="raise").dt.normalize()
    rates["date"] = pd.to_datetime(rates["date"], errors="raise").dt.normalize()
    rates["key_rate_pct"] = pd.to_numeric(rates["key_rate_pct"], errors="raise")

    for name, frame in (("meetings", calendar), ("key rates", rates)):
        if frame["date"].isna().any() or frame["date"].duplicated().any():
            raise ValueError(f"{name} contain missing/duplicate dates")

    if rates["key_rate_pct"].isna().any() or not rates["key_rate_pct"].gt(0).all():
        raise ValueError("Key-rate observations must be positive and nonmissing")
    if not calendar["meeting_type"].isin(["regular", "extraordinary"]).all():
        raise ValueError("Unexpected meeting_type (use regular / extraordinary)")

    if "source_url" not in calendar:
        calendar["source_url"] = pd.NA

    return (
        calendar.sort_values("date").reset_index(drop=True),
        rates.sort_values("date").reset_index(drop=True),
    )


def reconstruct_policy_decisions(
    meetings: pd.DataFrame,
    key_rates: pd.DataFrame,
    *,
    max_lag_days: int = 7,
    review_lag_days: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (meeting decisions, unassigned changes).

    This is an auditable *reconstruction*, not a verified press-release
    database. In particular:
    - matched: exactly one observed rate change attributable to a meeting;
    - review_lag: linked change observed unusually long after a meeting;
    - review_multiple: more than one change linked to one meeting;
    - hold_inferred: no linked change and sufficient subsequent observations;
    - pending: the available key-rate history cannot cover the full window;
    - missing_history: no rate observation yet before this meeting.

    No negative/zero or imaginary policy-rate limit is imposed.
    """
    if max_lag_days < 1:
        raise ValueError("max_lag_days must be >= 1")
    if not 0 <= review_lag_days <= max_lag_days:
        raise ValueError("review_lag_days must be between 0 and max_lag_days")

    calendar, rates = _prepare_inputs(meetings, key_rates)
    first_observation = rates["date"].iloc[0]
    last_observation = rates["date"].iloc[-1]

    previous_rate = rates["key_rate_pct"].shift()
    previous_date = rates["date"].shift()
    changed = rates["key_rate_pct"].ne(previous_rate)
    changed.iloc[0] = False

    transitions = pd.DataFrame({
        "first_observed_change_date": rates.loc[changed, "date"].to_numpy(),
        "previous_observation_date": previous_date.loc[changed].to_numpy(),
        "rate_before_pct": previous_rate.loc[changed].to_numpy(),
        "rate_after_pct": rates.loc[changed, "key_rate_pct"].to_numpy(),
    })
    transitions["delta_pp"] = (
        transitions["rate_after_pct"] - transitions["rate_before_pct"]
    ).round(10)

    # Ignore changes before the start of the supplied calendar. Such
    # changes cannot be audited against the meetings that were loaded.
    transitions = transitions.loc[
        transitions["first_observed_change_date"] >= calendar["date"].iloc[0]
    ].copy().reset_index(drop=True)

    meeting_refs = calendar[["date"]].rename(columns={"date": "closest_prior_meeting"})
    attributed = pd.merge_asof(
        transitions,
        meeting_refs,
        left_on="first_observed_change_date",
        right_on="closest_prior_meeting",
        direction="backward",
    )
    attributed["days_since_meeting"] = (
        attributed["first_observed_change_date"]
        - attributed["closest_prior_meeting"]
    ).dt.days

    plausible = (
        attributed["days_since_meeting"].ge(0)
        & attributed["days_since_meeting"].le(max_lag_days)
    )
    matched = attributed.loc[plausible].copy()
    unassigned = attributed.loc[~plausible, CHANGE_COLUMNS].copy()

    rows = []
    for meeting in calendar.itertuples(index=False):
        following = matched.loc[matched["closest_prior_meeting"] == meeting.date]
        row = {
            "date": meeting.date,
            "meeting_type": meeting.meeting_type,
            "status": "",
            "rate_before_pct": float("nan"),
            "rate_after_pct": float("nan"),
            "delta_pp": float("nan"),
            "first_observed_change_date": pd.NaT,
            "previous_observation_date": pd.NaT,
            "effective_date_earliest": pd.NaT,
            "lag_days": float("nan"),
            "effective_date_precision": "",
            "source_url": meeting.source_url,
        }

        if len(following) == 1:
            change = following.iloc[0]
            prev_observation = change["previous_observation_date"]
            first_seen = change["first_observed_change_date"]
            lag = int(change["days_since_meeting"])
            row.update({
                "status": "review_lag" if lag > review_lag_days else "matched",
                "rate_before_pct": change["rate_before_pct"],
                "rate_after_pct": change["rate_after_pct"],
                "delta_pp": change["delta_pp"],
                "first_observed_change_date": first_seen,
                "previous_observation_date": prev_observation,
                "effective_date_earliest": prev_observation + timedelta(days=1),
                "lag_days": lag,
                "effective_date_precision": (
                    "single_day"
                    if (first_seen - prev_observation).days == 1
                    else "date_window"
                ),
            })
        elif len(following) > 1:
            row["status"] = "review_multiple"
        elif meeting.date < first_observation:
            row["status"] = "missing_history"
        elif meeting.date + timedelta(days=max_lag_days) > last_observation:
            row["status"] = "pending"
        else:
            # There is no detected change attributable to this meeting.
            # The last observed rate at/before the date is only an as-of
            # reference; no future observation is used to infer its value.
            before = rates.loc[rates["date"] <= meeting.date, "key_rate_pct"]
            if before.empty:
                row["status"] = "missing_history"
            else:
                level = float(before.iloc[-1])
                row.update({
                    "status": "hold_inferred",
                    "rate_before_pct": level,
                    "rate_after_pct": level,
                    "delta_pp": 0.0,
                    "effective_date_precision": "no_change",
                })
        rows.append(row)

    decisions = pd.DataFrame.from_records(rows, columns=DECISION_COLUMNS)
    # Use explicit dtype for dates even when all corresponding values are NaT.
    for field in [
        "date", "first_observed_change_date",
        "previous_observation_date", "effective_date_earliest",
    ]:
        decisions[field] = pd.to_datetime(decisions[field])
    return decisions, unassigned.reset_index(drop=True)


def save_policy_decisions(
    decisions: pd.DataFrame,
    unmatched_changes: pd.DataFrame,
    destination: str | Path = "data/processed/cbr_policy_decisions.parquet",
    unmatched_destination: str | Path = (
        "data/processed/cbr_policy_unmatched_changes.parquet"
    ),
) -> tuple[Path, Path]:
    """Persist both outputs. Never drop unassigned rate changes."""
    paths = (Path(destination), Path(unmatched_destination))
    for frame, path in zip((decisions, unmatched_changes), paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        try:
            frame.to_parquet(temporary, index=False, engine="pyarrow")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconstruct CBR meeting decisions with audit flags"
    )
    parser.add_argument(
        "--meetings",
        default="data/processed/cbr_policy_meetings.parquet",
    )
    parser.add_argument("--key-rate", default="data/processed/key_rate.parquet")
    parser.add_argument("--output", default="data/processed/cbr_policy_decisions.parquet")
    parser.add_argument(
        "--unmatched-output",
        default="data/processed/cbr_policy_unmatched_changes.parquet",
    )
    parser.add_argument("--max-lag-days", type=int, default=7)
    parser.add_argument("--review-lag-days", type=int, default=3)
    args = parser.parse_args(argv)

    decisions, unmatched = reconstruct_policy_decisions(
        pd.read_parquet(args.meetings),
        pd.read_parquet(args.key_rate),
        max_lag_days=args.max_lag_days,
        review_lag_days=args.review_lag_days,
    )
    dest, other = save_policy_decisions(
        decisions, unmatched, args.output, args.unmatched_output
    )
    print(f"Decisions saved: {dest}")
    print(decisions.groupby(["meeting_type", "status"]).size().to_string())
    print(f"Unmatched changes: {len(unmatched)} -> {other}")

    for_problem = decisions["status"].isin(
        ["review_lag", "review_multiple", "missing_history"]
    )
    if for_problem.any():
        print("\nMEETINGS REQUIRING REVIEW:")
        print(decisions.loc[for_problem].to_string(index=False))
    if not unmatched.empty:
        print("\nUNASSIGNED RATE CHANGES:")
        print(unmatched.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
