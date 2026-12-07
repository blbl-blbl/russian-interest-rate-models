"""Historical (P-measure) Markov policy-rate decision model for Russia.

Direction probabilities are fitted on outcomes of *regular* CBR meetings.
For "Markov Full History" the preceding decision may be extraordinary,
but an extraordinary meeting is never treated as another regular target.

The model is descriptive/statistical, NOT risk-neutral bond pricing. Future
decision-effective dates must be supplied explicitly; this module does not
infer legally effective dates from weekends or approximate CBR calendars.

Units: key rates, supports and increments are all PERCENT / percentage
points (e.g. 14.0 for a 14% policy rate, +0.5 for a 0.5 pp increase).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

DECISIONS = ("Повышение", "Сохранение", "Снижение")
DIRECTION_MODELS = ("Unconditional", "Markov Regular", "Markov Full History")
SIZE_MODELS = ("Absolute", "Relative", "Relative by phase")
VALID_STATUSES = {"matched", "hold_inferred"}
VALID_MEETING_TYPES = {"regular", "extraordinary"}


def _positive_number(value: float, name: str) -> float:
    x = float(value)
    if not np.isfinite(x) or x <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return x


def prepare_policy_history(
    audited: pd.DataFrame,
    *,
    as_of: str | date | pd.Timestamp,
    reviewed_lag_dates: Iterable[str | date | pd.Timestamp] = (),
) -> pd.DataFrame:
    """Validate decisions and return a chronologically ordered event history.

    Uncertain historical status is NOT silently interpreted as a "hold".
    The caller must explicitly supply any reviewed dates for 'review_lag'.
    Future 'pending' meetings after as_of are excluded. Check the separate
    unmatched-changes file before passing the audited table to this function.
    """
    required = {
        "date", "meeting_type", "status", "delta_pp",
        "rate_before_pct", "rate_after_pct",
    }
    missing = required.difference(audited.columns)
    if missing:
        raise ValueError(f"Missing policy decision columns: {sorted(missing)}")

    cutoff = pd.Timestamp(as_of).normalize()
    events = audited.copy()
    events["date"] = pd.to_datetime(events["date"], errors="raise").dt.normalize()
    if events["date"].isna().any() or events["date"].duplicated().any():
        raise ValueError("Missing or duplicate policy meeting dates")
    if not events["meeting_type"].isin(VALID_MEETING_TYPES).all():
        raise ValueError("Unexpected meeting_type")

    reviewed = {pd.Timestamp(x).normalize() for x in reviewed_lag_dates}
    past = events.loc[events["date"] <= cutoff].copy()
    accepted = past["status"].isin(VALID_STATUSES) | (
        past["status"].eq("review_lag") & past["date"].isin(reviewed)
    )
    if not accepted.all():
        bad = past.loc[~accepted, ["date", "status"]]
        raise ValueError(
            "Unreviewed/incomplete decisions in historical period: "
            + bad.to_string(index=False)
        )

    if past.empty:
        raise ValueError("No verified historical decisions")
    for field in ("delta_pp", "rate_before_pct", "rate_after_pct"):
        past[field] = pd.to_numeric(past[field], errors="raise")
        if not np.isfinite(past[field].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite {field}")
    if not past["rate_before_pct"].gt(0).all():
        raise ValueError("Historical rates before meetings must be positive")
    if not np.allclose(
        past["rate_after_pct"].to_numpy(dtype=float)
        - past["rate_before_pct"].to_numpy(dtype=float),
        past["delta_pp"].to_numpy(dtype=float),
        atol=1e-8,
        rtol=0,
    ):
        raise ValueError("Historical delta_pp is inconsistent with rates")
    if (
        past.loc[past["status"].eq("hold_inferred"), "delta_pp"].abs() > 1e-8
    ).any():
        raise ValueError("hold_inferred must have zero delta")

    past = past.sort_values("date").reset_index(drop=True)
    past["decision"] = np.select(
        [past["delta_pp"] > 0, past["delta_pp"] < 0],
        [DECISIONS[0], DECISIONS[2]],
        default=DECISIONS[1],
    )
    past["previous_any"] = past["decision"].shift(1)
    # This shift excludes extraordinary meeting outcomes, but still retains
    # their effect in previous_any on the next regular meeting.
    regular_index = past["meeting_type"].eq("regular")
    past["previous_regular"] = pd.Series(
        past.loc[regular_index, "decision"].shift(1), index=past.index
    )
    return past


def temperature_scale(probabilities: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    """Optional sharpening/smoothing; 1.0 is the research baseline."""
    t = _positive_number(temperature, "temperature")
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (3,) or np.any(p < 0) or not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("Probabilities must be a nonnegative vector of three entries")
    p = p / p.sum()
    # Log-space normalization handles very low but positive probabilities.
    with np.errstate(divide="ignore"):
        logits = np.log(p) / t
    logits -= np.max(logits)
    exp = np.exp(logits)
    return exp / exp.sum()


def direction_probabilities(
    train: pd.DataFrame,
    current: Mapping,
    model: str = "Markov Full History",
    *,
    alpha: float = 0.5,
    temperature: float = 1.0,
) -> np.ndarray:
    """One-step (raise, hold, cut) probabilities from past REGULAR outcomes.

    train must contain only regular meeting targets with their historical
    previous_any and previous_regular states already computed on the full
    chronological event history. current is an as-of state, NOT an outcome.
    """
    if model not in DIRECTION_MODELS:
        raise ValueError(f"Unknown direction model: {model}")
    a = _positive_number(alpha, "alpha")
    if train.empty or "decision" not in train.columns:
        raise ValueError("train must contain earlier regular decisions")

    if model == "Unconditional":
        sample = train["decision"]
    else:
        state = "previous_regular" if model == "Markov Regular" else "previous_any"
        if state not in train.columns or state not in current:
            raise ValueError(f"Missing required state: {state}")
        prev = current[state]
        if prev not in DECISIONS:
            raise ValueError("Unknown preceding decision")
        sample = train.loc[train[state].eq(prev), "decision"]
        if sample.empty:
            # Fallback for an unseen previous state.
            sample = train["decision"]

    if not sample.isin(DECISIONS).all():
        raise ValueError("Unexpected decision label in training history")
    counts = sample.value_counts().reindex(DECISIONS, fill_value=0).to_numpy(dtype=float)
    p = (counts + a) / (counts.sum() + len(DECISIONS) * a)
    return temperature_scale(p, temperature)


def _size_pool(moves, direction, size_model, previous):
    """Use regular moves of the same sign. A hold breaks a consecutive run."""
    if size_model == "Relative by phase":
        continued = moves["previous_any"].eq(direction)
        phase = moves.loc[moves["previous_any"].notna() & continued.eq(previous == direction)]
        # Small cells fall back to all past moves of the same sign.
        if len(phase) >= 5:
            moves = phase
    sizes = moves["delta_pp"].to_numpy(dtype=float)
    if size_model != "Absolute":
        sizes = sizes / moves["rate_before_pct"].to_numpy(dtype=float)
    return sizes


def predictive_distribution(
    train: pd.DataFrame,
    current: Mapping,
    probability_model: str = "Markov Full History",
    size_model: str | None = "Relative",
    *,
    alpha: float = 0.5,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Empirical finite support for next ΔK (percentage points).

    Magnitude samples use *regular* meetings only. For Relative the historical
    fractional changes are multiplied by the current policy-rate level.
    """
    if probability_model == "Always hold":
        return np.array([0.0]), np.array([1.0])
    if size_model not in SIZE_MODELS:
        raise ValueError(f"Unknown size model: {size_model}")

    p = direction_probabilities(
        train, current, probability_model, alpha=alpha,
        temperature=temperature,
    )
    fields = {"delta_pp", "rate_before_pct"}
    if not fields.issubset(train.columns):
        raise ValueError(f"Missing size columns: {sorted(fields - set(train.columns))}")

    ups = train.loc[train["delta_pp"] > 0]
    downs = train.loc[train["delta_pp"] < 0]
    if ups.empty or downs.empty:
        raise ValueError("At least one past increase and decrease are required")
    before = train["rate_before_pct"].to_numpy(dtype=float)
    if not np.isfinite(before).all() or np.any(before <= 0):
        raise ValueError("Historical pre-meeting rates must be positive")

    previous = current.get("previous_any")
    if size_model == "Relative by phase" and previous not in DECISIONS:
        raise ValueError("Phase conditioning requires previous_any")
    up_size = _size_pool(ups, DECISIONS[0], size_model, previous)
    down_size = _size_pool(downs, DECISIONS[2], size_model, previous)
    if size_model != "Absolute":
        current_rate = _positive_number(current["rate_before_pct"], "current rate")
        up_size = up_size * current_rate
        down_size = down_size * current_rate
    x = np.concatenate((up_size, [0.0], down_size))
    w = np.concatenate((
        np.full(up_size.size, p[0] / up_size.size),
        np.array([p[1]]),
        np.full(down_size.size, p[2] / down_size.size),
    ))
    if not np.isfinite(x).all():
        raise ValueError("Invalid historical change sizes")
    return x, w


def discrete_crps(
    support: Sequence[float],
    probabilities: Sequence[float],
    observed: float,
) -> float:
    """Exact CRPS of a finite discrete forecast, O(n log n)."""
    x = np.asarray(support, dtype=float)
    w = np.asarray(probabilities, dtype=float)
    if (
        x.ndim != 1 or x.shape != w.shape or x.size == 0
        or not np.isfinite(x).all() or not np.isfinite(w).all()
        or np.any(w < 0) or w.sum() <= 0 or not np.isfinite(observed)
    ):
        raise ValueError("Invalid finite predictive distribution")
    order = np.argsort(x)
    x, w = x[order], w[order] / w.sum()
    weight_before = np.cumsum(w) - w
    weighted_x_before = np.cumsum(w * x) - w * x
    pair_penalty = np.sum(w * (x * weight_before - weighted_x_before))
    return float(np.sum(w * np.abs(x - observed)) - pair_penalty)


def weighted_quantiles(
    support: Sequence[float],
    probabilities: Sequence[float],
    quantiles: Sequence[float],
) -> np.ndarray:
    """Left-inverse discrete quantiles (inclusive endpoints)."""
    x = np.asarray(support, dtype=float)
    w = np.asarray(probabilities, dtype=float)
    q = np.asarray(quantiles, dtype=float)
    if (
        x.ndim != 1 or x.size == 0 or w.shape != x.shape
        or np.any(w < 0) or w.sum() <= 0
        or not np.isfinite(x).all() or not np.isfinite(w).all()
        or not np.isfinite(q).all() or np.any((q < 0) | (q > 1))
    ):
        raise ValueError("Invalid distribution or quantile levels")
    order = np.argsort(x)
    cdf = np.cumsum(w[order] / w.sum())
    return x[order][np.clip(np.searchsorted(cdf, q, side="left"), 0, len(x) - 1)]


@dataclass(frozen=True)
class PolicyRateModel:
    """Fitted model for regular decisions, using verified historical events."""

    regular_history: pd.DataFrame
    last_decision: str
    direction_model: str = "Markov Full History"
    size_model: str = "Relative"
    alpha: float = 0.5
    temperature: float = 1.0

    def probabilities(self, previous_decision: str | None = None) -> np.ndarray:
        previous = self.last_decision if previous_decision is None else previous_decision
        current = {
            "previous_any": previous, "previous_regular": previous,
        }
        return direction_probabilities(
            self.regular_history, current, self.direction_model,
            alpha=self.alpha, temperature=self.temperature,
        )

    def distribution(
        self,
        current_rate_pct: float,
        previous_decision: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        previous = self.last_decision if previous_decision is None else previous_decision
        current = {
            "previous_any": previous, "previous_regular": previous,
            "rate_before_pct": current_rate_pct,
        }
        return predictive_distribution(
            self.regular_history, current, self.direction_model, self.size_model,
            alpha=self.alpha, temperature=self.temperature,
        )

    def transition_matrix(self) -> pd.DataFrame:
        """Rows: previous decisions, columns: next regular decisions."""
        return pd.DataFrame(
            [self.probabilities(previous) for previous in DECISIONS],
            index=pd.Index(DECISIONS, name="previous_decision"),
            columns=pd.Index(DECISIONS, name="decision"),
        )


def fit_policy_rate(
    verified_events: pd.DataFrame,
    *,
    direction_model: str = "Markov Full History",
    size_model: str = "Relative",
    alpha: float = 0.5,
    temperature: float = 1.0,
) -> PolicyRateModel:
    """Fit on verified event history (not including pending/ambiguous rows).

    Prior-state columns are always constructed from full history before
    selecting regular targets. This makes extraordinary decisions observable
    as preceding states without conflating them with regular outcomes.
    """
    if direction_model not in DIRECTION_MODELS or size_model not in SIZE_MODELS:
        raise ValueError("Invalid direction or size model")
    _positive_number(alpha, "alpha")
    _positive_number(temperature, "temperature")
    required = {"date", "meeting_type", "delta_pp", "rate_before_pct"}
    missing = required - set(verified_events.columns)
    if missing:
        raise ValueError(f"Missing verified-event columns: {sorted(missing)}")

    events = verified_events.copy()
    events["date"] = pd.to_datetime(events["date"]).dt.normalize()
    if events.empty or events["date"].isna().any() or events["date"].duplicated().any():
        raise ValueError("Event dates must be nonempty and unique")
    if not events["meeting_type"].isin(VALID_MEETING_TYPES).all():
        raise ValueError("Invalid meeting type")
    if "status" in events.columns and not events["status"].isin(
        VALID_STATUSES | {"review_lag"}
    ).all():
        raise ValueError("Unverified events cannot be fitted")

    for field in ("delta_pp", "rate_before_pct"):
        events[field] = pd.to_numeric(events[field], errors="raise")
        if not np.isfinite(events[field].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite {field}")
    if not events["rate_before_pct"].gt(0).all():
        raise ValueError("Historical rates must be positive")

    events = events.sort_values("date").reset_index(drop=True)
    events["decision"] = np.select(
        [events["delta_pp"] > 0, events["delta_pp"] < 0],
        [DECISIONS[0], DECISIONS[2]], default=DECISIONS[1],
    )
    events["previous_any"] = events["decision"].shift(1)
    regular = (
        events.loc[events["meeting_type"] == "regular"].copy()
        .reset_index(drop=True)
    )
    regular["previous_regular"] = regular["decision"].shift(1)
    if len(regular) < 2:
        raise ValueError("At least two regular policy decisions are required")
    if not regular["delta_pp"].gt(0).any() or not regular["delta_pp"].lt(0).any():
        raise ValueError("Need historical regular increases and decreases")
    return PolicyRateModel(
        regular_history=regular,
        last_decision=events["decision"].iloc[-1],
        direction_model=direction_model,
        size_model=size_model,
        alpha=alpha,
        temperature=temperature,
    )


def simulate_policy_paths(
    model: PolicyRateModel,
    *,
    start_date: str | date | pd.Timestamp,
    end_date: str | date | pd.Timestamp,
    effective_dates: Sequence[str | date | pd.Timestamp],
    initial_rate_pct: float,
    n_paths: int = 10_000,
    seed: int | None = 2026,
    initial_decision: str | None = None,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Simulate daily key rates given EXACT future decision-effective dates.

    A future extraordinary decision is NOT spontaneously generated. Supply
    only the events intended for the simulation, with verified/assumed
    effective dates. The returned array includes the initial calendar day.

    No artificial minimum/maximum rate clipping is performed. Under Absolute
    size sampling a path can become non-positive; examine this as a model
    diagnostic rather than silently concealing it.
    """
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    if start >= end:
        raise ValueError("start_date must precede end_date")
    start_rate = _positive_number(initial_rate_pct, "initial_rate_pct")
    if not isinstance(n_paths, (int, np.integer)) or n_paths < 1:
        raise ValueError("n_paths must be a positive integer")
    state_name = model.last_decision if initial_decision is None else initial_decision
    if state_name not in DECISIONS:
        raise ValueError("Invalid initial_decision")
    dates = pd.DatetimeIndex(pd.to_datetime(list(effective_dates))).normalize()
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("effective_dates must be unique and sorted")
    if ((dates <= start) | (dates > end)).any():
        raise ValueError("Every effective date must be in (start_date, end_date]")

    daily_dates = pd.date_range(start, end, freq="D")
    paths = np.full((len(daily_dates), n_paths), start_rate, dtype=float)
    rng = np.random.default_rng(seed)
    P = model.transition_matrix().to_numpy()
    state = np.full(n_paths, DECISIONS.index(state_name), dtype=int)

    train = model.regular_history
    up = train.loc[train["delta_pp"] > 0]
    down = train.loc[train["delta_pp"] < 0]
    # Partition only when phase conditioning is enabled. The baseline uses
    # one draw per moving path in its original order, preserving seeded runs.
    size_pools = {}
    for direction, moves in ((0, up), (2, down)):
        phases = (False, True) if model.size_model == "Relative by phase" else (None,)
        for continued in phases:
            previous = DECISIONS[direction] if continued else DECISIONS[1]
            size_pools[direction, continued] = _size_pool(
                moves, DECISIONS[direction], model.size_model, previous
            )

    for event_date in dates:
        day = int((event_date - start).days)
        cumulative = np.cumsum(P[state], axis=1)
        next_state = (rng.random(n_paths)[:, None] > cumulative).sum(axis=1)
        delta = np.zeros(n_paths, dtype=float)
        for (direction, continued), sizes in size_pools.items():
            mask = next_state == direction
            if continued is not None:
                mask &= (state == direction) == continued
            if mask.any():
                draws = rng.integers(len(sizes), size=int(mask.sum()))
                delta[mask] = sizes[draws]
        if model.size_model != "Absolute":
            delta *= paths[day - 1]

        paths[day:] += delta
        state = next_state
    return daily_dates, paths


def forecast_weights(
    annual_average_rates: Sequence[float],
    lower_pct: float,
    upper_pct: float,
    *,
    tolerance_pp: float = 1.0,
) -> np.ndarray:
    """Soft scenario weighting by annual-average forecast interval.

    This is a subjective weighting scheme, not an official confidence
    interval of the Bank of Russia.
    """
    a = np.asarray(annual_average_rates, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError("annual_average_rates must be nonempty and finite")
    if not np.isfinite(lower_pct) or not np.isfinite(upper_pct) or lower_pct > upper_pct:
        raise ValueError("Invalid annual-average forecast interval")
    t = _positive_number(tolerance_pp, "tolerance_pp")
    d = np.maximum(lower_pct - a, 0) + np.maximum(a - upper_pct, 0)
    log_weights = -0.5 * (d / t) ** 2
    exps = np.exp(log_weights - log_weights.max())
    return exps / exps.sum()


__all__ = [
    "DECISIONS", "DIRECTION_MODELS", "SIZE_MODELS",
    "PolicyRateModel", "prepare_policy_history", "temperature_scale",
    "direction_probabilities", "predictive_distribution", "discrete_crps",
    "weighted_quantiles", "fit_policy_rate", "simulate_policy_paths",
    "forecast_weights",
]
