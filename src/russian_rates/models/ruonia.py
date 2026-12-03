"""Simulated RUONIA = simulated CBR key rate + Vasicek OU spread.

All rates supplied to/out of the public interface use percent / percentage
points, e.g. 14.0 is a key rate of 14% and -0.2 is a spread of -0.2 pp.
Vasicek parameters are INTERNAL decimals (0.01 = 1 pp) with ACT/365 time.

Gaussian is the baseline. Historical and policy-conditional residual bootstrap
are sensitivity analyses, not historically validated predictive improvements.
Observations default to weekdays WITHOUT official Russian holidays; for real
fixings supply an explicit observation calendar. Values between observation
dates are carried forward. The model describes a P-measure rate forecast, not
a Q-measure bond valuation or the legal rate-fixing rules of any issuance.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np
import pandas as pd

from .vasicek import (
    calibrate_profile,
    conditional_moments,
    prepare_transitions,
    standardized_residuals,
)


@dataclass(frozen=True)
class VasicekSpreadModel:
    a: float
    b: float
    sigma: float
    initial_date: pd.Timestamp
    initial_spread_decimal: float
    innovations_all: np.ndarray
    innovations_normal: np.ndarray
    innovations_policy_change: np.ndarray

    @property
    def half_life_days(self) -> float:
        return float(np.log(2.0) * 365.0 / self.a)


@dataclass(frozen=True)
class RUONIASimulation:
    dates: pd.DatetimeIndex
    key_rate_pct: np.ndarray
    spread_pp: np.ndarray
    ruonia_pct: np.ndarray
    observation_dates: pd.DatetimeIndex
    method: str
    event_count_per_path: np.ndarray


def _dates(values: Sequence | pd.DatetimeIndex, label: str) -> pd.DatetimeIndex:
    out = pd.DatetimeIndex(pd.to_datetime(values))
    if (
        out.hasnans or out.tz is not None
        or out.has_duplicates or not out.is_monotonic_increasing
        or (out != out.normalize()).any()
    ):
        raise ValueError(f"{label} must contain unique, sorted, timezone-naive dates")
    return out


def _numeric_array(x, name: str, *, ndim: int) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    if values.ndim != ndim or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite {ndim}-D numeric array")
    return values


def fit_ruonia_spread(
    aligned_history: pd.DataFrame,
    *,
    start: str | date | pd.Timestamp | None = "2023-01-01",
    as_of: str | date | pd.Timestamp | None = None,
    a_bounds: tuple[float, float] = (0.001, 200.0),
) -> VasicekSpreadModel:
    """Calibrate OU spread and extract standardized historical innovations.

    Pass already-aligned, observed columns: date, spread_pp, key_rate_pct.
    The input's LAST spread is the initial state for future simulations.
    Innovations are separated according to changes of the key rate between
    successive observed RUONIA dates. Group means are removed separately
    but historical conditional variance is preserved.
    """
    required = {"date", "spread_pp", "key_rate_pct"}
    if missing := required - set(aligned_history.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = aligned_history[list(required)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if df["date"].isna().any() or df["date"].duplicated().any():
        raise ValueError("Missing or repeated historical dates")
    for field in ("spread_pp", "key_rate_pct"):
        df[field] = pd.to_numeric(df[field], errors="raise")
        if not np.isfinite(df[field].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite {field}")
    if start is not None:
        df = df.loc[df["date"] >= pd.Timestamp(start)]
    if as_of is not None:
        df = df.loc[df["date"] <= pd.Timestamp(as_of)]
    df = df.reset_index(drop=True)
    if len(df) < 4:
        raise ValueError("At least four historical observations are required")

    prev, nxt, gap = prepare_transitions(df, "spread_pp")
    fit = calibrate_profile(prev, nxt, gap, a_bounds=a_bounds)
    z = _numeric_array(
        standardized_residuals(
            fit["a"], fit["b"], fit["sigma"], prev, nxt, gap
        ),
        "standardized residuals",
        ndim=1,
    )
    changed = df["key_rate_pct"].diff().abs().iloc[1:].to_numpy() > 1e-10
    regular_z, event_z = z[~changed], z[changed]
    if regular_z.size < 2:
        raise ValueError("Not enough normal-day historical innovations")
    return VasicekSpreadModel(
        a=float(fit["a"]),
        b=float(fit["b"]),
        sigma=float(fit["sigma"]),
        initial_date=pd.Timestamp(df["date"].iloc[-1]).normalize(),
        initial_spread_decimal=float(df["spread_pp"].iloc[-1]) / 100.0,
        innovations_all=z - z.mean(),
        innovations_normal=regular_z - regular_z.mean(),
        innovations_policy_change=(
            event_z - event_z.mean() if event_z.size else event_z
        ),
    )


def expected_spread_paths(
    dates: Sequence | pd.DatetimeIndex,
    model: VasicekSpreadModel,
    *,
    observation_dates: Sequence | pd.DatetimeIndex | None = None,
) -> np.ndarray:
    """Analytical expected spread (pp) on each calendar date, with carry-forward."""
    daily, observed = _observation_calendar(dates, model, observation_dates)
    elapsed = np.asarray((observed - model.initial_date).days, dtype=float) / 365.0
    expected = model.b + (
        model.initial_spread_decimal - model.b
    ) * np.exp(-model.a * elapsed)
    daily_indices = observed.searchsorted(daily, side="right") - 1
    return expected[daily_indices] * 100.0


def _observation_calendar(
    dates: Sequence | pd.DatetimeIndex,
    model: VasicekSpreadModel,
    observation_dates: Sequence | pd.DatetimeIndex | None,
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    daily = _dates(dates, "dates")
    if daily.empty:
        raise ValueError("dates must not be empty")
    if len(daily) > 1 and not (daily[1:] - daily[:-1] == pd.Timedelta(days=1)).all():
        raise ValueError("dates must be consecutive CALENDAR days")
    if model.initial_date > daily[0]:
        raise ValueError("Initial spread observation is later than the forecast start")

    if observation_dates is None:
        future = pd.bdate_range(
            model.initial_date + pd.Timedelta(days=1), daily[-1]
        )
    else:
        future = _dates(observation_dates, "observation_dates")
        if len(future) and (
            future[0] <= model.initial_date or future[-1] > daily[-1]
        ):
            raise ValueError(
                "observation_dates must be after initial_date and no later than end"
            )
    observed = pd.DatetimeIndex([model.initial_date]).append(future)
    return daily, observed


def simulate_ruonia_paths(
    dates: Sequence | pd.DatetimeIndex,
    key_rate_paths: np.ndarray,
    model: VasicekSpreadModel,
    *,
    method: str = "gaussian",
    observation_dates: Sequence | pd.DatetimeIndex | None = None,
    min_policy_events: int = 5,
    seed: int | None = 42,
) -> RUONIASimulation:
    """Simulate daily RUONIA and spread for ALL policy-rate paths.

    dates are contiguous calendar days, including the first forecast date.
    key_rate_paths shape = (len(dates), n_paths); rates are in percent.
    The optional observation_dates are EXACT model fixing observation dates,
    excluding the historical initial observation.

    On conditional bootstrap, the event innovation is sampled only for paths
    with a key-rate change since the preceding spread observation. A policy
    decision in the gap between last historical spread observation and the
    first key-rate-path date cannot be detected from future paths.
    """
    daily, observed = _observation_calendar(dates, model, observation_dates)
    key = _numeric_array(key_rate_paths, "key_rate_paths", ndim=2)
    if key.shape[0] != len(daily) or key.shape[1] < 1:
        raise ValueError("key_rate_paths must be (len(dates), n_paths>=1)")
    if method not in {"gaussian", "historical_bootstrap", "conditional_bootstrap"}:
        raise ValueError("Unknown RUONIA simulation method")
    if method == "conditional_bootstrap" and (
        min_policy_events < 1
        or model.innovations_policy_change.size < min_policy_events
    ):
        raise ValueError(
            "Too few historical policy-change residuals for conditional bootstrap"
        )

    n_paths = key.shape[1]
    obs_paths = np.empty((len(observed), n_paths), dtype=float)
    obs_paths[0] = model.initial_spread_decimal
    event_flags = np.zeros((len(observed) - 1, n_paths), dtype=bool)

    # A key-rate path changes on day i if key[i] != key[i-1].
    # Evaluate each path in (previous RUONIA observation, current observation].
    key_changed = np.zeros_like(key, dtype=bool)
    key_changed[1:] = np.abs(np.diff(key, axis=0)) > 1e-10

    rng = np.random.default_rng(seed)
    for i in range(1, len(observed)):
        previous, current = observed[i - 1], observed[i]
        left = daily.searchsorted(previous, side="right")
        right = daily.searchsorted(current, side="right")
        if right > left:
            event_flags[i - 1] = key_changed[left:right].any(axis=0)

        dt_years = (current - previous).days / 365.0
        mu, var = conditional_moments(
            model.a, model.b, model.sigma, obs_paths[i - 1], dt_years
        )
        if method == "gaussian":
            shocks = rng.standard_normal(n_paths)
        elif method == "historical_bootstrap":
            if model.innovations_all.size == 0:
                raise ValueError("No historical innovations")
            shocks = rng.choice(model.innovations_all, size=n_paths)
        else:
            flags = event_flags[i - 1]
            shocks = np.empty(n_paths, dtype=float)
            n_event = int(flags.sum())
            shocks[~flags] = rng.choice(
                model.innovations_normal, size=n_paths - n_event
            )
            if n_event:
                shocks[flags] = rng.choice(
                    model.innovations_policy_change, size=n_event
                )
        obs_paths[i] = mu + np.sqrt(var) * shocks

    daily_indices = observed.searchsorted(daily, side="right") - 1
    spread_pp = obs_paths[daily_indices] * 100.0
    return RUONIASimulation(
        dates=daily,
        key_rate_pct=key.copy(),
        spread_pp=spread_pp,
        ruonia_pct=key + spread_pp,
        observation_dates=observed,
        method=method,
        event_count_per_path=event_flags.sum(axis=0),
    )


__all__ = [
    "VasicekSpreadModel",
    "RUONIASimulation",
    "fit_ruonia_spread",
    "expected_spread_paths",
    "simulate_ruonia_paths",
]
