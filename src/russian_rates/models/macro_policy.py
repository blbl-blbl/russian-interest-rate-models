"""Stage 26. Physical key-rate scenarios with a single macro update.

All three-vectors follow policy_rate.DECISIONS (up, hold, down). Monetary
rates are percent. Inputs to the macro signal are first-release values
indexed by their publication dates, with an EXCLUSIVE information cutoff.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from .policy_rate import DECISIONS, PolicyRateModel, fit_policy_rate, simulate_policy_paths

_SIGNS = np.array([1., 0., -1.])
_FEATURES = ["cpi", "credit"]


def macro_changes(cpi: pd.Series, credit: pd.Series, cutoff) -> np.ndarray:
    """Clip each change over three months to +/-1 pp. Preserve missing releases."""
    stop = pd.Timestamp(cutoff)
    if pd.isna(stop):
        raise ValueError("Invalid cutoff")
    start = stop - pd.DateOffset(months=3)
    out = []
    for series in (cpi, credit):
        idx = series.index
        if not isinstance(idx, pd.DatetimeIndex) or idx.hasnans or not idx.is_monotonic_increasing or idx.has_duplicates:
            raise ValueError("Expected one observation per sorted publication date")
        left, right = idx.searchsorted([start, stop], side="left") - 1
        change = series.iloc[right] - series.iloc[left] if left >= 0 else np.nan
        if np.isinf(change):
            raise ValueError("Nonfinite signal")
        out.append(np.clip(change, -1., 1.))
    return np.asarray(out, dtype=float)


def _model(history):
    return fit_policy_rate(history, direction_model="Markov Full History",
                           size_model="Relative", alpha=.5, temperature=.70)


def calibration_sample(events: pd.DataFrame, cpi: pd.Series, credit: pd.Series,
                       *, monthly: bool = False) -> pd.DataFrame:
    """Historical one-step forecasts and their outcomes, indexed by decision date.

    Pass verified events. Each Markov fit strictly precedes the target.
    Set monthly=True to use only releases through the previous month.
    A sample may be cached. Only rows preceding a forecast may be scored for fit.
    """
    if not events.date.is_monotonic_increasing or events.date.duplicated().any():
        raise ValueError("Expected chronological decisions")
    rows = []
    for j, e in enumerate(events.itertuples(index=False)):
        if e.meeting_type != "regular" or e.date < pd.Timestamp("2021-10-01"):
            continue
        stop = e.date.to_period("M").start_time if monthly else e.date
        z = macro_changes(cpi, credit, stop)
        prior = _model(events.iloc[:j]).probabilities()
        rows.append([e.date, *prior, *z, int(np.sign(e.delta_pp))])
    return pd.DataFrame(rows, columns=["date", *DECISIONS, *_FEATURES, "direction"]).set_index("date")


def fit_slopes(sample: pd.DataFrame, cutoff) -> np.ndarray:
    """Separate ridge-penalized directional likelihoods from stages 23-24."""
    history = sample.loc[sample.index < pd.Timestamp(cutoff)]
    slopes = []
    for col in _FEATURES:
        window = history.dropna(subset=[col])
        if window.empty:
            slopes.append(0.)
            continue
        base = np.log(window[list(DECISIONS)].to_numpy(dtype=float))
        z = window[col].to_numpy(dtype=float)
        state = 1 - window.direction.to_numpy(dtype=int)

        def loss(b):
            logits = base + b * z[:, None] * _SIGNS
            return .5 * b**2 + np.sum(logsumexp(logits, axis=1) - logits[np.arange(len(z)), state])

        fit = minimize_scalar(loss, bounds=(-8., 8.), method="bounded")
        if not fit.success:
            raise RuntimeError(f"Failed to estimate {col} slope")
        slopes.append(fit.x)
    return np.asarray(slopes)


@dataclass(frozen=True)
class PolicyForecast:
    """Frozen relative-size chain. Only the first transition is tilted."""
    model: PolicyRateModel
    rate_pct: float
    tilt: float = 0.

    def __post_init__(self):
        if self.model.size_model != "Relative" or self.model.direction_model != "Markov Full History":
            raise ValueError("Expected Markov Full History with relative changes")
        if not np.isfinite(self.tilt) or not np.isfinite(self.rate_pct) or self.rate_pct <= 0:
            raise ValueError("Expected a finite tilt and a positive starting rate")

    def probabilities(self):
        return softmax(np.log(self.model.probabilities()) + self.tilt * _SIGNS)

    def distribution(self):
        moves, weights = self.model.distribution(self.rate_pct)
        return moves, softmax(np.log(weights) + self.tilt * np.sign(moves))

    def expected_rates(self, n_meetings: int) -> np.ndarray:
        """Exact expected levels, including the initial rate at index 0.

        Track E[rate * I(direction=j)] rather than multiplying two marginal
        means. This preserves dependence of the level on previous decisions.
        """
        if not isinstance(n_meetings, (int, np.integer)) or n_meetings < 0:
            raise ValueError("Expected a nonnegative meeting count")
        out = [self.rate_pct]
        if n_meetings:
            moves, _ = self.model.distribution(1.)
            multipliers = np.array([1. + moves[np.sign(moves) == s].mean() for s in _SIGNS])
            transition = self.model.transition_matrix().to_numpy()
            joint = self.rate_pct * self.probabilities() * multipliers
            for step in range(n_meetings):
                out.append(joint.sum())
                joint = (joint @ transition) * multipliers
        return np.asarray(out)

    def simulate(self, start_date, end_date, effective_dates, *, n_paths=10000, seed=2026):
        """Return days, base paths, and normalized macro scenario weights.

        Use the project's simulator unchanged. Stratify by the first move
        and allocate the exact macro probability to each stratum. Subsequent
        moves retain their conditional law. Use weights for ALL summaries.
        """
        dates = pd.DatetimeIndex(effective_dates).normalize()
        if dates.hasnans:
            raise ValueError("Missing effective date")
        daily, paths = simulate_policy_paths(
            self.model, start_date=start_date, end_date=end_date,
            effective_dates=dates, initial_rate_pct=self.rate_pct,
            n_paths=n_paths, seed=seed,
        )
        if dates.empty:
            return daily, paths, np.full(n_paths, 1. / n_paths)
        first = paths[daily.get_loc(dates[0])] - self.rate_pct
        state = 1 - np.sign(first).astype(int)
        counts = np.bincount(state, minlength=3)
        if not counts.all():
            raise ValueError("Missing first-move stratum. Increase n_paths")
        return daily, paths, (self.probabilities() / counts)[state]


def forecast_at(events, sample, cpi, credit, cutoff, rate_pct):
    """Fit strictly before cutoff. Supply the effective starting rate explicitly.

    The caller handles announced but not yet effective changes, if any.
    For monthly calibration pass the first day of the subsequent month.
    """
    stop = pd.Timestamp(cutoff)
    signals = macro_changes(cpi, credit, stop)
    if not np.isfinite(signals).all():
        raise ValueError("Current or comparison release unavailable")
    slopes = fit_slopes(sample, stop)
    history = events.loc[events.date < stop]
    return PolicyForecast(_model(history), rate_pct, float(slopes @ signals))
