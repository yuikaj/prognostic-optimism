"""Calibration and net benefit: the two things a C-index does not tell you.

Discrimination answers "does the model rank patients correctly". Neither
clinical question follows from it.

*Calibration* asks whether the predicted probabilities are true. A model can
rank perfectly and still tell every patient a number that is twice the real
risk, which makes it unusable for a decision even though its C-index is
excellent. Most papers report discrimination and omit this.

*Net benefit* asks whether acting on the model beats the two things a clinic
can already do for free: treat everyone, or treat nobody. A model can be
well calibrated, discriminate above chance, and still lose to "treat
everyone" across the whole range of thresholds anybody would use.

Both are estimated against Kaplan-Meier rather than against raw event counts,
because censored patients are not non-events. Counting them as such is the
single most common way a survival model is made to look calibrated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter


def observed_event_rate(
    time: np.ndarray, event: np.ndarray, horizon: float
) -> tuple[float, float, float]:
    """Kaplan-Meier estimate of the event rate by `horizon`, with an interval.

    Returns (rate, ci_low, ci_high). A group with nobody still at risk at the
    horizon returns NaN rather than an extrapolated number.
    """
    if len(time) == 0:
        return float("nan"), float("nan"), float("nan")
    fitter = KaplanMeierFitter().fit(time, event)
    if horizon > time.max():
        return float("nan"), float("nan"), float("nan")

    survival = float(fitter.predict(horizon))
    interval = fitter.confidence_interval_survival_function_
    position = interval.index.searchsorted(horizon, side="right") - 1
    position = max(position, 0)
    low, high = interval.iloc[position].to_numpy()
    return 1.0 - survival, 1.0 - high, 1.0 - low


def calibration_bins(
    predicted: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    horizon: float,
    n_bins: int = 5,
) -> pd.DataFrame:
    """Predicted against observed risk, in bins of predicted risk.

    Bins are quantiles of the predicted risk rather than equal-width bins, so
    every bin holds the same number of patients. Equal-width bins on a skewed
    risk distribution leave the extreme bins with a handful of patients and an
    observed rate that is mostly noise.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be at least 2, got {n_bins}")
    predicted = np.asarray(predicted, dtype=float)

    edges = np.quantile(predicted, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    if len(np.unique(edges)) < n_bins + 1:
        raise ValueError(
            "predicted risks are too concentrated to split into "
            f"{n_bins} distinct bins"
        )
    which = np.digitize(predicted, edges[1:-1], right=False)

    rows = []
    for b in range(n_bins):
        mask = which == b
        rate, low, high = observed_event_rate(time[mask], event[mask], horizon)
        rows.append(
            {
                "bin": b,
                "n": int(mask.sum()),
                "n_events": int(event[mask].sum()),
                "predicted_mean": float(predicted[mask].mean()) if mask.any() else np.nan,
                "observed": rate,
                "observed_low": low,
                "observed_high": high,
            }
        )
    return pd.DataFrame(rows)


def net_benefit(
    predicted: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    horizon: float,
    thresholds: np.ndarray,
) -> pd.DataFrame:
    """Net benefit of acting on the model, against treating everyone.

    At threshold p, a patient is flagged when their predicted risk reaches p.
    Net benefit trades the true positives against the false positives at the
    exchange rate the threshold itself implies, p / (1 - p):

        NB = P(flagged) * [ observed_rate(flagged) - (1 - observed_rate(flagged)) * p/(1-p) ]

    `observed_rate` is Kaplan-Meier within the flagged group, so censored
    patients are not silently counted as event-free.

    Two references come back with it. Treating everyone is the same formula
    with every patient flagged; treating nobody is zero by construction. A
    model only earns its place by beating both over a threshold range someone
    would actually use.
    """
    predicted = np.asarray(predicted, dtype=float)
    all_rate, _, _ = observed_event_rate(time, event, horizon)

    rows = []
    for p in thresholds:
        odds = p / (1.0 - p)
        flagged = predicted >= p
        share = float(flagged.mean())

        if share == 0:
            model_nb = 0.0
        else:
            rate, _, _ = observed_event_rate(time[flagged], event[flagged], horizon)
            model_nb = (
                np.nan
                if np.isnan(rate)
                else share * (rate - (1.0 - rate) * odds)
            )

        treat_all = (
            np.nan
            if np.isnan(all_rate)
            else all_rate - (1.0 - all_rate) * odds
        )
        rows.append(
            {
                "threshold": float(p),
                "flagged_share": share,
                "net_benefit": float(model_nb),
                "treat_all": float(treat_all),
                "treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)


def usable_horizon(time: np.ndarray, event: np.ndarray, min_at_risk: float = 0.2):
    """The latest horizon at which enough of the cohort is still being followed.

    Calibration at five years means nothing in a cohort whose median follow-up
    is two, and the Kaplan-Meier estimate will happily return a number anyway.
    This returns the largest whole month at which at least `min_at_risk` of the
    cohort remains at risk, so the horizon is chosen by the follow-up rather
    than by convention.
    """
    time = np.asarray(time, dtype=float)
    candidates = np.arange(6.0, float(time.max()) + 1.0, 6.0)
    at_risk = [(t, float((time >= t).mean())) for t in candidates]
    usable = [t for t, share in at_risk if share >= min_at_risk]
    if not usable:
        raise ValueError("no horizon retains enough patients at risk")
    return float(max(usable))
