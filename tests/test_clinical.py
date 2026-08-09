"""Tests for calibration and net benefit.

Every case is a way of being wrong that still produces a curve. Treating
censored patients as event-free, extrapolating past the follow-up, and binning
a skewed risk distribution into near-empty extremes all yield a plot that
looks like an answer.
"""

from __future__ import annotations

import numpy as np
import pytest

from prognostic import clinical as C


@pytest.fixture
def rng():
    return np.random.default_rng(11)


class TestObservedRate:
    def test_censored_patients_are_not_counted_as_event_free(self):
        """Naive counting and Kaplan-Meier have to visibly disagree.

        A hundred patients: 20 die at month 10, 60 leave the study at month 12,
        the remaining 20 all die by month 30. Counting censored patients as
        survivors gives 40/100. Kaplan-Meier knows nothing about the 60 after
        month 12 and estimates that essentially everyone still being followed
        died, which is the honest reading.
        """
        time = np.concatenate([np.full(20, 10.0), np.full(60, 12.0), np.full(20, 30.0)])
        event = np.concatenate([np.ones(20), np.zeros(60), np.ones(20)]).astype(int)

        rate, _, _ = C.observed_event_rate(time, event, horizon=30.0)
        naive = float((event & (time <= 30.0)).mean())

        assert naive == pytest.approx(0.40)
        assert rate == pytest.approx(1.0)
        assert rate > naive + 0.5

    def test_beyond_the_follow_up_returns_nan_rather_than_a_number(self):
        time = np.array([5.0, 8.0, 12.0])
        event = np.array([1, 0, 1])
        rate, _, _ = C.observed_event_rate(time, event, horizon=60.0)
        assert np.isnan(rate)

    def test_empty_group_is_nan(self):
        rate, _, _ = C.observed_event_rate(
            np.array([]), np.array([]), horizon=10.0
        )
        assert np.isnan(rate)

    def test_interval_brackets_the_estimate(self, rng):
        n = 200
        time = rng.uniform(1, 100, n)
        event = (rng.random(n) < 0.5).astype(int)
        rate, low, high = C.observed_event_rate(time, event, horizon=50.0)
        assert low <= rate <= high


class TestCalibrationBins:
    def test_bins_hold_equal_numbers_not_equal_widths(self, rng):
        """A skewed risk distribution must not leave the tail bins nearly empty."""
        n = 500
        predicted = rng.beta(1.2, 8.0, n)  # heavily skewed towards zero
        time = rng.uniform(1, 100, n)
        event = (rng.random(n) < 0.5).astype(int)
        frame = C.calibration_bins(predicted, time, event, horizon=50.0, n_bins=5)
        counts = frame["n"].to_numpy()
        assert counts.min() >= 0.8 * counts.max()

    def test_predicted_increases_across_bins(self, rng):
        n = 400
        predicted = rng.random(n)
        time = rng.uniform(1, 100, n)
        event = (rng.random(n) < 0.6).astype(int)
        frame = C.calibration_bins(predicted, time, event, horizon=50.0, n_bins=4)
        assert list(frame["predicted_mean"]) == sorted(frame["predicted_mean"])

    def test_a_constant_prediction_cannot_be_binned(self, rng):
        n = 100
        with pytest.raises(ValueError, match="too concentrated"):
            C.calibration_bins(
                np.full(n, 0.3), rng.uniform(1, 50, n),
                np.ones(n, dtype=int), horizon=20.0, n_bins=5,
            )

    def test_too_few_bins_is_an_error(self, rng):
        n = 50
        with pytest.raises(ValueError, match="at least 2"):
            C.calibration_bins(
                rng.random(n), rng.uniform(1, 50, n),
                np.ones(n, dtype=int), horizon=20.0, n_bins=1,
            )


class TestNetBenefit:
    def test_treat_all_is_exactly_zero_at_the_event_rate(self, rng):
        """A known identity: treating everyone is worthless at threshold = prevalence.

        If this drifts, the odds term is wrong, and every net benefit curve
        drawn from it would still look plausible.
        """
        n = 400
        time = rng.uniform(20, 100, n)
        event = (rng.random(n) < 0.4).astype(int)
        rate, _, _ = C.observed_event_rate(time, event, horizon=50.0)

        frame = C.net_benefit(
            rng.random(n), time, event, horizon=50.0, thresholds=np.array([rate])
        )
        assert frame["treat_all"].iloc[0] == pytest.approx(0.0, abs=1e-9)

    def test_treat_none_is_the_zero_line(self, rng):
        n = 100
        frame = C.net_benefit(
            rng.random(n), rng.uniform(20, 100, n),
            (rng.random(n) < 0.5).astype(int),
            horizon=50.0, thresholds=np.linspace(0.05, 0.5, 5),
        )
        assert (frame["treat_none"] == 0.0).all()

    def test_flagged_share_falls_as_the_threshold_rises(self, rng):
        n = 300
        frame = C.net_benefit(
            rng.random(n), rng.uniform(20, 100, n),
            (rng.random(n) < 0.5).astype(int),
            horizon=50.0, thresholds=np.linspace(0.1, 0.9, 9),
        )
        shares = frame["flagged_share"].to_numpy()
        assert (np.diff(shares) <= 0).all()

    def test_a_perfect_model_beats_treating_everyone(self, rng):
        """Risk that matches who actually dies must not lose to treat-all."""
        n = 300
        # The horizon has to sit inside the flagged group's follow-up, or its
        # Kaplan-Meier estimate is undefined and the comparison is vacuous.
        horizon = 30.0
        dies = rng.random(n) < 0.4
        time = np.where(dies, rng.uniform(5, 40, n), rng.uniform(60, 120, n))
        event = dies.astype(int)
        predicted = np.where(dies, 0.95, 0.05)

        frame = C.net_benefit(
            predicted, time, event, horizon=horizon,
            thresholds=np.array([0.2, 0.3, 0.4]),
        )
        assert (frame["net_benefit"] >= frame["treat_all"] - 1e-9).all()


class TestUsableHorizon:
    def test_picks_a_horizon_the_follow_up_supports(self):
        time = np.concatenate([np.full(80, 10.0), np.full(20, 100.0)])
        event = np.zeros(100, dtype=int)
        horizon = C.usable_horizon(time, event, min_at_risk=0.2)
        assert horizon == pytest.approx(96.0)

    def test_refuses_when_nothing_is_followed_long_enough(self):
        time = np.full(50, 2.0)
        event = np.zeros(50, dtype=int)
        with pytest.raises(ValueError, match="no horizon"):
            C.usable_horizon(time, event, min_at_risk=0.9)
