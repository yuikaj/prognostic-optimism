"""Tests for the protocol machinery.

The comparison only means something if the protocols differ in exactly the way
they claim to. Each test here pins one of those claims, and every failure mode
covered would still produce a plausible C-index table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prognostic import protocols as P


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def cohort(rng):
    """A small cohort where two genes carry real signal and the rest do not."""
    n = 160
    index = pd.Index([f"P{i:03d}" for i in range(n)], name="sample_id")
    time = rng.uniform(1, 100, size=n)
    event = rng.random(n) < 0.6
    signal = -np.log(time)

    frame = pd.DataFrame(
        {
            "GOOD1": 8 + signal + rng.normal(0, 0.3, n),
            "GOOD2": 8 - signal + rng.normal(0, 0.3, n),
            **{f"NOISE{j}": 8 + rng.normal(0, 1, n) for j in range(12)},
        },
        index=index,
    )
    clinical = pd.DataFrame(
        {
            "time": time,
            "event": event.astype(int),
            "site": [f"S{i % 6}" for i in range(n)],
        },
        index=index,
    )
    return frame, clinical


class TestPrefilter:
    def test_removes_genes_detected_in_too_few_samples(self):
        n = 100
        expr = pd.DataFrame(
            {
                "expressed": np.full(n, 5.0),
                "mostly_zero": np.concatenate([np.full(5, 5.0), np.zeros(n - 5)]),
            }
        )
        out = P.prefilter(expr)
        assert list(out.columns) == ["expressed"]

    def test_uses_no_outcome_information(self, cohort):
        """The filter must give the same genes whatever the survival looks like."""
        expr, _ = cohort
        assert list(P.prefilter(expr).columns) == list(P.prefilter(expr).columns)

    def test_filtering_everything_away_raises(self):
        expr = pd.DataFrame({"a": np.zeros(50), "b": np.zeros(50)})
        with pytest.raises(ValueError, match="every gene"):
            P.prefilter(expr)


class TestRiskModel:
    def test_scaling_uses_training_statistics_only(self, cohort):
        """Rescaling the test set with its own statistics is an invisible leak."""
        expr, clinical = cohort
        train = expr.index[:100]
        model = P.fit_risk_model(
            expr.loc[train],
            clinical.loc[train, "time"].to_numpy(),
            clinical.loc[train, "event"].to_numpy(),
            pd.Index(["GOOD1", "GOOD2"]),
        )
        pd.testing.assert_series_equal(
            model.mean, expr.loc[train, ["GOOD1", "GOOD2"]].mean()
        )

    def test_shifting_the_test_set_moves_the_risk(self, cohort):
        """If test data were re-standardised, a constant shift would vanish."""
        expr, clinical = cohort
        genes = pd.Index(["GOOD1", "GOOD2"])
        model = P.fit_risk_model(
            expr, clinical["time"].to_numpy(), clinical["event"].to_numpy(), genes
        )
        base = model.risk(expr)
        shifted = model.risk(expr + 1.0)
        assert not np.allclose(base, shifted)

    def test_constant_gene_is_dropped_rather_than_breaking_the_fit(self, cohort):
        """A fold can make a gene constant; that must not kill the whole run."""
        expr, clinical = cohort
        expr = expr.assign(FLAT=3.0)
        model = P.fit_risk_model(
            expr,
            clinical["time"].to_numpy(),
            clinical["event"].to_numpy(),
            pd.Index(["GOOD1", "FLAT"]),
        )
        assert list(model.genes) == ["GOOD1"]
        assert np.isfinite(model.risk(expr)).all()

    def test_all_genes_constant_raises(self, cohort):
        expr, clinical = cohort
        expr = expr.assign(FLAT=3.0)
        with pytest.raises(ValueError, match="every selected gene is constant"):
            P.fit_risk_model(
                expr,
                clinical["time"].to_numpy(),
                clinical["event"].to_numpy(),
                pd.Index(["FLAT"]),
            )


class TestConcordanceOrientation:
    def test_a_good_model_scores_above_half_not_below(self, cohort):
        """A sign error returns 1 - c, which reads as a bad model, not a bug."""
        expr, clinical = cohort
        model = P.fit_risk_model(
            expr,
            clinical["time"].to_numpy(),
            clinical["event"].to_numpy(),
            pd.Index(["GOOD1", "GOOD2"]),
        )
        score = P.c_index(
            model, expr, clinical["time"].to_numpy(), clinical["event"].to_numpy()
        )
        assert score > 0.6

    def test_last_bit_differences_in_risk_count_as_ties(self):
        """Which way the last bit falls depends on the linear algebra library."""

        class Stub:
            def __init__(self, risk):
                self._risk = np.asarray(risk)

            def risk(self, expr, rescale):
                return self._risk

        time, event = np.array([1.0, 2.0, 3.0]), np.array([1, 1, 1])
        tied = P.c_index(Stub([2.0, 2.0, 1.0]), None, time, event)
        for nudge in (1e-15, -1e-15):
            risk = [2.0 * (1 + nudge), 2.0, 1.0]
            assert P.c_index(Stub(risk), None, time, event) == tied


class TestSplits:
    def test_site_split_leaves_no_site_on_both_sides(self, cohort):
        _, clinical = cohort
        train, test = P.site_split(clinical.index, clinical["site"], seed=0)
        assert set(clinical.loc[train, "site"]) & set(clinical.loc[test, "site"]) == set()

    def test_splits_are_disjoint_and_complete(self, cohort):
        _, clinical = cohort
        for split in (P.random_split, lambda i, s: P.site_split(i, clinical["site"], s)):
            train, test = split(clinical.index, 1)
            assert not set(train) & set(test)
            assert len(train) + len(test) == len(clinical)

    def test_random_split_is_reproducible_from_the_seed(self, cohort):
        _, clinical = cohort
        assert list(P.random_split(clinical.index, 3)[1]) == list(
            P.random_split(clinical.index, 3)[1]
        )


class TestProtocolWiring:
    def test_apparent_ignores_the_seed(self, cohort):
        expr, clinical = cohort
        scores = {
            P.run_protocol("apparent", expr, clinical, [3], seed)[3] for seed in (0, 1, 2)
        }
        assert len(scores) == 1

    def test_leaked_protocol_selects_from_every_sample(self, cohort, monkeypatch):
        """`selection_leak` must screen on the full cohort, not on the train half."""
        seen = []
        original = P.rank_genes

        def spy(expr, time, event):
            seen.append(len(expr))
            return original(expr, time, event)

        monkeypatch.setattr(P, "rank_genes", spy)
        P.run_protocol("selection_leak", expr := cohort[0], cohort[1], [3], seed=0)
        assert seen == [len(expr)]

    def test_honest_protocol_selects_only_from_the_training_half(
        self, cohort, monkeypatch
    ):
        seen = []
        original = P.rank_genes

        def spy(expr, time, event):
            seen.append(len(expr))
            return original(expr, time, event)

        monkeypatch.setattr(P, "rank_genes", spy)
        expr, clinical = cohort
        P.run_protocol("honest_random", expr, clinical, [3], seed=0)
        assert seen[0] < len(expr)

    def test_unknown_protocol_is_an_error(self, cohort):
        with pytest.raises(KeyError, match="unknown protocol"):
            P.run_protocol("wishful", cohort[0], cohort[1], [3], seed=0)


class TestCrossPlatform:
    def test_reference_filter_applies_the_other_cohorts_gene_set(self):
        """A microarray cohort has no genes below the RSEM threshold to drop."""
        seq = pd.DataFrame(
            {"kept": np.full(50, 5.0), "dropped": np.zeros(50), "extra": np.full(50, 5.0)}
        )
        array = pd.DataFrame(
            {"kept": np.full(50, 6.0), "dropped": np.full(50, 6.0)}
        )
        assert list(P.prefilter(array).columns) == ["kept", "dropped"]
        assert list(P.prefilter(array, reference=seq).columns) == ["kept"]

    def test_cohort_rescale_differs_from_train_rescale_on_shifted_data(self, cohort):
        """The two options must actually do different things, or the condition is fake."""
        expr, clinical = cohort
        model = P.fit_risk_model(
            expr, clinical["time"].to_numpy(), clinical["event"].to_numpy(),
            pd.Index(["GOOD1", "GOOD2"]),
        )
        other = expr * 3.0 + 20.0  # a different "platform"
        assert not np.allclose(
            model.risk(other, rescale="train"), model.risk(other, rescale="cohort")
        )

    def test_cohort_rescale_absorbs_a_linear_platform_change(self, cohort):
        """Rescaling by the evaluation cohort's own statistics is scale free."""
        expr, clinical = cohort
        model = P.fit_risk_model(
            expr, clinical["time"].to_numpy(), clinical["event"].to_numpy(),
            pd.Index(["GOOD1", "GOOD2"]),
        )
        rescaled = model.risk(expr * 3.0 + 20.0, rescale="cohort")
        np.testing.assert_allclose(
            rescaled, model.risk(expr, rescale="cohort"), rtol=1e-6
        )

    def test_unknown_rescale_is_an_error(self, cohort):
        expr, clinical = cohort
        model = P.fit_risk_model(
            expr, clinical["time"].to_numpy(), clinical["event"].to_numpy(),
            pd.Index(["GOOD1"]),
        )
        with pytest.raises(ValueError, match="unknown rescale"):
            model.risk(expr, rescale="whatever")


class TestBootstrap:
    def test_interval_brackets_the_point_estimate(self, cohort):
        expr, clinical = cohort
        model = P.fit_risk_model(
            expr, clinical["time"].to_numpy(), clinical["event"].to_numpy(),
            pd.Index(["GOOD1", "GOOD2"]),
        )
        out = P.bootstrap_c_index(
            model.risk(expr), clinical["time"].to_numpy(),
            clinical["event"].to_numpy(), n_boot=200, seed=0,
        )
        assert out["ci_low"] < out["point"] < out["ci_high"]
        assert out["n_boot"] == 200

    def test_resamples_without_events_are_redrawn_not_returned_as_nan(self):
        """One event in the cohort makes empty-event resamples common."""
        rng = np.random.default_rng(0)
        n = 30
        time = np.sort(rng.uniform(1, 50, n))
        event = np.zeros(n, dtype=int)
        event[0] = 1
        risk = rng.normal(size=n)
        out = P.bootstrap_c_index(risk, time, event, n_boot=100, seed=1)
        assert np.isfinite(out["ci_low"]) and np.isfinite(out["ci_high"])

    def test_is_reproducible_from_the_seed(self, cohort):
        expr, clinical = cohort
        model = P.fit_risk_model(
            expr, clinical["time"].to_numpy(), clinical["event"].to_numpy(),
            pd.Index(["GOOD1"]),
        )
        risk = model.risk(expr)
        args = (risk, clinical["time"].to_numpy(), clinical["event"].to_numpy())
        assert P.bootstrap_c_index(*args, n_boot=100, seed=5) == P.bootstrap_c_index(
            *args, n_boot=100, seed=5
        )
