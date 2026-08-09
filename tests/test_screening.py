"""Tests for the vectorised Cox screen.

The screen replaces a per-gene Cox fit with a closed-form statistic, so the
question these tests answer is whether it computes the thing it claims to.
The anchor is an exact identity: for a binary covariate and distinct event
times, the Cox score test is the log-rank test, which lifelines implements
independently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lifelines.statistics import logrank_test

from prognostic.screening import cox_score_z, top_genes


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def make_survival(rng, n=200):
    """Distinct times, so Breslow ties handling cannot blur the comparison."""
    time = np.sort(rng.uniform(1, 100, size=n) + np.arange(n) * 1e-6)
    event = rng.random(n) < 0.5
    event[0] = True
    return time, event


class TestAgainstLogrank:
    def test_binary_covariate_reproduces_the_logrank_statistic(self, rng):
        time, event = make_survival(rng)
        x = (rng.random(len(time)) < 0.5).astype(float)

        z = cox_score_z(x[:, None], time, event)[0]
        result = logrank_test(
            time[x == 1], time[x == 0], event[x == 1], event[x == 0]
        )
        assert z**2 == pytest.approx(result.test_statistic, rel=0.02)

    def test_sign_follows_the_direction_of_hazard(self, rng):
        """Positive z must mean high expression dies sooner, not later."""
        time, event = make_survival(rng, n=300)
        # Highest values assigned to the earliest times.
        x = np.linspace(1.0, 0.0, len(time))
        z = cox_score_z(x[:, None], time, event)[0]
        assert z > 2


class TestAgreementWithFittedCox:
    def test_ranking_matches_a_fitted_cox_model(self, rng):
        """The score and Wald statistics differ numerically but must agree on order."""
        from lifelines import CoxPHFitter

        time, event = make_survival(rng, n=250)
        X = rng.normal(size=(len(time), 12))
        # Give a few columns real signal so the ranking has something to sort.
        X[:, :4] += np.linspace(2.0, 0.0, len(time))[:, None] * np.array([1, 2, 3, 4])

        z = cox_score_z(X, time, event)

        wald = []
        for j in range(X.shape[1]):
            frame = pd.DataFrame({"x": X[:, j], "T": time, "E": event.astype(int)})
            fitter = CoxPHFitter().fit(frame, "T", "E")
            wald.append(fitter.summary.loc["x", "z"])

        corr = pd.Series(z).corr(pd.Series(wald), method="spearman")
        assert corr > 0.95


class TestNumerics:
    def test_constant_gene_scores_zero_not_nan(self, rng):
        time, event = make_survival(rng)
        X = np.column_stack([np.ones(len(time)), rng.normal(size=len(time))])
        z = cox_score_z(X, time, event)
        assert z[0] == 0.0
        assert np.isfinite(z).all()

    def test_result_is_invariant_to_row_order(self, rng):
        """Sorting happens inside; a shuffled cohort must give the same answer."""
        time, event = make_survival(rng)
        X = rng.normal(size=(len(time), 6))
        first = cox_score_z(X, time, event)

        perm = rng.permutation(len(time))
        second = cox_score_z(X[perm], time[perm], event[perm])
        np.testing.assert_allclose(first, second, rtol=1e-10, atol=1e-10)

    def test_scaling_a_gene_leaves_the_statistic_alone(self, rng):
        """z is scale free, so a gene cannot win the screen by having big units."""
        time, event = make_survival(rng)
        x = rng.normal(size=len(time))
        plain = cox_score_z(x[:, None], time, event)[0]
        scaled = cox_score_z((x * 1000.0)[:, None], time, event)[0]
        assert plain == pytest.approx(scaled, rel=1e-8)

    def test_no_events_refuses_rather_than_returning_zeros(self, rng):
        time, _ = make_survival(rng)
        with pytest.raises(ValueError, match="no events"):
            cox_score_z(np.ones((len(time), 2)), time, np.zeros(len(time)))

    def test_mismatched_lengths_are_caught(self, rng):
        time, event = make_survival(rng, n=50)
        with pytest.raises(ValueError, match="disagree"):
            cox_score_z(np.ones((49, 3)), time, event)


class TestTopGenes:
    def test_selects_by_absolute_z_so_protective_genes_compete(self, rng):
        time, event = make_survival(rng, n=300)
        trend = np.linspace(2.0, 0.0, len(time))
        frame = pd.DataFrame(
            {
                "harmful": trend + rng.normal(0, 0.1, len(time)),
                "protective": -trend + rng.normal(0, 0.1, len(time)),
                "noise": rng.normal(size=len(time)),
            }
        )
        chosen = top_genes(frame, time, event, n_genes=2)
        assert set(chosen) == {"harmful", "protective"}

    def test_ties_break_on_name_not_column_order(self, rng):
        """Identical columns must yield the same pick whichever order they arrive in."""
        time, event = make_survival(rng)
        x = rng.normal(size=len(time))
        left = pd.DataFrame({"AAA": x, "ZZZ": x})
        right = pd.DataFrame({"ZZZ": x, "AAA": x})
        assert list(top_genes(left, time, event, 1)) == ["AAA"]
        assert list(top_genes(right, time, event, 1)) == ["AAA"]

    def test_asking_for_more_genes_than_exist_is_an_error(self, rng):
        time, event = make_survival(rng)
        frame = pd.DataFrame({"a": rng.normal(size=len(time))})
        with pytest.raises(ValueError, match="asked for"):
            top_genes(frame, time, event, n_genes=5)
