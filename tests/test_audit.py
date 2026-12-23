"""Tests for the self-filling checklist.

The failure that matters is a checklist that is too easy to pass, because
that is the failure the original guideline already has. The first test is the
one the whole module exists for: an analysis that measured nothing must not
come back clean.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import fields
from pathlib import Path

import pytest

from prognostic.audit import (
    FLAG,
    PASS,
    UNKNOWN,
    Evidence,
    audit,
    render_markdown,
    summarise,
)

ROOT = Path(__file__).resolve().parent.parent


def clean() -> Evidence:
    """Evidence from an analysis that did everything right."""
    return Evidence(
        n_samples=5000,
        n_events=2000,
        n_excluded=12,
        exclusion_reason="no survival time",
        evaluation_median_followup_months=90.0,
        n_candidates_screened=20,
        n_predictors_in_model=10,
        optimism_from_selection=0.004,
        honest_c_index=0.78,
        honest_ci=(0.75, 0.81),
        fraction_random_matching=0.01,
        reporting_horizon_months=60.0,
        supportable_horizon_months=90.0,
        max_calibration_error=0.03,
        thresholds_beating_both=9,
        thresholds_evaluated=14,
        development_event_rate=0.40,
        external_event_rate=0.44,
        gain_over_free_predictors=0.03,
        gain_over_free_predictors_interval=(0.01, 0.05),
        gain_measured_in="a test cohort",
    )


class TestEmptyEvidence:
    def test_measuring_nothing_passes_nothing(self):
        """The point of the module: silence is not a tick."""
        checks = audit(Evidence())
        assert {c.verdict for c in checks} == {UNKNOWN}

    def test_every_field_is_load_bearing(self):
        """A field nobody reads is a field that quietly does nothing.

        Stated as removal rather than presence, because several rules
        legitimately need two fields together and neither alone would decide
        anything. Taking any one away must cost a verdict.
        """
        assert summarise(audit(Evidence()))["n_not_assessable"] == len(
            audit(Evidence())
        )
        for f in fields(Evidence):
            if f.name in ("exclusion_reason", "gain_measured_in"):
                continue  # carried into the note, not into a verdict
            probe = clean()
            setattr(probe, f.name, None)
            assert summarise(audit(probe))["n_not_assessable"] >= 1, (
                f"{f.name} is declared but no check depends on it"
            )


class TestCleanAnalysis:
    def test_a_good_analysis_passes_everything(self):
        checks = audit(clean())
        assert [c.item for c in checks if c.verdict != PASS] == []


class TestRules:
    @pytest.mark.parametrize(
        "events,predictors,expected",
        [(100, 10, PASS), (100, 11, FLAG), (99, 10, FLAG)],
    )
    def test_events_per_predictor_boundary(self, events, predictors, expected):
        e = clean()
        e.n_events, e.n_predictors_in_model = events, predictors
        verdict = {c.item: c.verdict for c in audit(e)}["S1"]
        assert verdict == expected

    def test_candidates_not_just_survivors_are_counted(self):
        """Ten predictors chosen from twenty thousand is not ten predictors."""
        e = clean()
        e.n_candidates_screened = 20_000
        verdicts = {c.item: c.verdict for c in audit(e)}
        assert verdicts["S1"] == PASS
        assert verdicts["S2"] == FLAG

    def test_selection_leak_is_measured_not_declared(self):
        e = clean()
        e.optimism_from_selection = 0.15
        by_item = {c.item: c for c in audit(e)}
        assert by_item["A1"].verdict == FLAG
        assert "+0.150" in by_item["A1"].value

    def test_a_wide_interval_is_flagged_even_at_a_high_c_index(self):
        e = clean()
        e.honest_c_index, e.honest_ci = 0.82, (0.70, 0.94)
        assert {c.item: c.verdict for c in audit(e)}["A2"] == FLAG

    def test_matching_the_null_is_flagged(self):
        e = clean()
        e.fraction_random_matching = 0.46
        assert {c.item: c.verdict for c in audit(e)}["A3"] == FLAG

    def test_horizon_past_the_follow_up_is_flagged(self):
        e = clean()
        e.reporting_horizon_months = 120.0
        assert {c.item: c.verdict for c in audit(e)}["R1"] == FLAG

    def test_miscalibration_is_flagged_independently_of_discrimination(self):
        """The whole reason calibration is a separate item."""
        e = clean()
        e.honest_c_index, e.max_calibration_error = 0.85, 0.27
        verdicts = {c.item: c.verdict for c in audit(e)}
        assert verdicts["A2"] == PASS
        assert verdicts["R2"] == FLAG

    def test_no_useful_threshold_is_flagged(self):
        e = clean()
        e.thresholds_beating_both = 0
        assert {c.item: c.verdict for c in audit(e)}["U1"] == FLAG

    def test_incomparable_censoring_is_flagged(self):
        e = clean()
        e.development_event_rate, e.external_event_rate = 0.14, 0.58
        assert {c.item: c.verdict for c in audit(e)}["E1"] == FLAG

    def test_an_unmeasured_baseline_is_not_a_pass(self):
        e = clean()
        e.gain_over_free_predictors_interval = None
        assert {c.item: c.verdict for c in audit(e)}["U2"] == UNKNOWN

    @pytest.mark.parametrize(
        "interval,expected",
        [
            ((0.01, 0.05), PASS),
            ((0.0, 0.05), FLAG),
            ((-0.01, 0.05), FLAG),
            ((-0.05, -0.01), FLAG),
        ],
        ids=["better", "touches zero", "spans zero", "reliably worse"],
    )
    def test_only_a_gain_clear_of_zero_beats_the_free_predictors(
        self, interval, expected
    ):
        """A reliably worse model also excludes zero, and must not pass."""
        e = clean()
        e.gain_over_free_predictors = sum(interval) / 2
        e.gain_over_free_predictors_interval = interval
        assert {c.item: c.verdict for c in audit(e)}["U2"] == expected


class TestProjectEvidence:
    """The committed audit describes one model, from the committed reports."""

    @pytest.fixture(scope="class")
    def script(self):
        spec = importlib.util.spec_from_file_location(
            "audit_script", ROOT / "scripts" / "05_audit.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @pytest.fixture(scope="class")
    def by_item(self, script):
        return {c.item: c for c in audit(script.build_evidence())}

    def test_u2_uses_the_development_cohort_everywhere(self, by_item):
        baseline = json.loads(
            (ROOT / "reports" / "06_clinical_baseline.json").read_text()
        )
        gain = baseline["cohorts"]["tcga"]["contrasts"]["combined_minus_clinical"]
        value = f"{gain['mean']:+.3f} [{gain['p2.5']:+.3f}, {gain['p97.5']:+.3f}]"
        assert value in by_item["U2"].value
        assert "TCGA" in by_item["U2"].detail
        for doc in ("README.md", "AUDIT.md"):
            row = next(
                line for line in (ROOT / doc).read_text().splitlines()
                if line.startswith("| U2 |")
            )
            assert value in row, doc

    def test_the_horizon_is_checked_against_the_training_cohort_too(
        self, script, by_item
    ):
        utility = json.loads(
            (ROOT / "reports" / "04_clinical_utility.json").read_text()
        )
        assert by_item["R1"].verdict == PASS
        e = script.build_evidence()
        assert e.supportable_horizon_months == utility["tcga_max_supportable_months"]
        e.reporting_horizon_months = 120.0
        assert {c.item: c.verdict for c in audit(e)}["R1"] == FLAG

    def test_the_committed_audit_is_current(self, script, by_item):
        committed = json.loads((ROOT / "reports" / "05_audit.json").read_text())
        assert committed["checks"] == [c.as_dict() for c in by_item.values()]


class TestReport:
    def test_summary_counts_add_up(self):
        checks = audit(Evidence(n_events=100, n_predictors_in_model=200))
        s = summarise(checks)
        assert s["n_pass"] + s["n_flag"] + s["n_not_assessable"] == s["n_items"]
        assert "S1" in s["flagged"]

    def test_markdown_carries_the_measured_numbers_not_just_verdicts(self):
        e = clean()
        e.optimism_from_selection = 0.153
        text = render_markdown(audit(e), "T")
        assert "+0.153" in text
        assert "FLAG" in text
