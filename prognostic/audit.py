"""A reporting checklist that fills itself in.

TRIPOD is a reporting guideline: the authors of a prediction model tick the
items to say they reported each one. It works, for what it is. What it cannot
do is notice that an item was reported *and wrong*, and this project exists
because that is the common case. A study can state its sample size, name its
validation scheme, and report a held-out C-index, tick every box, and still
publish a number inflated by 0.15 because the genes were chosen before the
split.

So the items here are not questions to answer. They are quantities to compute,
each with a rule that turns the number into a verdict. Supply the evidence,
get a filled report and a list of what failed.

Three verdicts, and the third one matters most:

    pass            the number clears the rule
    flag            it does not, and the number says by how much
    not assessable  the evidence needed was not supplied

An unsupplied item is never a pass. A checklist that silently treats "we did
not measure this" as "this is fine" is worse than no checklist, because it
launders the omission into a tick. This one names the gap instead, and it
would flag the project that wrote it if a measurement were missing here.

The mapping is to TRIPOD's reporting *topics*, not a claim of item-by-item
conformance with the numbered statement. Read the guideline itself for that:
Collins et al., Ann Intern Med 2015, and TRIPOD+AI, BMJ 2024.

The machinery -- declare the evidence an item needs, compute a verdict only
when all of it is there, refuse to guess otherwise -- moved to ``notproven``,
where it sits alongside the same rule applied to confidence intervals: an
interval that could not be estimated is reported as such rather than as a null
result. What stays here is what is specific to prognostic modelling: the items,
their thresholds, and why each threshold is where it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from notproven.checklist import (
    FLAG,
    NOT_ASSESSABLE,
    PASS,
    Check,
    Checklist,
    Finding,
    Item,
    Report,
)

__all__ = [
    "Evidence", "Check", "audit", "summarise", "render_markdown",
    "PASS", "FLAG", "UNKNOWN",
]

#: Kept under its original name; ``notproven`` spells it "not assessable".
UNKNOWN = NOT_ASSESSABLE


@dataclass
class Evidence:
    """Everything the checklist can reason about. Anything left None is flagged.

    The fields are deliberately plain numbers rather than a model object, so
    the rules can be applied to an analysis this codebase did not run.
    """

    # Participants and outcome
    n_samples: Optional[int] = None
    n_events: Optional[int] = None
    n_excluded: Optional[int] = None
    exclusion_reason: Optional[str] = None
    # The *evaluation* cohort's follow-up, because that is where
    # performance is reported and where the horizon has to be earned.
    evaluation_median_followup_months: Optional[float] = None

    # Predictors
    n_candidates_screened: Optional[int] = None
    n_predictors_in_model: Optional[int] = None

    # Analysis
    optimism_from_selection: Optional[float] = None
    honest_c_index: Optional[float] = None
    honest_ci: Optional[tuple] = None
    fraction_random_matching: Optional[float] = None

    # Clinical usefulness
    reporting_horizon_months: Optional[float] = None
    # The shorter of what the development and the evaluation cohort support:
    # the first limits what the model learned, the second what can be checked.
    supportable_horizon_months: Optional[float] = None
    max_calibration_error: Optional[float] = None
    thresholds_beating_both: Optional[int] = None
    thresholds_evaluated: Optional[int] = None

    # External validation
    external_event_rate: Optional[float] = None
    development_event_rate: Optional[float] = None

    # Comparison against what is already free: the change in C-index from
    # adding the model to the free predictors, and its interval. A number, not
    # a yes or no, so the rule can see which side of zero the interval is on.
    gain_over_free_predictors: Optional[float] = None
    gain_over_free_predictors_interval: Optional[tuple] = None
    gain_measured_in: Optional[str] = None


# --- the items ------------------------------------------------------------
#
# One entry per reporting topic. `requires` names what the rule reads, and the
# rule only runs once all of it is present -- so no rule below defends itself
# against None, and a gap becomes "not assessable" rather than a crash or a
# quietly passing tick.


def _flow(e: Evidence) -> Finding:
    return Finding(True, f"{e.n_samples} analysed, {e.n_excluded} excluded",
                   e.exclusion_reason or "reason not given")


def _epv_model(e: Evidence) -> Finding:
    epv = e.n_events / e.n_predictors_in_model
    return Finding(epv >= 10, f"{epv:.2f} events per predictor",
                   f"{e.n_events} events, {e.n_predictors_in_model} predictors.")


def _epv_candidates(e: Evidence) -> Finding:
    epv_all = e.n_events / e.n_candidates_screened
    return Finding(
        epv_all >= 10, f"{epv_all:.4f} events per candidate",
        f"The ten-events rule is usually applied to the "
        f"{e.n_predictors_in_model} predictors that survived, not the "
        f"{e.n_candidates_screened} that competed. Selection is where the "
        "degrees of freedom are spent.",
    )


def _selection(e: Evidence) -> Finding:
    return Finding(
        e.optimism_from_selection <= 0.02,
        f"{e.optimism_from_selection:+.3f} C-index",
        "Measured as the gap between selecting before the split and "
        "selecting inside the training fold.",
    )


def _precision(e: Evidence) -> Finding:
    low, high = e.honest_ci
    width = high - low
    return Finding(
        width <= 0.10,
        f"{e.honest_c_index:.3f}, interval width {width:.3f}",
        f"[{low:.3f}, {high:.3f}]. A wide interval is not a small flaw here: "
        "it means one more split could have told a different story.",
    )


def _null_model(e: Evidence) -> Finding:
    return Finding(
        e.fraction_random_matching <= 0.05,
        f"{e.fraction_random_matching:.1%} of random models match it",
        "Random predictor sets of the same size, same model, same splits.",
    )


def _followed_long_enough(e: Evidence) -> Finding:
    followed = e.evaluation_median_followup_months
    horizon = e.reporting_horizon_months
    return Finding(
        followed >= horizon,
        f"median follow-up {followed:.0f} vs horizon {horizon:.0f} months",
        "Past the median observation time, fewer than half the patients are "
        "still at risk, and the estimate rests on a shrinking group.",
    )


def _horizon_supported(e: Evidence) -> Finding:
    return Finding(
        e.reporting_horizon_months <= e.supportable_horizon_months,
        f"{e.reporting_horizon_months:.0f} of "
        f"{e.supportable_horizon_months:.0f} months supported",
        "The shorter of what the development and evaluation cohorts support. "
        "A model states a risk past its own follow-up without complaining, "
        "and that number is an extrapolation.",
    )


def _calibrated(e: Evidence) -> Finding:
    return Finding(
        e.max_calibration_error <= 0.10,
        f"worst bin off by {e.max_calibration_error:.3f}",
        "Largest absolute gap between predicted and Kaplan-Meier observed "
        "risk across bins of predicted risk.",
    )


def _net_benefit(e: Evidence) -> Finding:
    return Finding(
        e.thresholds_beating_both > 0,
        f"{e.thresholds_beating_both} of {e.thresholds_evaluated} thresholds",
        "Counted only where net benefit exceeds both free alternatives.",
    )


def _beats_free(e: Evidence) -> Finding:
    low, high = e.gain_over_free_predictors_interval
    # The whole interval has to be above zero. "Excludes zero" is not enough:
    # a model that is reliably worse excludes zero too.
    return Finding(
        low > 0,
        f"{e.gain_over_free_predictors:+.3f} [{low:+.3f}, {high:+.3f}] C-index",
        "Change from adding the model to the free predictors"
        + (f", measured in {e.gain_measured_in}." if e.gain_measured_in else "."),
    )


def _cohorts_comparable(e: Evidence) -> Finding:
    gap = abs(e.external_event_rate - e.development_event_rate)
    return Finding(
        gap <= 0.10, f"event rates differ by {gap:.1%}",
        "Concordance is computed over the pairs censoring leaves "
        "comparable. Different censoring, different pairs, different "
        "quantity. An external number above the internal one may say "
        "nothing about the model.",
    )


ITEMS = [
    Item("P1", "Participants", "Is the sample flow reported?",
         ("n_samples", "n_excluded"), _flow,
         "Supply n_samples and n_excluded with a reason."),

    # Two ratios, because the conventional one is computed against the model
    # and the honest one against everything the model was allowed to choose
    # from. A genome-wide screen makes the difference enormous.
    Item("S1", "Sample size", "At least 10 events per predictor in the model?",
         ("n_events", "n_predictors_in_model"), _epv_model,
         "Supply n_events and n_predictors_in_model."),
    # n_predictors_in_model is required here as well, though only the detail
    # text reads it. Before the extraction it was read without being required,
    # so an evidence set giving the candidate count but not the model size
    # produced a verdict whose explanation said "None predictors". Requiring it
    # turns that into an honest "not assessable"; no published verdict changes,
    # because this project supplies all three.
    Item("S2", "Sample size",
         "At least 10 events per candidate the model could have chosen?",
         ("n_events", "n_candidates_screened", "n_predictors_in_model"),
         _epv_candidates, "Supply n_candidates_screened."),

    Item("A1", "Analysis",
         "Is the score unaffected by selecting predictors before the split?",
         ("optimism_from_selection",), _selection,
         "Measure it: score the same model with selection done before the "
         "split and again inside the training fold. A declaration is not "
         "evidence."),
    Item("A2", "Analysis",
         "Is the performance estimate precise enough to act on?",
         ("honest_ci", "honest_c_index"), _precision,
         "Supply honest_c_index and honest_ci."),
    Item("A3", "Analysis", "Does the model beat a null model of the same size?",
         ("fraction_random_matching",), _null_model,
         "Fit signatures of the same size drawn at random and compare. "
         "Beating chance is not the bar; beating the null distribution is."),

    Item("F1", "Performance",
         "Has the cohort been followed as long as the horizon being reported?",
         ("evaluation_median_followup_months", "reporting_horizon_months"),
         _followed_long_enough,
         "Supply evaluation_median_followup_months and the horizon."),
    Item("R1", "Performance", "Is the reporting horizon within the follow-up?",
         ("reporting_horizon_months", "supportable_horizon_months"),
         _horizon_supported, "Supply both horizons."),
    Item("R2", "Performance", "Are the predicted probabilities calibrated?",
         ("max_calibration_error",), _calibrated,
         "Discrimination does not imply calibration. A model can rank "
         "perfectly and still state risks that are wrong by tens of "
         "percentage points."),

    Item("U1", "Usefulness",
         "Does acting on the model beat treating everyone and treating nobody?",
         ("thresholds_beating_both", "thresholds_evaluated"), _net_benefit,
         "Beating one of them is not enough: past a high enough threshold, "
         "treating everyone is harmful, and a model with negative net benefit "
         "can still beat it."),
    Item("U2", "Usefulness",
         "Does it improve on the predictors that are already free?",
         ("gain_over_free_predictors", "gain_over_free_predictors_interval"),
         _beats_free,
         "Age, stage, grade and nodal status cost nothing. A molecular model "
         "that does not improve on them has not earned the assay."),

    Item("E1", "External validation",
         "Are the two cohorts comparable enough to compare a C-index across?",
         ("external_event_rate", "development_event_rate"), _cohorts_comparable,
         "Supply both event rates."),
]

CHECKLIST = Checklist(ITEMS)


def audit(e: Evidence) -> list:
    """Apply every rule to the evidence and return the filled checklist."""
    return CHECKLIST.apply(e).checks


def summarise(checks: list) -> dict:
    return Report(list(checks)).summarise()


def render_markdown(checks: list, title: str) -> str:
    """A report someone can paste into a supplement, with the numbers in it."""
    return Report(list(checks)).render_markdown(title)
