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
flags the project that wrote it: the clinical-predictor baseline below is
still missing here.

The mapping is to TRIPOD's reporting *topics*, not a claim of item-by-item
conformance with the numbered statement. Read the guideline itself for that:
Collins et al., Ann Intern Med 2015, and TRIPOD+AI, BMJ 2024.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

PASS, FLAG, UNKNOWN = "pass", "flag", "not assessable"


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
    honest_ci: Optional[tuple[float, float]] = None
    fraction_random_matching: Optional[float] = None

    # Clinical usefulness
    reporting_horizon_months: Optional[float] = None
    supportable_horizon_months: Optional[float] = None
    max_calibration_error: Optional[float] = None
    thresholds_beating_both: Optional[int] = None
    thresholds_evaluated: Optional[int] = None

    # External validation
    external_event_rate: Optional[float] = None
    development_event_rate: Optional[float] = None

    # Comparison against what is already free
    beats_clinical_baseline: Optional[bool] = None


@dataclass
class Check:
    item: str
    topic: str
    question: str
    verdict: str
    value: Optional[str] = None
    detail: str = ""


def audit(e: Evidence) -> list[Check]:
    """Apply every rule to the evidence and return the filled checklist."""
    checks: list[Check] = []

    def add(item, topic, question, verdict, value=None, detail=""):
        checks.append(Check(item, topic, question, verdict, value, detail))

    # --- Participants -----------------------------------------------------
    if e.n_excluded is None or e.n_samples is None:
        add("P1", "Participants", "Is the sample flow reported?", UNKNOWN,
            detail="Supply n_samples and n_excluded with a reason.")
    else:
        add("P1", "Participants", "Is the sample flow reported?", PASS,
            f"{e.n_samples} analysed, {e.n_excluded} excluded",
            e.exclusion_reason or "reason not given")

    # --- Sample size ------------------------------------------------------
    # Two ratios, because the conventional one is computed against the model
    # and the honest one against everything the model was allowed to choose
    # from. A genome-wide screen makes the difference enormous.
    if e.n_events is None or e.n_predictors_in_model is None:
        add("S1", "Sample size", "At least 10 events per predictor in the model?",
            UNKNOWN, detail="Supply n_events and n_predictors_in_model.")
    else:
        epv = e.n_events / e.n_predictors_in_model
        add("S1", "Sample size", "At least 10 events per predictor in the model?",
            PASS if epv >= 10 else FLAG, f"{epv:.2f} events per predictor",
            f"{e.n_events} events, {e.n_predictors_in_model} predictors.")

    if e.n_events is None or e.n_candidates_screened is None:
        add("S2", "Sample size",
            "At least 10 events per candidate the model could have chosen?",
            UNKNOWN, detail="Supply n_candidates_screened.")
    else:
        epv_all = e.n_events / e.n_candidates_screened
        add("S2", "Sample size",
            "At least 10 events per candidate the model could have chosen?",
            PASS if epv_all >= 10 else FLAG,
            f"{epv_all:.4f} events per candidate",
            f"The ten-events rule is usually applied to the {e.n_predictors_in_model} "
            f"predictors that survived, not the {e.n_candidates_screened} that "
            "competed. Selection is where the degrees of freedom are spent.")

    # --- Analysis ---------------------------------------------------------
    if e.optimism_from_selection is None:
        add("A1", "Analysis",
            "Was predictor selection repeated inside every resample?", UNKNOWN,
            detail="Measure it: score the same model with selection done "
                   "before the split and again inside the training fold. "
                   "A declaration is not evidence.")
    else:
        gap = e.optimism_from_selection
        add("A1", "Analysis",
            "Was predictor selection repeated inside every resample?",
            PASS if gap <= 0.02 else FLAG, f"{gap:+.3f} C-index",
            "Measured as the gap between selecting before the split and "
            "selecting inside the training fold.")

    if e.honest_ci is None or e.honest_c_index is None:
        add("A2", "Analysis", "Is the performance estimate precise enough to act on?",
            UNKNOWN, detail="Supply honest_c_index and honest_ci.")
    else:
        low, high = e.honest_ci
        width = high - low
        add("A2", "Analysis", "Is the performance estimate precise enough to act on?",
            PASS if width <= 0.10 else FLAG,
            f"{e.honest_c_index:.3f}, interval width {width:.3f}",
            f"[{low:.3f}, {high:.3f}]. A wide interval is not a small flaw here: "
            "it means one more split could have told a different story.")

    if e.fraction_random_matching is None:
        add("A3", "Analysis", "Does the model beat a null model of the same size?",
            UNKNOWN,
            detail="Fit signatures of the same size drawn at random and "
                   "compare. Beating chance is not the bar; beating the null "
                   "distribution is.")
    else:
        frac = e.fraction_random_matching
        add("A3", "Analysis", "Does the model beat a null model of the same size?",
            PASS if frac <= 0.05 else FLAG, f"{frac:.1%} of random models match it",
            "Random predictor sets of the same size, same model, same splits.")

    # --- Performance ------------------------------------------------------
    if (
        e.evaluation_median_followup_months is None
        or e.reporting_horizon_months is None
    ):
        add("F1", "Performance",
            "Has the cohort been followed as long as the horizon being reported?",
            UNKNOWN,
            detail="Supply evaluation_median_followup_months and the horizon.")
    else:
        followed = e.evaluation_median_followup_months
        horizon = e.reporting_horizon_months
        add("F1", "Performance",
            "Has the cohort been followed as long as the horizon being reported?",
            PASS if followed >= horizon else FLAG,
            f"median follow-up {followed:.0f} vs horizon {horizon:.0f} months",
            "Past the median, more than half the cohort is censored rather "
            "than observed, and the estimate leans increasingly on the "
            "survival model rather than on what was seen.")

    if e.reporting_horizon_months is None or e.supportable_horizon_months is None:
        add("R1", "Performance", "Is the reporting horizon within the follow-up?",
            UNKNOWN, detail="Supply both horizons.")
    else:
        ok = e.reporting_horizon_months <= e.supportable_horizon_months
        add("R1", "Performance", "Is the reporting horizon within the follow-up?",
            PASS if ok else FLAG,
            f"{e.reporting_horizon_months:.0f} of {e.supportable_horizon_months:.0f} "
            "months supported",
            "Kaplan-Meier returns a number past the follow-up without "
            "complaining. That number is an extrapolation.")

    if e.max_calibration_error is None:
        add("R2", "Performance", "Are the predicted probabilities calibrated?",
            UNKNOWN,
            detail="Discrimination does not imply calibration. A model can "
                   "rank perfectly and still state risks that are wrong by "
                   "tens of percentage points.")
    else:
        err = e.max_calibration_error
        add("R2", "Performance", "Are the predicted probabilities calibrated?",
            PASS if err <= 0.10 else FLAG,
            f"worst bin off by {err:.3f}",
            "Largest absolute gap between predicted and Kaplan-Meier observed "
            "risk across bins of predicted risk.")

    # --- Clinical usefulness ----------------------------------------------
    if e.thresholds_beating_both is None or e.thresholds_evaluated is None:
        add("U1", "Usefulness",
            "Does acting on the model beat treating everyone and treating nobody?",
            UNKNOWN,
            detail="Beating one of them is not enough: past a high enough "
                   "threshold, treating everyone is harmful, and a model with "
                   "negative net benefit can still beat it.")
    else:
        n, total = e.thresholds_beating_both, e.thresholds_evaluated
        add("U1", "Usefulness",
            "Does acting on the model beat treating everyone and treating nobody?",
            PASS if n > 0 else FLAG, f"{n} of {total} thresholds",
            "Counted only where net benefit exceeds both free alternatives.")

    if e.beats_clinical_baseline is None:
        add("U2", "Usefulness",
            "Does it beat the predictors that are already free?", UNKNOWN,
            detail="Stage, grade and nodal status cost nothing. A molecular "
                   "model that does not beat them has not earned the assay.")
    else:
        add("U2", "Usefulness",
            "Does it beat the predictors that are already free?",
            PASS if e.beats_clinical_baseline else FLAG,
            "yes" if e.beats_clinical_baseline else "no")

    # --- External validation ----------------------------------------------
    if e.external_event_rate is None or e.development_event_rate is None:
        add("E1", "External validation",
            "Are the two cohorts comparable enough to compare a C-index across?",
            UNKNOWN, detail="Supply both event rates.")
    else:
        gap = abs(e.external_event_rate - e.development_event_rate)
        add("E1", "External validation",
            "Are the two cohorts comparable enough to compare a C-index across?",
            PASS if gap <= 0.10 else FLAG,
            f"event rates differ by {gap:.1%}",
            "Concordance is computed over the pairs censoring leaves "
            "comparable. Different censoring, different pairs, different "
            "quantity. An external number above the internal one may say "
            "nothing about the model.")

    return checks


def summarise(checks: list[Check]) -> dict:
    counts = {PASS: 0, FLAG: 0, UNKNOWN: 0}
    for check in checks:
        counts[check.verdict] += 1
    return {
        "n_items": len(checks),
        "n_pass": counts[PASS],
        "n_flag": counts[FLAG],
        "n_not_assessable": counts[UNKNOWN],
        "flagged": [c.item for c in checks if c.verdict == FLAG],
        "not_assessable": [c.item for c in checks if c.verdict == UNKNOWN],
    }


MARK = {PASS: "PASS", FLAG: "**FLAG**", UNKNOWN: "_not assessable_"}


def render_markdown(checks: list[Check], title: str) -> str:
    """A report someone can paste into a supplement, with the numbers in it."""
    summary = summarise(checks)
    lines = [
        f"# {title}",
        "",
        f"{summary['n_pass']} pass, **{summary['n_flag']} flagged**, "
        f"{summary['n_not_assessable']} not assessable, of {summary['n_items']} items.",
        "",
        "Verdicts are computed from the analysis, not asserted by its author. "
        "An item with no evidence behind it is never a pass.",
        "",
        "| | Topic | Question | Verdict | Measured |",
        "|---|---|---|---|---|",
    ]
    for c in checks:
        lines.append(
            f"| {c.item} | {c.topic} | {c.question} | {MARK[c.verdict]} | "
            f"{c.value or '--'} |"
        )

    lines += ["", "## Notes", ""]
    for c in checks:
        if c.detail:
            lines.append(f"**{c.item}** ({MARK[c.verdict]}) {c.detail}")
            lines.append("")
    return "\n".join(lines)
