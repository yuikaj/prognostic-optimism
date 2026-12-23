"""Run the checklist on this project's own model.

Every value comes out of the result files the experiments wrote. Nothing is
typed in, including the items that come back flagged.

The model audited is the one a paper would present: a 100-gene signature
developed on TCGA and externally validated on METABRIC.
"""

from __future__ import annotations

import json
from pathlib import Path

from prognostic.audit import Evidence, audit, render_markdown, summarise

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT_JSON = REPORTS / "05_audit.json"
OUT_MD = ROOT / "AUDIT.md"
SIZE = "100"


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def build_evidence() -> Evidence:
    """Collect the evidence for one model: trained on TCGA, checked on METABRIC."""
    cohorts = load("00_cohorts.json")
    protocols = load("01_protocols.json")
    random_sig = load("02_random_signatures.json")
    external = load("03_external.json")
    clinical = load("04_clinical_utility.json")
    baseline = load("06_clinical_baseline.json")

    tcga = next(c for c in cohorts["cohorts"] if c["cohort"] == "tcga")
    metabric = next(c for c in cohorts["cohorts"] if c["cohort"] == "metabric")

    honest = protocols["protocols"]["honest_random"][SIZE]
    leaked = protocols["protocols"]["selection_leak"][SIZE]
    external_model = clinical["models"]["external_tcga_to_metabric"]

    # The audited model was developed on TCGA, so its gain over the free
    # variables is the TCGA one. METABRIC's belongs to a different model.
    gain = baseline["cohorts"]["tcga"]["contrasts"]["combined_minus_clinical"]

    return Evidence(
        n_samples=protocols["n_samples"],
        n_events=protocols["n_events"],
        n_excluded=tcga["n_dropped_no_survival"],
        exclusion_reason="no overall survival time recorded, or a "
                         "non-positive one",
        # METABRIC, because that is where calibration and net benefit
        # were measured. Using the development cohort's follow-up here
        # would check the horizon against the wrong cohort.
        evaluation_median_followup_months=metabric["median_followup_months"],
        n_candidates_screened=protocols["n_genes_screened"],
        n_predictors_in_model=int(SIZE),
        optimism_from_selection=leaked["mean"] - honest["mean"],
        honest_c_index=honest["mean"],
        honest_ci=(honest["p2.5"], honest["p97.5"]),
        fraction_random_matching=random_sig["sizes"][SIZE][
            "fraction_random_matching_selected"
        ],
        reporting_horizon_months=clinical["horizon_months"],
        # The model learned its baseline risk from TCGA and is checked on
        # METABRIC, so the shorter follow-up is the one that binds.
        supportable_horizon_months=min(
            clinical["tcga_max_supportable_months"],
            clinical["metabric_max_supportable_months"],
        ),
        max_calibration_error=external_model["worst_bin_error"],
        thresholds_beating_both=external_model["thresholds_beating_both"],
        thresholds_evaluated=external_model["thresholds_evaluated"],
        development_event_rate=tcga["event_rate"],
        external_event_rate=metabric["event_rate"],
        gain_over_free_predictors=gain["mean"],
        gain_over_free_predictors_interval=(gain["p2.5"], gain["p97.5"]),
        gain_measured_in=f"TCGA over {baseline['n_repeats']} repeated splits",
    )


def main() -> None:
    evidence = build_evidence()
    checks = audit(evidence)
    summary = summarise(checks)

    title = (
        "Reporting audit: 100-gene signature, TCGA development, "
        "METABRIC external validation"
    )
    OUT_MD.write_text(render_markdown(checks, title) + "\n")
    OUT_JSON.write_text(
        json.dumps(
            {
                "title": title,
                "summary": summary,
                "checks": [c.as_dict() for c in checks],
                "evidence": {
                    k: list(v) if isinstance(v, tuple) else v
                    for k, v in vars(evidence).items()
                },
            },
            indent=2,
        )
        + "\n"
    )

    print(
        f"{summary['n_pass']} pass, {summary['n_flag']} flagged, "
        f"{summary['n_not_assessable']} not assessable, "
        f"of {summary['n_items']} items"
    )
    for check in checks:
        if check.verdict != "pass":
            print(f"  {check.verdict:15s} {check.item}  {check.question}")
            if check.value:
                print(f"  {'':15s}     measured: {check.value}")
    print(f"\nwrote {OUT_MD.name} and {OUT_JSON.name}")


if __name__ == "__main__":
    main()
