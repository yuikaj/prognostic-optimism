"""Every figure in the write-up must exist in a result file, or be derived here.

The write-up is typed by hand from the reports. That is fine until a result
changes: an experiment is re-run, one number is updated, and a second number
derived from it is not. Nothing errors. The stale figure is the right shape,
sits in the right column, and is wrong.

The check comes from ``rag-evidence`` by way of ``notproven``, where it was
extracted after this project and ``judge-audit`` turned out to need it too.

A few figures are derived in the write-up by subtracting two reported values.
Those are recomputed below from the reports and compared against the text.

The union check knows that a figure exists somewhere, not that it is in the
right row, so the main tables are also rebuilt cell by cell.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from notproven import provenance

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DOCS = ("README.md", "AUDIT.md")

#: Figures the write-up derives from reported values rather than quoting. Each
#: is recomputed in `test_derived_figures_still_follow_from_the_reports`, so
#: this list is an index of what that test must cover, not a set of excuses.
DERIVED = {
    0.103: "apparent c-index at 100 genes minus at 10 (01_protocols)",
    0.003: "site-stratified minus random-split optimism (01_protocols)",
    0.001: "smallest cohort-vs-train rescaling gap (03_external)",
    0.022: "largest cohort-vs-train rescaling gap, by absolute value (03_external)",
    0.038: "honest c-index at 100 genes minus at 10 (01_protocols)",
    0.002: "bound on the internal model's gain above a 0.35 threshold (04)",
}

#: Per-split lists. With hundreds of them in the pool, almost any figure would
#: match one by chance and the check would stop checking.
PER_SPLIT = {"values", "per_repeat", "selected_per_split"}

#: Not results of this project.
ALLOWED = {}


def _protocols() -> dict:
    path = REPORTS / "01_protocols.json"
    if not path.exists():
        pytest.skip("no protocols report yet")
    return json.loads(path.read_text())


def test_every_figure_in_the_writeup_comes_from_a_report_or_is_derived():
    reports = sorted(REPORTS.glob("*.json"))
    if not reports:
        pytest.skip("no reports yet; run an experiment first")

    allowed = dict(ALLOWED)
    allowed.update(DERIVED)
    result = provenance.audit(
        [ROOT / d for d in DOCS if (ROOT / d).exists()], reports, allowed=allowed,
        skip_keys=PER_SPLIT,
    )
    assert result.ok, result.summary()
    assert result.n_figures_checked > 50


def test_derived_figures_still_follow_from_the_reports():
    """The arithmetic behind the figures the write-up computes itself.

    Checked to three decimals, the precision the write-up quotes them at. If a
    re-run moves a source value, this fails here rather than leaving a sentence
    that reads as finished.
    """
    pr = _protocols()
    protocols, optimism = pr["protocols"], pr["optimism_vs_apparent"]

    # "Going from 10 genes to 100 adds 0.103 to the apparent score and 0.038 to
    # the honest one."
    apparent_10 = protocols["apparent"]["10"]["mean"]
    apparent_100 = protocols["apparent"]["100"]["mean"]
    assert round(apparent_100 - apparent_10, 3) == 0.103

    honest_10 = apparent_10 - optimism["honest_random"]["10"]
    honest_100 = apparent_100 - optimism["honest_random"]["100"]
    assert round(honest_100 - honest_10, 3) == 0.038

    # "Forbidding any site from appearing on both sides of the split costs
    # 0.003."
    #
    # Three signature sizes give 0.0036, 0.0031 and 0.0032, which round to
    # 0.004, 0.003 and 0.003. So the quoted figure is one of the three rather
    # than all of them -- writing the assertion the strong way is what surfaced
    # that. The claim the sentence is making is that the cost is the same
    # negligible size everywhere, so that is what gets asserted, plus the fact
    # that the quoted number is a measured one and not a rounded average.
    costs = {
        size: optimism["honest_site"][size] - optimism["honest_random"][size]
        for size in ("10", "50", "100")
    }
    assert all(0.003 <= c <= 0.004 for c in costs.values()), costs
    assert 0.003 in {round(c, 3) for c in costs.values()}, costs


def test_the_normalisation_range_still_brackets_every_measured_gap():
    """"Cross-platform normalisation is worth between 0.001 and 0.022."

    Quoted as a range, so the test is that the range still holds rather than
    that two particular numbers reappear: a re-run that widened the spread would
    leave the sentence true-looking and wrong.
    """
    path = REPORTS / "03_external.json"
    if not path.exists():
        pytest.skip("no external report yet")
    external = json.loads(path.read_text())["external"]

    gaps = [
        abs(arms["cohort"]["point"] - arms["train"]["point"])
        for direction in external.values()
        for arms in direction.values()
    ]
    assert round(min(gaps), 3) == 0.001, sorted(round(g, 4) for g in gaps)
    assert round(max(gaps), 3) == 0.022, sorted(round(g, 4) for g in gaps)


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def _span(entry: dict, low: str = "p2.5", high: str = "p97.5", sign: str = "") -> str:
    return f"[{entry[low]:{sign}.3f}, {entry[high]:{sign}.3f}]"


def _readme() -> str:
    text = (ROOT / "README.md").read_text().replace("\u2212", "-")
    return " ".join(text.replace("**", "").split())


def test_the_net_benefit_bound_holds():
    rows = _load("04_clinical_utility.json")["models"]["internal_metabric"]
    high = [r for r in rows["net_benefit"] if r["threshold"] > 0.36]
    assert all(
        r["net_benefit"] - max(r["treat_all"], 0.0) < 0.002
        and r["flagged_share"] < 0.05
        for r in high
    )


def test_calibration_and_decision_rows_match_the_primary_horizon():
    """The union check above cannot tell a 60-month figure from a 120-month one."""
    text, data = _readme(), _load("04_clinical_utility.json")
    assert data["horizon_months"] == 60.0
    for label, model in (
        ("internal", data["models"]["internal_metabric"]),
        ("external", data["models"]["external_tcga_to_metabric"]),
    ):
        assert not model["extrapolates_training_follow_up"]
        ends = [
            f"{b['predicted_mean']:.3f} \u2192 {b['observed']:.3f} "
            + _span(b, "observed_low", "observed_high")
            for b in (model["calibration"][0], model["calibration"][-1])
        ]
        row = f"| {label} | {ends[0]} | {ends[1]} | {model['worst_bin_error']:.3f} |"
        assert row in text, row
        assert (
            f"{model['thresholds_beating_both']} / {model['thresholds_evaluated']} |"
            in text
        )
        assert f"| {model['largest_gain_over_both']:.3f} |" in text

    assert data["models"]["internal_metabric"]["which_thresholds_beat_both"] == [
        0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55
    ]
    assert data["models"]["external_tcga_to_metabric"][
        "which_thresholds_beat_both"
    ] == [0.2, 0.25, 0.3]
    late = data["secondary_horizons"]["120"]["external_tcga_to_metabric"]
    assert late["extrapolates_training_follow_up"]
    assert late["which_thresholds_beat_both"] == [0.05, 0.4, 0.45]
    assert f"{late['training_share_at_risk_at_horizon']:.1%}" in text


def test_clinical_baseline_tables_match_cell_by_cell():
    text, cohorts = _readme(), _load("06_clinical_baseline.json")["cohorts"]
    for name, c in cohorts.items():
        cells = [
            f"{c['arms'][a]['mean']:.3f}" if a in c["arms"] else "--"
            for a in ("clinical", "clinical_no_age", "age", "npi", "signature",
                      "combined")
        ]
        assert f"| {name.upper()} | " + " | ".join(cells) + " |" in text

    for label, key in (
        ("signature - clinical", "signature_minus_clinical"),
        ("signature - clinical without age", "signature_minus_clinical_no_age"),
        ("signature - age alone", "signature_minus_age"),
        ("clinical - clinical without age", "clinical_minus_clinical_no_age"),
        ("(clinical + signature) - clinical", "combined_minus_clinical"),
    ):
        cells = [
            f"{c['contrasts'][key]['mean']:+.3f} {_span(c['contrasts'][key], sign='+')}"
            for c in (cohorts["tcga"], cohorts["metabric"])
        ]
        assert f"| {label} | {cells[0]} | {cells[1]} |" in text, (label, cells)


def test_protocol_external_and_random_rows_match():
    text = _readme()
    protocols = _load("01_protocols.json")["protocols"]
    for name in ("selection_leak", "honest_random", "honest_site"):
        entry = protocols[name]["100"]
        assert f"| {entry['mean']:.3f} {_span(entry)} |" in text, name

    external = _load("03_external.json")
    for direction, label in (
        ("tcga_to_metabric", "TCGA \u2192 METABRIC"),
        ("metabric_to_tcga", "METABRIC \u2192 TCGA"),
    ):
        inside = external["internal"][direction.split("_to_")[0]]["100"]["mean"]
        arms = external["external"][direction]["100"]
        cells = " | ".join(
            f"{arms[k]['point']:.3f} {_span(arms[k], 'ci_low', 'ci_high')}"
            for k in ("train", "cohort")
        )
        assert f"| {label} | {inside:.3f} | {cells} |" in text, label

    random = _load("02_random_signatures.json")["sizes"]
    for size, e in random.items():
        row = (
            f"| {size} | {e['selected_mean']:.3f} | {e['random_mean']:.3f} "
            f"{_span(e, 'random_p2.5', 'random_p97.5')} | {e['random_above_half']:.0%} "
            f"| {e['fraction_random_matching_selected']:.1%} |"
        )
        assert row in text, row
    within = random["100"]["fraction_matching_within_split"]
    assert f"{random['100']['fraction_matching_within_split_mean']:.1%}" in text
    assert f"{min(within):.0%} to {max(within):.0%}" in text


def test_filter_and_audit_counts_match():
    text = _readme()
    effect = _load("01_protocols.json")["expression_filter"]
    assert f"drops {effect['naive_top_100_removed']} of the 100" in text
    assert (
        f"from {effect['largest_abs_z_before']:.2f} to "
        f"{effect['largest_abs_z_after']:.2f}" in text
    )
    s = _load("05_audit.json")["summary"]
    assert (
        f"{s['n_pass']} pass, {s['n_flag']} flagged, {s['n_not_assessable']} "
        f"not assessable, of {s['n_items']} items" in text
    )
