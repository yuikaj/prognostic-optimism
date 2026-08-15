"""Every figure in the write-up must exist in a result file, or be derived here.

The write-up is typed by hand from the reports. That is fine until a result
changes: an experiment is re-run, one number is updated, and a second number
derived from it is not. Nothing errors. The stale figure is the right shape,
sits in the right column, and is wrong.

The check comes from ``rag-evidence`` by way of ``notproven``, where it was
extracted after this project and ``judge-audit`` turned out to need it too.

Running it here found no wrong numbers and four unsourced ones: figures the
write-up computes by subtracting two reported values. They were all correct when
checked by hand, and none of them has an entry in any report, so nothing would
have noticed if a re-run had moved the values underneath them. Rather than drop
them into an allowlist as exceptions, the arithmetic is recomputed below from
the reports and compared against the text. That converts four hand-derived
figures into four checked ones.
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
}

#: Not results of this project.
ALLOWED = {}


def _protocols() -> dict:
    path = REPORTS / "01_protocols.json"
    if not path.exists():
        pytest.skip("no protocols report yet")
    return json.loads(path.read_text())


@pytest.mark.slow
def test_every_figure_in_the_writeup_comes_from_a_report_or_is_derived():
    reports = sorted(REPORTS.glob("*.json"))
    if not reports:
        pytest.skip("no reports yet; run an experiment first")

    allowed = dict(ALLOWED)
    allowed.update(DERIVED)
    result = provenance.audit(
        [ROOT / d for d in DOCS if (ROOT / d).exists()], reports, allowed=allowed,
    )
    assert result.ok, result.summary()
    assert result.n_figures_checked > 50


@pytest.mark.slow
def test_derived_figures_still_follow_from_the_reports():
    """The arithmetic behind the four figures the write-up computes itself.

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


@pytest.mark.slow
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
