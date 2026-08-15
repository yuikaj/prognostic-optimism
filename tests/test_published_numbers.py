"""The published external-validation intervals, recomputed from the cohorts.

`bootstrap_c_index` now delegates its resampling to `notproven`, extracted from
this project, `judge-audit` and `rag-evidence`. The extraction is only correct
if this project still produces what it published, so the whole path is rebuilt
here: load both cohorts, take the shared detected gene set, rank, fit, score the
other cohort, and bootstrap.

Nothing is stubbed. Rebuilding the risk vectors rather than fixturing them is
the point -- a fixture would pin the bootstrap while letting a change anywhere
upstream of it pass unnoticed, and the gene set alone is a place where an
unstable ordering would quietly move every number downstream.

The redraw path matters most here. A resample containing no events has an
undefined concordance, and this is the only site in the three projects that
redraws rather than discarding those. The redraw used to be an unbounded
`while True`; it is capped now, so the count of successful draws is compared
too, not just the interval.

Marked slow: fits Cox models on two cohorts and draws 12000 bootstrap samples,
about fifteen minutes. Run it with `make test-published`. Skipped when the
processed cohort data is not present.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "03_external.json"
SIZES = (10, 50, 100)
N_BOOT = 1000

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def published() -> dict:
    if not REPORT.exists():
        pytest.skip("no published external-validation report yet")
    return json.loads(REPORT.read_text())


@pytest.fixture(scope="module")
def recomputed(published):
    from prognostic import data as D
    from prognostic import protocols as P
    from prognostic.screening import rank_genes

    try:
        tcga, metabric = D.load_cached("tcga"), D.load_cached("metabric")
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"processed cohorts unavailable: {exc}")

    genes = P.detected_genes(tcga.expr).intersection(metabric.expr.columns)
    assert len(genes) == published["n_genes"], (
        "the shared gene set differs from the published run; nothing downstream "
        "of this can be compared"
    )
    cohorts = {
        "tcga": (tcga.expr[genes], tcga.clinical),
        "metabric": (metabric.expr[genes], metabric.clinical),
    }

    out: dict = {}
    for train_name, test_name in (("tcga", "metabric"), ("metabric", "tcga")):
        train_expr, train_clin = cohorts[train_name]
        test_expr, test_clin = cohorts[test_name]
        ranking = rank_genes(
            train_expr,
            train_clin["time"].to_numpy(),
            train_clin["event"].to_numpy(),
        )
        direction = f"{train_name}_to_{test_name}"
        out[direction] = {}
        for size in SIZES:
            model = P.fit_risk_model(
                train_expr,
                train_clin["time"].to_numpy(),
                train_clin["event"].to_numpy(),
                ranking[:size],
            )
            out[direction][str(size)] = {
                rescale: P.bootstrap_c_index(
                    model.risk(test_expr, rescale=rescale),
                    test_clin["time"].to_numpy(),
                    test_clin["event"].to_numpy(),
                    n_boot=N_BOOT,
                    seed=size,
                )
                for rescale in ("train", "cohort")
            }
    return out


@pytest.mark.parametrize("direction", ["tcga_to_metabric", "metabric_to_tcga"])
@pytest.mark.parametrize("size", [str(s) for s in SIZES])
@pytest.mark.parametrize("rescale", ["train", "cohort"])
def test_published_external_intervals_reproduce(
    published, recomputed, direction, size, rescale
):
    expected = published["external"][direction][size][rescale]
    actual = recomputed[direction][size][rescale]
    for field, value in expected.items():
        assert actual[field] == value, (
            f"{direction}/{size}/{rescale}.{field}: "
            f"published {value!r}, recomputed {actual[field]!r}"
        )


def test_no_resample_exhausted_its_redraws(recomputed):
    """Every draw succeeded, so the capped redraw changed nothing here.

    Worth asserting rather than assuming: if a cohort were event-poor enough for
    resamples to run out of redraws, `n_boot` would silently fall below the
    requested count and the interval would be built from fewer draws than the
    report claims.
    """
    for direction, sizes in recomputed.items():
        for size, arms in sizes.items():
            for rescale, result in arms.items():
                assert result["n_boot"] == N_BOOT, (
                    f"{direction}/{size}/{rescale} kept only "
                    f"{result['n_boot']}/{N_BOOT} draws"
                )
                assert result["verdict"] == "excludes"
