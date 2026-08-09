"""Tests for the loader, aimed at the ways it could go wrong quietly.

Every case here is a defect that would still produce a fitted model and a
plausible C-index: a gene collapsed to the wrong probe, a death recorded as a
censored observation, a matrix logged twice. Loud failures need no tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prognostic import data as D


def write_expr(path, genes, values, samples=("S1", "S2", "S3")):
    """Write a cBioPortal-shaped expression file: gene, entrez, then samples."""
    frame = pd.DataFrame(values, columns=list(samples))
    frame.insert(0, "Entrez_Gene_Id", range(1, len(genes) + 1))
    frame.insert(0, "Hugo_Symbol", list(genes))
    frame.to_csv(path, sep="\t", index=False)
    return path


# Values that sit in the window `_check_scale` expects of a log-scale matrix.
LOGGED = [12.0, 11.0, 13.0]


class TestExpressionCleaning:
    def test_unmapped_symbols_are_dropped(self, tmp_path):
        p = write_expr(
            tmp_path / "e.txt",
            ["BRCA1", "?", "", "TP53"],
            [LOGGED, LOGGED, LOGGED, LOGGED],
        )
        out = D._read_expression(p, log_transform=False)
        assert list(out.columns) == ["BRCA1", "TP53"]

    def test_rows_with_missing_values_are_dropped_not_imputed(self, tmp_path):
        p = write_expr(
            tmp_path / "e.txt",
            ["BRCA1", "TP53"],
            [[12.0, np.nan, 13.0], LOGGED],
        )
        out = D._read_expression(p, log_transform=False)
        assert list(out.columns) == ["TP53"]
        assert not out.isna().any().any()

    def test_duplicate_symbol_keeps_highest_mean_not_first_row(self, tmp_path):
        """The low-mean probe comes first in the file; it must lose anyway.

        Keeping whichever row appears first would make every downstream
        result depend on file order, and would silently change if cBioPortal
        reordered a study.
        """
        p = write_expr(
            tmp_path / "e.txt",
            ["MYC", "MYC"],
            [[9.0, 9.0, 9.0], [13.0, 13.0, 13.0]],
        )
        out = D._read_expression(p, log_transform=False)
        assert out.shape[1] == 1
        assert out["MYC"].tolist() == [13.0, 13.0, 13.0]

    def test_duplicate_collapse_is_order_independent(self, tmp_path):
        a = write_expr(
            tmp_path / "a.txt", ["MYC", "MYC"], [[9.0] * 3, [13.0] * 3]
        )
        b = write_expr(
            tmp_path / "b.txt", ["MYC", "MYC"], [[13.0] * 3, [9.0] * 3]
        )
        left = D._read_expression(a, log_transform=False)
        right = D._read_expression(b, log_transform=False)
        pd.testing.assert_frame_equal(left, right)

    def test_matrix_is_transposed_to_samples_by_genes(self, tmp_path):
        p = write_expr(tmp_path / "e.txt", ["BRCA1", "TP53"], [LOGGED, LOGGED])
        out = D._read_expression(p, log_transform=False)
        assert out.shape == (3, 2)
        assert out.index.tolist() == ["S1", "S2", "S3"]

    def test_genes_are_sorted_so_two_cohorts_share_an_axis(self, tmp_path):
        p = write_expr(tmp_path / "e.txt", ["TP53", "BRCA1"], [LOGGED, LOGGED])
        out = D._read_expression(p, log_transform=False)
        assert list(out.columns) == ["BRCA1", "TP53"]


class TestScaleGuard:
    def test_linear_counts_are_logged(self, tmp_path):
        p = write_expr(tmp_path / "e.txt", ["BRCA1"], [[8191.0, 8191.0, 8191.0]])
        out = D._read_expression(p, log_transform=True)
        assert out["BRCA1"].iloc[0] == pytest.approx(13.0, abs=0.01)

    def test_logging_an_already_logged_matrix_is_caught(self, tmp_path):
        """The double-log failure: values collapse, nothing raises on its own."""
        p = write_expr(tmp_path / "e.txt", ["BRCA1"], [LOGGED])
        with pytest.raises(ValueError, match="99th percentile"):
            D._read_expression(p, log_transform=True)

    def test_forgetting_to_log_raw_counts_is_caught(self, tmp_path):
        p = write_expr(tmp_path / "e.txt", ["BRCA1"], [[8191.0] * 3])
        with pytest.raises(ValueError, match="99th percentile"):
            D._read_expression(p, log_transform=False)

    def test_negative_values_refuse_the_log(self, tmp_path):
        p = write_expr(tmp_path / "e.txt", ["BRCA1"], [[-1.0, 5.0, 5.0]])
        with pytest.raises(ValueError, match="negative"):
            D._read_expression(p, log_transform=True)


def write_clinical(path, rows):
    """cBioPortal patient files carry four comment lines before the header."""
    frame = pd.DataFrame(rows)
    with open(path, "w") as handle:
        for _ in range(4):
            handle.write("#meta\n")
        frame.to_csv(handle, sep="\t", index=False)
    return path


class TestClinical:
    def test_status_prefix_becomes_the_event_indicator(self, tmp_path):
        p = write_clinical(
            tmp_path / "c.txt",
            [
                {"PATIENT_ID": "P1", "OS_MONTHS": 10.0, "OS_STATUS": "1:DECEASED"},
                {"PATIENT_ID": "P2", "OS_MONTHS": 20.0, "OS_STATUS": "0:LIVING"},
            ],
        )
        out = D._read_clinical(p)
        assert out.loc["P1", "event"] == 1
        assert out.loc["P2", "event"] == 0

    def test_unrecognised_status_raises_instead_of_becoming_censored(self, tmp_path):
        """Silently censoring an unparsed death biases every estimate down.

        The row count would not change, so nothing downstream could notice.
        """
        p = write_clinical(
            tmp_path / "c.txt",
            [{"PATIENT_ID": "P1", "OS_MONTHS": 10.0, "OS_STATUS": "DECEASED"}],
        )
        with pytest.raises(ValueError, match="unrecognised"):
            D._read_clinical(p)

    def test_missing_survival_time_drops_the_patient(self, tmp_path):
        p = write_clinical(
            tmp_path / "c.txt",
            [
                {"PATIENT_ID": "P1", "OS_MONTHS": "NA", "OS_STATUS": "1:DECEASED"},
                {"PATIENT_ID": "P2", "OS_MONTHS": 20.0, "OS_STATUS": "0:LIVING"},
            ],
        )
        out = D._read_clinical(p)
        assert out.index.tolist() == ["P2"]

    def test_non_positive_time_is_a_data_error_not_an_instant_event(self, tmp_path):
        p = write_clinical(
            tmp_path / "c.txt",
            [
                {"PATIENT_ID": "P1", "OS_MONTHS": 0.0, "OS_STATUS": "1:DECEASED"},
                {"PATIENT_ID": "P2", "OS_MONTHS": 20.0, "OS_STATUS": "0:LIVING"},
            ],
        )
        out = D._read_clinical(p)
        assert out.index.tolist() == ["P2"]


class TestCohortInvariant:
    def test_misaligned_expression_and_clinical_refuse_to_pair(self):
        expr = pd.DataFrame([[1.0]], index=pd.Index(["A"], name="sample_id"))
        clinical = pd.DataFrame(
            {"time": [1.0], "event": [1]}, index=pd.Index(["B"], name="sample_id")
        )
        with pytest.raises(ValueError, match="not aligned"):
            D.Cohort("x", expr, clinical)


class TestSiteLabels:
    def test_tcga_site_comes_from_the_barcode(self, tmp_path):
        ids = pd.Index(["TCGA-BH-A0B3", "TCGA-A2-A0T2"])
        site = D._site_labels("tcga", ids, tmp_path / "unused.txt")
        assert site.tolist() == ["BH", "A2"]
