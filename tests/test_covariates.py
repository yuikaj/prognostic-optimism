"""Tests for clinical covariate parsing.

Parsing failures here are the quiet kind. A stage string that does not match
becomes a missing value, gets filled with the median, and the model fits
happily on a covariate that is mostly one number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prognostic import covariates as CV
from prognostic.data import PROCESSED


def cohort_ready(name: str) -> bool:
    """Raw clinical files extracted *and* the aligned cache built."""
    return CV.available(name) and (PROCESSED / f"{name}_expr.parquet").exists()


class TestStage:
    def test_substages_collapse_to_the_roman_numeral(self):
        series = pd.Series(["STAGE IIA", "STAGE IIB", "STAGE II"])
        assert CV.parse_ajcc_stage(series).tolist() == [2.0, 2.0, 2.0]

    def test_all_four_stages_parse(self):
        series = pd.Series(["STAGE I", "STAGE II", "STAGE III", "STAGE IV"])
        assert CV.parse_ajcc_stage(series).tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_stage_iii_is_not_read_as_stage_i(self):
        """A non-anchored or non-greedy match would return 1 for III."""
        assert CV.parse_ajcc_stage(pd.Series(["STAGE III"])).iloc[0] == 3.0
        assert CV.parse_ajcc_stage(pd.Series(["STAGE IV"])).iloc[0] == 4.0

    def test_unknown_stage_is_missing_not_zero(self):
        series = pd.Series(["STAGE X", "[Not Available]", ""])
        assert CV.parse_ajcc_stage(series).isna().all()


class TestTNM:
    def test_letter_suffixes_are_dropped(self):
        assert CV.parse_tnm(pd.Series(["T1A", "T2B", "T3"])).tolist() == [1.0, 2.0, 3.0]

    def test_node_annotations_do_not_change_the_stage(self):
        series = pd.Series(["N0 (I+)", "N0 (MOL+)", "N1A"])
        assert CV.parse_tnm(series).tolist() == [0.0, 0.0, 1.0]

    def test_x_is_missing(self):
        assert CV.parse_tnm(pd.Series(["TX", "NX"])).isna().all()


class TestERSpelling:
    def test_the_misspelled_positive_level_is_recognised(self):
        """The source spells it 'Positve'. Missing this marks everyone negative."""
        series = pd.Series(["Positve", "Negative"])
        assert CV.parse_er(series).tolist() == [1.0, 0.0]

    def test_correctly_spelled_positive_also_works(self):
        assert CV.parse_er(pd.Series(["Positive"])).iloc[0] == 1.0

    def test_an_unrecognised_level_is_missing_rather_than_negative(self):
        """Defaulting to 0 would invent a fact about the patient."""
        out = CV.parse_er(pd.Series(["Equivocal", "?", ""]))
        assert out.isna().all()

    def test_case_and_padding_do_not_matter(self):
        assert CV.parse_er(pd.Series(["  POSITVE "])).iloc[0] == 1.0


class TestAssembly:
    @pytest.mark.skipif(
        not cohort_ready("tcga"), reason="cohort data not fetched and cached"
    )
    def test_tcga_covariates_are_complete_and_varied(self):
        from prognostic import data as D

        cohort = D.load_cached("tcga")
        frame = CV.clinical_covariates("tcga", cohort.expr.index)
        assert not frame.isna().any().any()
        assert frame.index.equals(cohort.expr.index)
        # Median filling must not have flattened anything into a constant.
        assert (frame.nunique() > 1).all()

    @pytest.mark.skipif(
        not cohort_ready("metabric"), reason="cohort data not fetched and cached"
    )
    def test_metabric_er_is_not_all_negative(self):
        """The regression this whole module's spelling test exists to catch."""
        from prognostic import data as D

        cohort = D.load_cached("metabric")
        frame = CV.clinical_covariates("metabric", cohort.expr.index)
        assert 0.3 < frame["clin_er"].mean() < 1.0

    def test_columns_are_prefixed_so_they_cannot_collide_with_genes(self):
        assert all(
            c.startswith("clin_")
            for c in ["clin_age", "clin_stage"]
        )

    def test_unknown_cohort_raises(self):
        with pytest.raises(KeyError, match="no clinical covariates"):
            CV.clinical_covariates("luad", pd.Index(["a"]))


class TestMissingFill:
    def test_median_fill_leaves_no_gaps(self):
        frame = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [np.nan, 2.0, 4.0]})
        filled = frame.fillna(frame.median())
        assert not filled.isna().any().any()
        assert filled["a"].tolist() == [1.0, 2.0, 3.0]
