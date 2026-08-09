"""The clinical variables a signature has to beat.

Stage, grade, tumour size and nodal status are recorded for every patient
already, at no cost. A molecular model that does not improve on them has not
earned the assay, and the comparison is the one clinical reviewers ask for
first. It is also the item this project's own reporting audit could not
assess until this module existed.

The two cohorts do not record the same variables, and pretending otherwise
would be worse than saying so:

  TCGA      age, AJCC stage, T stage, N stage
  METABRIC  age, grade, tumour size, positive nodes, ER status, and NPI

NPI is the Nottingham Prognostic Index, a published composite of size, nodal
status and grade that has been in clinical use since the 1980s. It gets its
own single-variable arm, because "beats a model we fitted from the same
clinical variables" is a weaker claim than "beats the index a clinic is
already using".

Missing values are filled with the cohort median. That is a transform on the
predictors alone, consulting no outcome, exactly like the expression filter,
and it is applied identically to every arm.
"""

from __future__ import annotations

import re

import pandas as pd

from prognostic.data import INTERIM

# Values cBioPortal uses for "we do not know", across several conventions.
MISSING = {
    "",
    "na",
    "nan",
    "unknown",
    "[not available]",
    "[unknown]",
    "[not applicable]",
    "[discrepancy]",
    "[not evaluated]",
}

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4}


def _clean(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    return text.mask(text.str.lower().isin(MISSING))


def parse_ajcc_stage(series: pd.Series) -> pd.Series:
    """'STAGE IIA' -> 2. Substages collapse; 'STAGE X' becomes missing.

    Collapsing IIA and IIB into II is a real loss of information and a
    deliberate one: the substages are sparse here, and an ordinal variable
    with eleven thinly populated levels fits noise.
    """
    text = _clean(series).str.upper()
    # No word boundary after the numeral: 'IIA' has no boundary between the
    # last I and the A, so anchoring on one drops every substage into missing
    # and the median fill then hides it. Ordering the alternation longest
    # first is what keeps III from matching as I.
    match = text.str.extract(r"^STAGE\s+(IV|III|II|I)", expand=False)
    return match.map(ROMAN).astype("float64")


def parse_tnm(series: pd.Series) -> pd.Series:
    """'T2A' -> 2, 'N0 (I+)' -> 0, 'NX'/'TX' -> missing."""
    text = _clean(series).str.upper()
    digit = text.str.extract(r"^[TN](\d)", expand=False)
    return pd.to_numeric(digit, errors="coerce")


def parse_er(series: pd.Series) -> pd.Series:
    """ER status to 1/0.

    The source spells the positive level **'Positve'**. A membership test
    against 'Positive', or a `str.contains('Positive')`, silently marks every
    patient ER-negative and still produces a fitted model. Both spellings are
    accepted here and anything else becomes missing rather than negative.
    """
    text = _clean(series).str.lower()
    positive = text.isin({"positive", "positve", "pos", "+"})
    negative = text.isin({"negative", "negatve", "neg", "-"})
    out = pd.Series(float("nan"), index=series.index, dtype="float64")
    out[positive] = 1.0
    out[negative] = 0.0
    return out


def _read(study: str, filename: str) -> pd.DataFrame:
    frame = pd.read_csv(
        INTERIM / study / filename, sep="\t", comment="#", low_memory=False
    )
    return frame.set_index("PATIENT_ID")


def clinical_covariates(cohort: str, index: pd.Index) -> pd.DataFrame:
    """Numeric clinical covariates for `index`, median-filled, prefixed.

    Columns are prefixed `clin_` so a covariate can never collide with a HUGO
    symbol when the two matrices are concatenated for the combined model.
    """
    if cohort == "tcga":
        patient = _read("brca_tcga_pan_can_atlas_2018", "data_clinical_patient.txt")
        out = pd.DataFrame(index=index)
        out["clin_age"] = pd.to_numeric(
            _clean(patient["AGE"]).reindex(index), errors="coerce"
        )
        out["clin_stage"] = parse_ajcc_stage(
            patient["AJCC_PATHOLOGIC_TUMOR_STAGE"]
        ).reindex(index)
        out["clin_t_stage"] = parse_tnm(patient["PATH_T_STAGE"]).reindex(index)
        out["clin_n_stage"] = parse_tnm(patient["PATH_N_STAGE"]).reindex(index)

    elif cohort == "metabric":
        patient = _read("brca_metabric", "data_clinical_patient.txt")
        sample = _read("brca_metabric", "data_clinical_sample.txt")
        out = pd.DataFrame(index=index)
        out["clin_age"] = pd.to_numeric(
            _clean(patient["AGE_AT_DIAGNOSIS"]).reindex(index), errors="coerce"
        )
        out["clin_grade"] = pd.to_numeric(
            _clean(sample["GRADE"]).reindex(index), errors="coerce"
        )
        out["clin_tumour_size"] = pd.to_numeric(
            _clean(sample["TUMOR_SIZE"]).reindex(index), errors="coerce"
        )
        out["clin_positive_nodes"] = pd.to_numeric(
            _clean(patient["LYMPH_NODES_EXAMINED_POSITIVE"]).reindex(index),
            errors="coerce",
        )
        out["clin_er"] = parse_er(patient["ER_IHC"]).reindex(index)

    else:
        raise KeyError(f"no clinical covariates defined for {cohort!r}")

    filled = out.fillna(out.median())
    if filled.isna().any().any():
        empty = filled.columns[filled.isna().all()].tolist()
        raise ValueError(f"{cohort}: no usable values for {empty}")
    return filled


def nottingham_index(index: pd.Index) -> pd.DataFrame:
    """NPI as a one-column frame. METABRIC only; it is not recorded for TCGA."""
    patient = _read("brca_metabric", "data_clinical_patient.txt")
    npi = pd.to_numeric(_clean(patient["NPI"]).reindex(index), errors="coerce")
    return pd.DataFrame({"clin_npi": npi.fillna(npi.median())})


def available(cohort: str) -> bool:
    """Whether the raw clinical files this module needs are still on disk."""
    study = (
        "brca_tcga_pan_can_atlas_2018" if cohort == "tcga" else "brca_metabric"
    )
    needed = ["data_clinical_patient.txt"]
    if cohort == "metabric":
        needed.append("data_clinical_sample.txt")
    return all((INTERIM / study / name).exists() for name in needed)


def describe(frame: pd.DataFrame) -> str:  # pragma: no cover - display only
    return ", ".join(re.sub(r"^clin_", "", c) for c in frame.columns)
