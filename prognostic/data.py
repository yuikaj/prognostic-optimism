"""Load and align the two breast cancer cohorts.

Both cohorts come from cBioPortal's datahub as study tarballs. The two
expression matrices are on different platforms -- TCGA is RSEM from RNA-seq,
METABRIC is Illumina HT-12 microarray intensity -- which is the central
methodological problem of this project rather than an inconvenience to
paper over. This module puts them on a common gene axis and a common
survival encoding, and does *not* attempt to make their values comparable;
that decision belongs to whoever fits a model, and is made explicit there.

Measured facts about the raw files (2026-08-09), which the parsing below
depends on and the tests pin down:

  TCGA      1082 samples x 20531 rows, all barcodes end in -01 (primary
            tumour), no patient contributes two samples, no missing values,
            13 rows carry an empty or '?' gene symbol, 7 symbols repeat.
  METABRIC  1980 samples x 20603 rows, sample ids are already patient ids,
            11 rows carry missing values, 199 symbols repeat.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

# The survival endpoint. Chosen after counting events in every candidate:
# TCGA has 151 OS events but only 84 DFS and 83 DSS, and RFS exists in
# METABRIC alone. OS is the only endpoint that is both large enough on the
# TCGA side and present on both sides.
ENDPOINT = "OS"

COHORTS = {
    "tcga": {
        "dir": "brca_tcga_pan_can_atlas_2018",
        "expr": "data_mrna_seq_v2_rsem.txt",
        # TCGA columns are sample barcodes, not patient ids, and carry the
        # source site in their second field. Both facts drive parsing, so
        # they are declared here rather than inferred from the cohort's name.
        "tcga_barcodes": True,
        # RSEM values are counts on a linear scale spanning several orders of
        # magnitude; every downstream model assumes something roughly
        # symmetric, so they are log transformed on load.
        "log_transform": True,
    },
    "metabric": {
        "dir": "brca_metabric",
        "expr": "data_mrna_illumina_microarray.txt",
        "tcga_barcodes": False,
        # Microarray intensities are already log scale. Transforming again
        # would silently flatten the matrix rather than fail, which is why
        # `_check_scale` runs on every load.
        "log_transform": False,
    },
    # A second disease, to see whether the findings are about validation
    # protocols or about breast cancer. Same platform and pipeline as the
    # first cohort, which is what makes the comparison interpretable.
    "luad": {
        "dir": "luad_tcga_pan_can_atlas_2018",
        "expr": "data_mrna_seq_v2_rsem.txt",
        "tcga_barcodes": True,
        "log_transform": True,
    },
}


@dataclass(frozen=True)
class Cohort:
    """One cohort: expression as samples x genes, clinical indexed to match."""

    name: str
    expr: pd.DataFrame  # index = sample id, columns = HUGO symbol
    clinical: pd.DataFrame  # index = sample id; time, event, site
    # Samples that had expression measured but no usable survival record.
    # Recorded rather than recomputed because it is the participant flow, and
    # a reader cannot reconstruct it from the analysed cohort alone.
    n_dropped: int = 0

    def __post_init__(self) -> None:
        if not self.expr.index.equals(self.clinical.index):
            raise ValueError(
                f"{self.name}: expression and clinical rows are not aligned"
            )

    @property
    def n_events(self) -> int:
        return int(self.clinical["event"].sum())

    def __repr__(self) -> str:  # pragma: no cover - display only
        n, g = self.expr.shape
        return (
            f"<Cohort {self.name}: {n} samples x {g} genes, "
            f"{self.n_events} events ({self.n_events / n:.1%})>"
        )


def _as_text(series: pd.Series) -> pd.Series:
    """Stripped strings, with every missing value as the empty string.

    `astype(str)` alone turns a missing value into the text "nan" on pandas 2
    and leaves it missing on pandas 3. A filter written against either one
    silently does nothing on the other, so missingness is resolved first and
    callers only ever compare against "".
    """
    present = series.notna()
    return series.astype(object).where(present, "").astype(str).str.strip()


def _read_expression(path: Path, log_transform: bool) -> pd.DataFrame:
    """Read a cBioPortal expression matrix into samples x genes.

    Three cleaning steps, each answering a defect measured in the raw file:

    1. Rows whose HUGO symbol is empty or '?' are dropped. They cannot be
       matched across platforms, so keeping them would only inflate the gene
       count.
    2. Rows with any missing value are dropped. Imputing 11 microarray probes
       would be a modelling decision smuggled into a loader.
    3. Repeated symbols are collapsed to the row with the highest mean, the
       usual convention for multi-probe genes. Collapsing deterministically
       matters: taking whichever row pandas happens to see first would make
       every downstream result depend on file order.
    """
    frame = pd.read_csv(
        path, sep="\t", low_memory=False, na_values=["", "NA", "NaN"]
    )
    frame = frame.drop(columns=["Entrez_Gene_Id"], errors="ignore")
    frame = frame.rename(columns={frame.columns[0]: "gene"})

    frame["gene"] = _as_text(frame["gene"])
    frame = frame[~frame["gene"].isin(["", "?", "nan"])]

    values = frame.drop(columns="gene").astype("float32")
    keep = values.notna().all(axis=1)
    frame, values = frame[keep], values[keep]

    order = values.mean(axis=1).sort_values(ascending=False).index
    frame = frame.loc[order]
    values = values.loc[order]
    first = ~frame["gene"].duplicated(keep="first")
    frame, values = frame[first], values[first]

    values.index = pd.Index(frame["gene"].to_numpy(), name="gene")
    matrix = values.T  # samples x genes
    matrix.index.name = "sample_id"

    if log_transform:
        if (matrix.to_numpy() < 0).any():
            raise ValueError(f"{path.name}: negative values cannot be log scaled")
        matrix = np.log2(matrix + 1.0).astype("float32")

    _check_scale(matrix, path.name)
    return matrix.sort_index(axis=1)


def _check_scale(matrix: pd.DataFrame, label: str) -> None:
    """Guard against the double-log failure, which is silent rather than loud.

    Measured 99th percentiles: TCGA after log2 is 13.38, METABRIC as shipped is
    11.80, and raw RSEM is 10658. Logging either matrix a second time would put
    it at 3.85. The window below separates all three cases with room to spare.
    A double-logged matrix collapses towards zero and still fits every model,
    just worse -- exactly the defect a coverage-driven test suite would miss.
    """
    top = float(np.nanpercentile(matrix.to_numpy(), 99))
    if not 8.0 < top < 25.0:
        raise ValueError(
            f"{label}: 99th percentile is {top:.2f}, outside the range expected "
            "of a log-scale expression matrix (measured: 13.38 for TCGA, 11.80 "
            "for METABRIC). Check the log_transform flag."
        )


def _read_clinical(path: Path) -> pd.DataFrame:
    """Read a cBioPortal patient file, keeping only OS time and status.

    The first four lines are comment metadata; the fifth is the header.
    Status is encoded as '0:LIVING' / '1:DECEASED', so the event indicator is
    the integer prefix. Anything that does not parse raises rather than
    silently becoming a censored observation, which would bias every estimate
    downwards without changing a single row count.
    """
    frame = pd.read_csv(path, sep="\t", comment="#", low_memory=False)
    frame = frame.set_index("PATIENT_ID")

    time = pd.to_numeric(frame[f"{ENDPOINT}_MONTHS"], errors="coerce")
    raw_status = _as_text(frame[f"{ENDPOINT}_STATUS"])

    parsed = raw_status.str.extract(r"^([01]):", expand=False)
    unparsed = raw_status[parsed.isna() & ~raw_status.isin(["nan", "NA", ""])]
    if not unparsed.empty:
        raise ValueError(
            f"{path.name}: unrecognised {ENDPOINT}_STATUS values "
            f"{sorted(set(unparsed))[:5]}"
        )

    out = pd.DataFrame({"time": time, "event": pd.to_numeric(parsed)})
    out = out.dropna()
    out = out[out["time"] > 0]  # a zero or negative survival time is a data error
    out["event"] = out["event"].astype(int)
    return out


def _site_labels(name: str, sample_ids: pd.Index, clinical_path: Path) -> pd.Series:
    """The grouping variable for site-stratified splitting.

    TCGA barcodes carry the tissue source site in their second field
    (TCGA-<TSS>-<participant>-<sample>), 40 sites across this cohort.
    METABRIC ships an explicit COHORT column with 5 groups. Random splits
    ignore both, which is how a model that has merely learned a batch effect
    passes internal validation.
    """
    if COHORTS[name]["tcga_barcodes"]:
        return pd.Series(
            [sid.split("-")[1] for sid in sample_ids], index=sample_ids, name="site"
        )
    frame = pd.read_csv(clinical_path, sep="\t", comment="#", low_memory=False)
    frame = frame.set_index("PATIENT_ID")
    site = _as_text(frame["COHORT"]).reindex(sample_ids)
    return site.fillna("").replace("", "unknown").rename("site")


def load_cohort(name: str) -> Cohort:
    """Load one cohort with expression and clinical joined on sample id.

    TCGA expression columns are sample barcodes (TCGA-3C-AAAU-01) while the
    clinical file is keyed by patient (TCGA-3C-AAAU), so the barcode is
    truncated before joining. Every barcode in this cohort ends in -01, a
    primary tumour, and no patient appears twice; both are asserted rather
    than assumed, because a metastatic or normal sample slipping in would
    change what the model is predicting without changing its C-index much.
    """
    if name not in COHORTS:
        raise KeyError(f"unknown cohort {name!r}; expected one of {list(COHORTS)}")
    spec = COHORTS[name]
    base = INTERIM / spec["dir"]
    expr = _read_expression(base / spec["expr"], spec["log_transform"])

    non_primary = 0
    if spec["tcga_barcodes"]:
        # Keep primary tumours only. A metastatic or normal sample changes
        # what the model is predicting while barely moving its C-index, so
        # the count is recorded rather than the mismatch merely tolerated.
        primary = pd.Index([sid for sid in expr.index if sid.endswith("-01")])
        non_primary = len(expr.index) - len(primary)
        expr = expr.loc[primary]
        patients = pd.Index([sid.rsplit("-", 1)[0] for sid in expr.index])
        if patients.has_duplicates:
            raise ValueError(f"{name}: a patient contributes more than one sample")
        expr.index = patients
        expr.index.name = "sample_id"

    clinical_path = base / "data_clinical_patient.txt"
    clinical = _read_clinical(clinical_path)

    shared = expr.index.intersection(clinical.index)
    if len(shared) == 0:
        raise ValueError(f"{name}: expression and clinical share no ids")
    dropped = len(expr.index) - len(shared) + non_primary
    expr = expr.loc[shared].sort_index()
    clinical = clinical.loc[shared].sort_index()
    clinical["site"] = _site_labels(name, clinical.index, clinical_path)

    return Cohort(name=name, expr=expr, clinical=clinical, n_dropped=dropped)


def load_aligned() -> tuple[Cohort, Cohort]:
    """Load both cohorts restricted to the genes they share, in one gene order.

    Returned as (tcga, metabric). Values are deliberately left on their native
    platform scales; cross-platform normalisation is a modelling choice made
    where the model is fitted, and reported alongside its effect.
    """
    tcga, metabric = load_cohort("tcga"), load_cohort("metabric")
    genes = tcga.expr.columns.intersection(metabric.expr.columns)
    if len(genes) < 10_000:
        raise ValueError(f"only {len(genes)} shared genes; expected ~17k")
    genes = genes.sort_values()
    return (
        Cohort(tcga.name, tcga.expr[genes], tcga.clinical, tcga.n_dropped),
        Cohort(metabric.name, metabric.expr[genes], metabric.clinical,
               metabric.n_dropped),
    )


def cache_aligned() -> Path:
    """Write the aligned cohorts to data/processed so scripts start in seconds.

    Parsing the two text matrices costs about a minute and 657MB of the read
    is METABRIC alone. Every script downstream wants the same aligned view,
    so it is built once here.
    """
    PROCESSED.mkdir(parents=True, exist_ok=True)
    tcga, metabric = load_aligned()
    for cohort in (tcga, metabric):
        cohort.expr.to_parquet(PROCESSED / f"{cohort.name}_expr.parquet")
        cohort.clinical.to_parquet(PROCESSED / f"{cohort.name}_clinical.parquet")
    (PROCESSED / "provenance.json").write_text(
        json.dumps(
            {c.name: {"n_dropped_no_survival": c.n_dropped} for c in (tcga, metabric)},
            indent=2,
        )
        + "\n"
    )
    return PROCESSED


def cache_cohort(name: str) -> Path:
    """Cache one cohort on its own gene axis.

    `cache_aligned` exists to put the two breast cohorts on a shared axis for
    cross-cohort work. A cohort analysed alone, like the second disease, needs
    no such intersection and should not be silently restricted to another
    study's genes.
    """
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort(name)
    cohort.expr.to_parquet(PROCESSED / f"{cohort.name}_expr.parquet")
    cohort.clinical.to_parquet(PROCESSED / f"{cohort.name}_clinical.parquet")

    provenance_path = PROCESSED / "provenance.json"
    provenance = (
        json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    )
    provenance[cohort.name] = {"n_dropped_no_survival": cohort.n_dropped}
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    return PROCESSED


def load_cached(name: str) -> Cohort:
    """Read a cohort written by `cache_aligned`."""
    expr = pd.read_parquet(PROCESSED / f"{name}_expr.parquet")
    clinical = pd.read_parquet(PROCESSED / f"{name}_clinical.parquet")
    provenance = PROCESSED / "provenance.json"
    dropped = (
        json.loads(provenance.read_text()).get(name, {}).get("n_dropped_no_survival", 0)
        if provenance.exists()
        else 0
    )
    return Cohort(name=name, expr=expr, clinical=clinical, n_dropped=dropped)
