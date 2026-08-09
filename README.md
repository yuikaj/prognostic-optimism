# prognostic-optimism

**How much of a published prognostic C-index is optimism?**

A gene expression signature that predicts survival is reported as one number.
That number is produced by a protocol, and the protocol has more influence on
it than the biology does. This project holds the cohort, the model and the
hyperparameters fixed, changes only *where the genes were selected* and *how
the split was drawn*, and measures what each change is worth.

Everything below is measured on public data and reproducible with `make all`.

## The headline

One ridge-penalised Cox model on a 100-gene signature, TCGA breast cancer,
overall survival, 25 repeated splits. Intervals span the repeats.

| Protocol | C-index | What it corresponds to |
|---|---|---|
| apparent | **0.829** | select, fit and score on the same samples |
| split, screened on everything | **0.761** [0.688, 0.833] | a held-out test set, but the genes were chosen using it |
| screened inside training only | **0.608** [0.509, 0.705] | the honest version of the same analysis |
| and no source site on both sides | **0.605** [0.522, 0.702] | additionally forbidding batch leakage |

![Four validation protocols](reports/figures/01-protocols-light.png)

**Screening genes on all samples before splitting is worth 0.153 of C-index by
itself.** This is the finding that matters, because unlike an apparent number
it comes with a held-out test set attached. The analysis looks correct. The
test samples simply voted, earlier, on which genes would be used.

## Random genes do almost as well

Venet, Dumont and Detours reported in 2011 that most random gene expression
signatures are significantly associated with breast cancer outcome. The
control is rerun here against a *correctly validated* selected signature, on
the same splits, with the same model: 500 random signatures per length, drawn
from the same gene pool, never shown the outcome.

| Genes | Screened signature | Random signatures | Random beating a coin flip | Random matching the screened one |
|---|---|---|---|---|
| 10 | 0.561 | 0.526 [0.387, 0.661] | 66% | **33.8%** |
| 50 | 0.578 | 0.567 [0.435, 0.692] | 84% | **45.6%** |
| 100 | 0.599 | 0.591 [0.469, 0.707] | **93%** | **46.2%** |

![Random signatures against the screened one](reports/figures/02-random-signatures-light.png)

At a hundred genes, a genome-wide screen of 15,113 candidates buys 0.008 of
C-index over picking a hundred genes at random, and **nearly half of random
signatures match it outright**. "Our signature separates survival curves" is
not evidence that the signature is doing anything.

## Longer signatures mostly buy optimism

Going from 10 genes to 100 adds **0.103** to the apparent score and **0.038**
to the honest one. The extra genes are largely being paid for in optimism.

## A negative result that stayed in

Source site looked like the obvious confounder. Across the 16 TCGA tissue
source sites with at least 20 cases, the event rate runs from **0.0% to 53.4%**
and median follow-up from **1 to 101 months**. A model that learned which site
a sample came from would score well on a random split for the wrong reason.

Forbidding any site from appearing on both sides of the split costs **0.003**.

The prediction was wrong, and the corrected reading is cleaner than the
prediction was: what inflates these numbers is the analysis protocol, not the
batch. The site-stratified arm stays in the repository as the control that
found nothing.

## Why the numbers are so easy to believe

TCGA breast cancer carries **151 deaths in 1069 patients**. At the usual ten
events per candidate predictor that supports about **fifteen** predictors,
while signatures published on this cohort routinely carry fifty to two
hundred genes.

The honest interval at a hundred genes spans **0.509 to 0.705**. With this many
events a single split barely distinguishes a model from a coin, so a single
split that lands at 0.70 is neither surprising nor evidence.

## The cohorts

| | Samples | Genes | Events (OS) | Event rate | Median follow-up |
|---|---|---|---|---|---|
| TCGA BRCA PanCancer Atlas | 1069 | 17,134 shared | 151 | 14.1% | 28.0 months |
| METABRIC | 1979 | 17,134 shared | 1143 | 57.8% | 116.5 months |

Both from cBioPortal. TCGA is RSEM from RNA-seq, METABRIC is Illumina HT-12
microarray, and the loader deliberately leaves them on their native scales:
making them numerically comparable is a modelling choice, and burying it in a
loader is how a cross-platform drop gets misattributed to overfitting.

**Overall survival is the endpoint.** Not by preference but by counting: TCGA
has 151 OS events against 84 DFS and 83 DSS, and RFS exists in METABRIC alone.
OS is the only endpoint both large enough and present on both sides.

METABRIC carries **7.6 times** as many events as TCGA, which is why the
external validation has to run in both directions. A drop when validating out
of TCGA confounds overfitting with a training cohort too small to fit
anything.

## Method notes

**The screen is a score test, not a fitted model.** The honest protocol
re-screens every gene inside every training fold, so a per-gene Cox optimiser
would make the experiment unaffordable. What is computed is the Cox score
statistic at beta = 0, which needs no optimiser: sorting by time turns every
risk set into a suffix, so all 17k genes reduce to two reverse cumulative
sums. A genome-wide screen takes **1.9 seconds**. For a binary covariate this
statistic *is* the log-rank test, which is how the tests pin it down against
an independent implementation.

**An unsupervised expression filter runs before all four protocols,
identically.** It consults no outcome, so it cannot leak, and holding it
constant means the protocols differ by one thing only. It is not cosmetic:
**21 of the naive top 100 genes are detected in under a fifth of samples**,
where one early death among a handful of nonzero samples manufactures an
extreme statistic. Filtering drops the largest |z| in the cohort from 7.21 to
5.26.

**Repeats, not a single split.** With 151 events, two seeds can differ by more
than the effect being measured, so every split-based protocol runs 25 times
and the spread is reported next to the mean.

## Reproducing

```bash
make install     # .venv, python 3.9
make data        # ~1GB from cBioPortal, then builds the aligned cache
make test        # 42 tests
make all         # describe + protocols -> reports/*.json
```

The tests target failures that would still produce a fitted model and a
plausible C-index: a death parsed as a censored observation, an expression
matrix logged twice, a gene collapsed to the wrong probe, a test set
standardised with its own statistics, a concordance sign error that returns
1 - c and reads as a weak model rather than a bug.

**Note on the data source.** cBioPortal moved its datahub off S3. The old
`cbioportal-datahub.s3.amazonaws.com` paths now return `AccessDenied` rather
than a 404, which looks like a network fault and is not. The working host is
`datahub.assets.cbioportal.org`.

## Still to build

- External validation in both directions, TCGA to METABRIC and back, with the
  cross-platform normalisation stated and its cost reported separately from
  the overfitting cost
- Calibration curves. Discrimination is not usability: a model at 0.60 with
  badly calibrated probabilities is not a model anyone can act on, and
  calibration is what most papers omit
- Decision curve analysis, so the conclusion lands as "over this threshold
  range the model beats treating everyone" rather than as a statistic
- A reusable validation protocol and a TRIPOD-aligned checklist

## Data

[TCGA BRCA PanCancer Atlas](https://www.cbioportal.org/study/summary?id=brca_tcga_pan_can_atlas_2018)
and [METABRIC](https://www.cbioportal.org/study/summary?id=brca_metabric),
both via cBioPortal. Not redistributed here; `make data` fetches them.

Venet D, Dumont JE, Detours V. *Most random gene expression signatures are
significantly associated with breast cancer outcome.* PLoS Comput Biol, 2011.
