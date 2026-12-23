# prognostic-optimism

**How much of a prognostic C-index is optimism?**

A gene expression signature that predicts survival is usually reported as one
number, the C-index: how often the model ranks two patients in the right order.
0.5 is a coin flip and 1.0 is perfect. This project holds the cohort, the model
and the hyperparameters fixed, changes only how the model is validated, and
measures how far the number moves.

- **Choosing genes before splitting the data adds 0.153** to the C-index of a
  100-gene breast cancer signature, even though it still has a held-out test set.
- **Random genes come close.** At 100 genes, 46.2% of random signatures match
  the screened one.
- **Routine clinical variables do better** than the signature in both cohorts.
  Part of that lead is patient age.

Everything is measured on public data (TCGA and METABRIC) and rebuilt by the
steps in [Reproducing](#reproducing).

## The headline

One ridge-penalised Cox model on a 100-gene signature, TCGA breast cancer,
overall survival, 25 repeated splits.

| Protocol | C-index | What it corresponds to |
|---|---|---|
| apparent | **0.829** | select, fit and score on the same samples |
| split, screened on everything | **0.761** [0.688, 0.833] | a held-out test set, but the genes were chosen using it |
| screened inside training only | **0.608** [0.509, 0.705] | the honest version of the same analysis |
| and no source site on both sides | **0.605** [0.522, 0.702] | additionally keeping each hospital on one side |

![Four validation protocols](reports/figures/01-protocols-light.png)

The second row is the one to worry about. It looks like a correct analysis, but
the test samples already helped decide which genes would be used.

**How to read the intervals.** Unless stated otherwise, a bracket is the 2.5th
to 97.5th percentile over repeated random splits. The test sets overlap, so
this shows how much the result depends on the split. It is not a confidence
interval, and "excludes zero" below is not a significance test. External
validation is the exception: those intervals come from resampling patients.

The honest 100-gene TCGA score appears as both 0.608 and 0.599 in this
document. The first averages 25 splits. The second averages the first 10
(external validation) or the first 5 (random signatures).

## Random genes do almost as well

Venet, Dumont and Detours reported in 2011 that most random gene expression
signatures are significantly associated with breast cancer outcome. The control
is rerun here against an honestly validated signature: 500 random signatures
per length, 100 on each of five splits, same model, same gene pool. The genes
are picked without looking at survival; their weights are still fitted to it.

| Genes | Screened signature | Random signatures | Random beating a coin flip | Random matching the screened one |
|---|---|---|---|---|
| 10 | 0.561 | 0.526 [0.387, 0.661] | 66% | **33.8%** |
| 50 | 0.578 | 0.567 [0.435, 0.692] | 84% | **45.6%** |
| 100 | 0.599 | 0.591 [0.469, 0.707] | **93%** | **46.2%** |

![Random signatures against the screened one](reports/figures/02-random-signatures-light.png)

The last column compares all 500 random scores with the average screened score.
Comparing within each split instead gives 40.0% at 100 genes, ranging from 12%
to 94% across the five splits. The exact share is therefore uncertain, but a
genome-wide screen of 15,113 candidates clearly buys little here. "Our
signature separates survival curves" is weak evidence for a signature when most
random ones do too.

## Longer signatures mostly buy optimism

Going from 10 genes to 100 adds **0.103** to the apparent score and **0.038**
to the honest one.

## Source site: no measurable effect

Source site looked like the obvious confounder. Across the 16 TCGA tissue
source sites with at least 20 cases, the event rate runs from **0.0% to 53.4%**
and median follow-up from **1 to 101 months**. A model that learned which site
a sample came from could score well on a random split for the wrong reason.

Forbidding any site from appearing on both sides changes the mean by **0.003**,
against a standard deviation of 0.058 between splits. That is no evidence of a
site effect, but this design could not detect a small one.

## External validation depends on the direction

100-gene signature. The external intervals resample patients in the evaluation
cohort.

| | Internal honest | External, native scale | External, cohort z-score |
|---|---|---|---|
| TCGA → METABRIC | 0.599 | 0.546 [0.528, 0.564] | 0.560 [0.542, 0.578] |
| METABRIC → TCGA | 0.614 | **0.666** [0.613, 0.716] | 0.644 [0.587, 0.695] |

![External validation in both directions](reports/figures/03-external-light.png)

**TCGA → METABRIC loses discrimination at 100 genes**, from 0.599 to 0.546, or
to 0.560 after rescaling. At 10 and 50 genes the external score is not below
the internal one.

**METABRIC → TCGA does not lose any.** It scores higher than METABRIC's own
internal number. That does not make it a better model. A C-index is not directly
comparable between cohorts, because it is computed over the pairs that
censoring leaves comparable, and the cohorts differ: TCGA has 14.1% events and
a median observation time of 28 months, METABRIC 57.8% and 116 months. The same
caution applies to the drop in the other direction.

**Signature length has no consistent effect on transfer.** With cohort
z-scores, TCGA → METABRIC goes 0.565, 0.580, 0.560 at 10, 50 and 100 genes,
while METABRIC → TCGA goes 0.616, 0.625, 0.644.

**Cross-platform rescaling moves the score by 0.001 to 0.022.** The larger
shifts are at 100 genes and go in opposite directions in the two cohorts, so
rescaling is neither a reliable gain nor negligible.

## Calibration: the external model's risks are too spread out

Discrimination asks whether patients are ranked correctly. Calibration asks
whether the predicted probabilities are true. Both models below are evaluated
in METABRIC: one trained on 70% of METABRIC and tested on the other 30% (a
single split), one trained on all of TCGA.

![Calibration](reports/figures/04-calibration-light.png)

**At five years**, with quintiles of predicted risk against Kaplan-Meier
observed risk:

| | Lowest quintile, predicted → observed | Highest quintile, predicted → observed | Worst gap |
|---|---|---|---|
| internal | 0.089 → 0.144 [0.092, 0.222] | 0.360 → 0.441 [0.357, 0.535] | 0.081 |
| external | 0.070 → 0.163 [0.130, 0.204] | 0.386 → 0.338 [0.293, 0.387] | 0.094 |

The external model understates risk for the patients it calls safest and
overstates it for those it calls most at risk. Its worst gap is close to the
internal model's, so at this horizon transfer did not clearly make calibration
worse. The internal model understates risk at both ends.

**Why five years, and what changed.** This analysis was first run at ten years.
Only the evaluation cohort's follow-up had been checked. TCGA, which trains the
external model, supports 66 months (the longest horizon with a fifth of
patients still at risk), and only 3.9% of its patients are still at risk at 120
months. Five years was made primary after that was noticed and with the
ten-year results already known. It was not a pre-planned choice.

**At ten years, as an extrapolation**, the external model predicts 0.802 in its
top quintile where the observed risk is 0.533 [0.483, 0.584], and its worst gap
is 0.269. The internal model, whose training data do reach ten years, has a
worst gap of 0.065. The large external error should not be read as a failure of
transfer alone, because the model is predicting past its own follow-up.

### Does acting on it beat treating everyone?

![Decision curve](reports/figures/05-decision-curve-light.png)

Net benefit at five years, against treating everyone and treating nobody. A
model has to beat **both**: at high thresholds treating everyone does harm, and
a model can beat that while still doing worse than nothing.

| Model | Beats both | At thresholds | Largest gain |
|---|---|---|---|
| internal (METABRIC held out) | 9 / 14 | 0.15 to 0.55, every step | 0.053 |
| external (TCGA → METABRIC) | 3 / 14 | 0.20, 0.25 and 0.30 | 0.023 |

For the internal model the gain above a threshold of 0.35 is under 0.002, with
fewer than 5% of patients flagged. In the ten-year extrapolation the external
model also wins at 3 of 14 thresholds, but at 0.05, 0.40 and 0.45, which are not
adjacent and do not form a useful range.

## Routine clinical variables do better, partly because of age

These variables are recorded before any sequencing. The cohorts do not record
the same ones, so the baselines differ:

| Cohort | Covariates in the clinical model |
|---|---|
| TCGA | age, AJCC stage, T stage, N stage |
| METABRIC | age, grade, tumour size, positive nodes, ER status |

The endpoint is death from any cause, which age predicts whatever the tumour
does. Two arms separate it out. All arms use the honest protocol and the same
25 splits.

![Clinical baseline](reports/figures/06-clinical-baseline-light.png)

| | Clinical | Clinical, no age | Age alone | NPI | 100-gene signature | Clinical + signature |
|---|---|---|---|---|---|---|
| TCGA | **0.728** | 0.677 | 0.633 | -- | 0.608 | 0.674 |
| METABRIC | **0.656** | 0.642 | 0.588 | 0.635 | 0.617 | 0.667 |

Differences within the same split:

| | TCGA | METABRIC |
|---|---|---|
| signature − clinical | **−0.120** [−0.253, −0.026] | **−0.039** [−0.061, −0.010] |
| signature − clinical without age | −0.069 [−0.208, +0.029] | **−0.025** [−0.051, −0.003] |
| signature − age alone | −0.025 [−0.150, +0.065] | +0.029 [−0.001, +0.060] |
| clinical − clinical without age | +0.050 [−0.002, +0.095] | +0.014 [−0.011, +0.049] |
| (clinical + signature) − clinical | −0.053 [−0.149, +0.039] | +0.011 [−0.006, +0.026] |

- **With age, the clinical model beats the signature in both cohorts.**
- **Without age, the lead shrinks** from 0.120 to 0.069 in TCGA and from 0.039
  to 0.025 in METABRIC. It still holds across nearly all splits in METABRIC. In
  TCGA the range includes zero, so there the clinical advantage is not
  established once age is removed.
- **Age is not the whole baseline.** Age alone is well below the full clinical
  model in both cohorts. It scores about as well as the signature: slightly
  above it in TCGA, slightly below in METABRIC, and both ranges include zero.
- **No gain from adding the signature was established.** The test is not
  definitive: the combined model puts a few clinical variables and 100 genes
  under one untuned ridge penalty, which may explain why it does worse than the
  clinical variables alone in TCGA.

The **Nottingham Prognostic Index** (NPI) combines tumour size, nodal status and
grade, and does not include age. The signature does not beat it in METABRIC
(−0.018 [−0.049, +0.007]).

## Second disease: the same order, different sizes

The protocol comparison repeated in lung adenocarcinoma (TCGA LUAD, 497
patients, 180 deaths, same platform and pipeline).

![Two diseases](reports/figures/07-two-diseases-light.png)

| 100-gene signature | Breast | Lung |
|---|---|---|
| apparent | 0.829 | 0.777 |
| split, screened on everything | 0.761 | 0.659 |
| screened inside training only | 0.608 | 0.598 |
| **selection leak** | **+0.153** | **+0.061** |
| apparent − honest | +0.221 | +0.179 |

The leak appears in both and is two and a half times larger in breast, so 0.153
is not a general correction factor. In lung the honest score does not improve
with length, 0.614 at ten genes and 0.598 at a hundred, while the apparent
score climbs from 0.687 to 0.777.

Share of random signatures matching the screened one:

| Genes | Breast | Lung |
|---|---|---|
| 10 | 33.8% | **15.0%** |
| 50 | 45.6% | 34.0% |
| 100 | 46.2% | **50.6%** |

In both cancers, screening separates itself from random choice more at ten
genes than at a hundred. These shares rest on five splits each.

## The cohorts

| | Samples | Genes | Events (OS) | Event rate | Median observation time |
|---|---|---|---|---|---|
| TCGA BRCA PanCancer Atlas | 1069 | 17,134 shared | 151 | 14.1% | 28.0 months |
| METABRIC | 1979 | 17,134 shared | 1143 | 57.8% | 116.5 months |

TCGA is RSEM from RNA-seq, METABRIC is Illumina HT-12 microarray. Median
observation time is taken over all patients, whether they died or were censored.

**Overall survival is the endpoint** because it is the only one large enough and
present in both cohorts. TCGA has 151 OS events against 84 for disease-free and
83 for disease-specific survival, and relapse-free survival exists in METABRIC
alone.

**TCGA is small for this task.** At the usual ten events per predictor, 151
deaths support about fifteen predictors, not a hundred. The honest interval of
0.509 to 0.705 means a single split landing at 0.70 is neither surprising nor
evidence. METABRIC has 7.6 times the events and a much narrower honest range,
0.598 to 0.636 over 10 splits, around a similar score of 0.614. Whether more
patients would raise the TCGA score is not tested here; that needs a learning
curve within one cohort.

## Method notes

**The screen is a score test, not a fitted model.** The honest protocol
re-screens every gene inside every training fold, so fitting a Cox model per
gene would be too slow. The Cox score statistic at beta = 0 needs no optimiser:
sorted by time, every risk set is a suffix, and all genes reduce to two reverse
cumulative sums. For a binary covariate it equals the log-rank test, which the
tests check against an independent implementation.

**An unsupervised expression filter runs first, identically for every
protocol.** It looks at no outcome. It drops 21 of the 100 top-ranked genes from
an unfiltered screen, which are detected in under a fifth of samples, where one
early death can produce an extreme statistic. The largest |z| falls from 7.21 to
5.26. The threshold only makes sense for RNA-seq, so cross-cohort work takes the
gene set from TCGA and applies it to both.

**Cohorts keep their native scales in the loader.** Making them comparable is a
modelling choice, so rescaling is a named condition in the results.
Within one cohort, standardising with the test set's own statistics is a leak
and is never done.

**Repeated gene symbols collapse to the probe with the highest mean**, so the
result does not depend on row order in the source file.

**Calibration and net benefit use Kaplan-Meier, not raw counts.** A censored
patient is not a survivor. Horizons are limited by follow-up in both the
training and the evaluation cohort.

**Missing clinical values are filled with the cohort median**, without using the
outcome. METABRIC spells its ER-positive level `Positve`; both spellings are
accepted, and unrecognised values count as missing rather than negative.

## A checklist computed from the results

TRIPOD asks authors to confirm that each item was reported. That does not catch
an item that was reported and wrong. `prognostic/audit.py` turns the topics into
quantities with rules: supply the evidence and it computes the verdicts. An item
without evidence is "not assessable", never a pass.

Run on this project's own model, trained on TCGA and checked in METABRIC:

**5 pass, 7 flagged, 0 not assessable, of 12 items.** The full report is in
[AUDIT.md](AUDIT.md). Selected rows:

| | Question | Verdict | Measured |
|---|---|---|---|
| S2 | 10 events per candidate the model could have chosen? | **flag** | 0.0100 |
| A1 | Is the score unaffected by selecting before the split? | **flag** | +0.153 C-index |
| A3 | Does it beat a null model of the same size? | **flag** | 46.2% of random models match it |
| R2 | Are the predicted probabilities calibrated? | pass | worst bin off by 0.094 |
| U2 | Does it improve on the predictors that are already free? | **flag** | -0.053 [-0.149, +0.039] C-index |
| E1 | Are the cohorts comparable enough to compare a C-index? | **flag** | event rates differ by 43.6% |

R2 passes narrowly, against a limit of 0.10. It and F1, the follow-up item, were
flagged at ten years and pass at five. The horizon changed, not the model. U2
uses the TCGA comparison because the audited model was developed there; it
passes only if the whole range is above zero. S2 applies the ten-events rule to
all 15,113 screened genes, since selection is where the degrees of freedom are
spent.

The thresholds are judgement calls and sit in one file. `Evidence` is a flat set
of numbers, so the checklist can be run on an analysis from another codebase.

## Reproducing

Needs Python 3.9 or newer, `git`, `make` and `curl`.

```bash
make install     # .venv with everything, including the pinned notproven commit
make test        # needs no data; tests that do are skipped
make data        # about 1 GB from cBioPortal, then builds the aligned cache
make all         # every experiment, the audit, then the figures
```

If `python3` is older than 3.9, name another one: `make install
PYTHON=python3.12`. `make all` also downloads the lung cohort, about another
1 GB. `make test-published` recomputes the external-validation intervals from
the cohorts and compares every field with the committed file.

pandas is held below 3 because lifelines requires it. Every figure in this README with three
decimals is checked against `reports/*.json` by the test suite.

cBioPortal's old `cbioportal-datahub.s3.amazonaws.com` paths return
`AccessDenied`. The working host is `datahub.assets.cbioportal.org`.

## Limitations and next steps

- Two cancers show the same ordering with leaks of 0.153 and 0.061. That is not
  enough to say what the size depends on
- Only overall survival is studied. Endpoints closer to the tumour would be
  less driven by age
- Internal calibration and net benefit use one split, and net benefit has no
  interval
- The clinical and gene variables share one untuned penalty in the combined model
- No published signature is evaluated, only signatures built by the usual recipe
- C-index is Harrell's, which depends on the censoring pattern. Uno's version
  would be a useful check

## Licence, data and citations

The code is under the [MIT licence](LICENSE). It does not cover the data, which
are not redistributed here. `make data` downloads them from the
[cBioPortal datahub](https://github.com/cBioPortal/datahub):

| Study | Terms stated in the download |
|---|---|
| [METABRIC](https://www.cbioportal.org/study/summary?id=brca_metabric) | [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/): attribute public use, share adapted databases under the same licence |
| [TCGA BRCA](https://www.cbioportal.org/study/summary?id=brca_tcga_pan_can_atlas_2018) and [TCGA LUAD](https://www.cbioportal.org/study/summary?id=luad_tcga_pan_can_atlas_2018), PanCancer Atlas | Broad Institute GDAC TCGA Analysis Pipeline License |

METABRIC results here are produced from the METABRIC study as distributed by
cBioPortal, made available under the ODbL. The TCGA results are in whole or part
based upon data generated by the
[TCGA Research Network](https://www.cancer.gov/tcga).

**METABRIC**
- Curtis C, et al. The genomic and transcriptomic architecture of 2,000 breast
  tumours reveals novel subgroups. *Nature* 2012;486:346-352.
  [doi](https://doi.org/10.1038/nature10983)
- Pereira B, et al. The somatic mutation profiles of 2,433 breast cancers refine
  their genomic and transcriptomic landscapes. *Nat Commun* 2016;7:11479.
  [doi](https://doi.org/10.1038/ncomms11479)
- Rueda OM, et al. Dynamics of breast-cancer relapse reveal late-recurring
  ER-positive genomic subgroups. *Nature* 2019;567:399-404.
  [doi](https://doi.org/10.1038/s41586-019-1007-8)

**TCGA PanCancer Atlas**
- Hoadley KA, et al. Cell-of-origin patterns dominate the molecular
  classification of 10,000 tumors from 33 types of cancer. *Cell*
  2018;173:291-304. [doi](https://doi.org/10.1016/j.cell.2018.03.022)
- Liu J, et al. An integrated TCGA pan-cancer clinical data resource to drive
  high-quality survival outcome analytics. *Cell* 2018;173:400-416.
  [doi](https://doi.org/10.1016/j.cell.2018.02.052)

**cBioPortal**
- Cerami E, et al. The cBio Cancer Genomics Portal: an open platform for
  exploring multidimensional cancer genomics data. *Cancer Discov*
  2012;2:401-404. [doi](https://doi.org/10.1158/2159-8290.CD-12-0095)
- Gao J, et al. Integrative analysis of complex cancer genomics and clinical
  profiles using the cBioPortal. *Sci Signal* 2013;6:pl1.
  [doi](https://doi.org/10.1126/scisignal.2004088)
- de Bruijn I, et al. Analysis and visualization of longitudinal genomic and
  clinical data from the AACR Project GENIE Biopharma Collaborative in
  cBioPortal. *Cancer Res* 2023;83:3861-3867.
  [doi](https://doi.org/10.1158/0008-5472.CAN-23-0816)

**Random signatures**
- Venet D, Dumont JE, Detours V. Most random gene expression signatures are
  significantly associated with breast cancer outcome. *PLoS Comput Biol*
  2011;7:e1002240. [doi](https://doi.org/10.1371/journal.pcbi.1002240)
