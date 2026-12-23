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

## External validation, the step everyone treats as the hard test, costs nothing

Both directions, 100-gene signature, intervals from resampling patients in the
evaluation cohort.

| | Internal honest | External, native scale | External, cohort z-score |
|---|---|---|---|
| TCGA → METABRIC | 0.599 | 0.546 [0.528, 0.564] | 0.560 [0.542, 0.578] |
| METABRIC → TCGA | 0.614 | **0.666** [0.613, 0.716] | 0.644 [0.587, 0.695] |

![External validation in both directions](reports/figures/03-external-light.png)

Training on the better-powered cohort and validating externally scores
**higher** than that cohort's own honest internal number. Nothing about this
is a triumph, and the reason is the second finding: **a C-index is not
portable between cohorts.** TCGA has 14.1% events and 28 months of median
follow-up, METABRIC has 57.8% and 116 months. Concordance is computed over the
pairs the censoring lets you compare, and those are different pairs in the two
cohorts. An external validation that reports one number and calls it better or
worse than the internal one is comparing two different quantities.

**Cross-platform normalisation is worth between 0.001 and 0.022.** RSEM counts
and microarray intensities share no scale, and correcting for that changes the
ranking almost not at all, because concordance only sees order. This is the
second thing that looked like the obvious problem and was not.

**Longer signatures transfer worse.** TCGA → METABRIC scores 0.580 at 50 genes
and 0.560 at 100, reversing the within-cohort direction. The extra fifty genes
are fitted to one platform.

## Calibration is what did not survive

Discrimination held up externally. The probabilities did not.

![Calibration](reports/figures/04-calibration-light.png)

Quintiles of predicted 10-year risk against Kaplan-Meier observed risk in
METABRIC. The internal model tracks the diagonal: predicted 0.195 to 0.641
against observed 0.240 to 0.621. The external model predicts **0.802** in its
top quintile where the observed risk is **0.533** [0.483, 0.584], and 0.228 in
its bottom quintile where the observed risk is 0.368. It is over-confident at
both ends, and its middle three quintiles are indistinguishable from each
other.

A C-index of 0.560 reads as a modest but successful external validation. The
same model would tell a patient in its top fifth that they have an 80% chance
of dying within ten years when the figure is 53%.

### And does acting on it beat what a clinic can already do?

![Decision curve](reports/figures/05-decision-curve-light.png)

Net benefit against the two free options: treat everyone, or treat nobody. The
bar is beating **both**, because past a high enough threshold treating
everyone becomes actively harmful and a model can "win" there while its own
net benefit is negative.

| Model | Beats treat-all | Beats both | Useful threshold range |
|---|---|---|---|
| internal (METABRIC held out) | 10 / 14 | **9 / 14** | 0.25 to 0.65 |
| external (TCGA → METABRIC) | 8 / 14 | **3 / 14** | 0.05 to 0.45 |

## The variables already in the chart win

Stage, grade, tumour size and nodal status are recorded before any sequencing
happens. They cost nothing. Four arms, same honest protocol, same repeated
splits, so the differences can be paired.

![Clinical baseline](reports/figures/06-clinical-baseline-light.png)

| | Clinical (free) | NPI (free) | 100-gene signature | Clinical + signature |
|---|---|---|---|---|
| TCGA | **0.728** | -- | 0.608 | 0.674 |
| METABRIC | **0.656** | 0.635 | 0.617 | 0.667 |

Paired per-split differences, which is where the answer is:

| | Signature − clinical | Combined − clinical |
|---|---|---|
| TCGA | **−0.120** [−0.253, −0.026] | −0.053 [−0.149, +0.039] |
| METABRIC | **−0.039** [−0.061, −0.010] | +0.011 [−0.006, +0.026] |

**The signature loses to the free variables in both cohorts, and both
intervals exclude zero.** Adding it on top of them buys nothing that can be
established: −0.053 in one cohort, +0.011 in the other, both intervals
straddling zero.

In METABRIC it does not beat the **Nottingham Prognostic Index** either
(−0.018 [−0.049, +0.007]), and NPI is one number computed from three
measurements a pathologist already makes.

Everything earlier in this README is about a number being inflated. This is
the part that decides whether the model was worth building, and the answer is
no, before any of the optimism is subtracted.

## Second disease: the ladder survives, its size does not

Every finding so far is breast cancer. Repeating the protocol comparison in
lung adenocarcinoma (TCGA LUAD, 497 patients, 180 deaths, same platform and
pipeline) separates what is about validation from what is about this disease.

![Two diseases](reports/figures/07-two-diseases-light.png)

| 100-gene signature | Breast | Lung |
|---|---|---|
| apparent | 0.829 | 0.777 |
| split, screened on everything | 0.761 | 0.659 |
| screened inside training only | 0.608 | 0.598 |
| **selection leak** | **+0.153** | **+0.061** |
| apparent − honest | +0.221 | +0.179 |

**The ladder replicates and its rungs are differently spaced.** The leak is
real in both and two and a half times larger in breast, so quoting 0.153 as a
general correction factor would be exactly the sort of over-claim this project
is about. What generalises is the ordering, not the magnitude.

Two things repeat exactly. Site-stratified splitting again costs nothing
(+0.005 in lung, −0.003 in breast). And in lung the honest score *falls* as
the signature grows, 0.614 at ten genes to 0.598 at a hundred, while the
apparent score climbs from 0.687 to 0.777. The extra ninety genes are pure
optimism there, with no honest gain at all to offset them.

The null replicates too, and it sharpens into a pattern the breast cohort
only hinted at. Share of random signatures matching the screened one:

| Genes | Breast | Lung |
|---|---|---|
| 10 | 33.8% | **15.0%** |
| 50 | 45.6% | 34.0% |
| 100 | 46.2% | **50.6%** |

**Selection buys something at ten genes and nothing at a hundred.** In lung at
a hundred genes it is an even bet whether a randomly drawn signature beats the
one chosen from 17,924 candidates, and 98% of random signatures clear a coin
flip. Whatever a long expression signature is measuring, most of the
transcriptome measures it too.

## More events did not buy discrimination

METABRIC has 7.6 times TCGA's events. Its honest internal C-index is 0.614
against TCGA's 0.599: **0.015 for 992 extra deaths.**

That does not rescue the small cohort. It relocates the problem. TCGA's 151
events make any single estimate wildly uncertain, which is a real defect. But
the ceiling both cohorts run into is not sample size, and no amount of extra
patients was going to lift a 100-gene expression signature much above 0.61 on
overall survival here.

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

## A checklist that fills itself in

TRIPOD is a reporting guideline, and it works for what it is: the authors tick
the items to say each one was reported. What it cannot do is notice that an
item was reported *and wrong*. Everything above is a study that would tick the
boxes. It states its sample size, names its validation scheme, reports a
held-out C-index and an external validation, and the number is inflated by
0.153 anyway.

So `prognostic/audit.py` turns the reporting topics into **quantities with
rules**. You supply the evidence, it computes the verdicts. Three outcomes,
and the third is the one that matters: an item with no evidence behind it is
never a pass. A checklist that reads "we did not measure this" as "this is
fine" launders the omission into a tick.

Run on this project's own model, from this project's own result files:

```
make audit     # -> AUDIT.md, reports/05_audit.json
```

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

Two of those are worth pulling out.

**S2 is a rule this project added.** The ten-events-per-predictor convention is
applied to the predictors that survived selection. Applied instead to the
15,113 that competed for the slot, the ratio is 0.0100. Selection is where the
degrees of freedom are actually spent, and counting only the survivors hides
that.

**U2 started as the item this project could not assess**, and stayed unpassed
once it could. Until the clinical baseline existed the audit refused to tick
it, because a self-audit that cannot fail its author is a press release. With
the baseline measured it is a flag rather than a gap: adding the signature to
the free variables changes the score by -0.053 [-0.149, +0.039] in TCGA, where
the audited model was developed.

The rules and their thresholds are the reusable part. `Evidence` is a flat set
of numbers, so the checklist runs against an analysis this codebase never
touched.

## Reproducing

```bash
make install     # .venv, python 3.9
make data        # ~1GB from cBioPortal, then builds the aligned cache
make test        # 96 tests
make all         # every experiment, the audit, then the figures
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

- A third and fourth disease, to turn two points into a range. Two cancers
  show the same ordering with leaks of 0.153 and 0.061, which is enough to
  say the ordering generalises and not enough to say what the magnitude
  depends on
- Endpoints other than overall survival, where the event shortage that drives
  the first finding may not apply
- Nested cross-validation alongside repeated splits, for a tighter point
  estimate to sit next to the honest interval

## Data

[TCGA BRCA PanCancer Atlas](https://www.cbioportal.org/study/summary?id=brca_tcga_pan_can_atlas_2018)
and [METABRIC](https://www.cbioportal.org/study/summary?id=brca_metabric),
both via cBioPortal. Not redistributed here; `make data` fetches them.

Venet D, Dumont JE, Detours V. *Most random gene expression signatures are
significantly associated with breast cancer outcome.* PLoS Comput Biol, 2011.
