# Reporting audit: 100-gene signature, TCGA development, METABRIC external validation

3 pass, **8 flagged**, 1 not assessable, of 12 items.

Verdicts are computed from the analysis, not asserted by its author. An item with no evidence behind it is never a pass.

| | Topic | Question | Verdict | Measured |
|---|---|---|---|---|
| P1 | Participants | Is the sample flow reported? | PASS | 1069 analysed, 13 excluded |
| S1 | Sample size | At least 10 events per predictor in the model? | **FLAG** | 1.51 events per predictor |
| S2 | Sample size | At least 10 events per candidate the model could have chosen? | **FLAG** | 0.0100 events per candidate |
| A1 | Analysis | Was predictor selection repeated inside every resample? | **FLAG** | +0.153 C-index |
| A2 | Analysis | Is the performance estimate precise enough to act on? | **FLAG** | 0.608, interval width 0.197 |
| A3 | Analysis | Does the model beat a null model of the same size? | **FLAG** | 46.2% of random models match it |
| F1 | Performance | Has the cohort been followed as long as the horizon being reported? | **FLAG** | median follow-up 116 vs horizon 120 months |
| R1 | Performance | Is the reporting horizon within the follow-up? | PASS | 120 of 192 months supported |
| R2 | Performance | Are the predicted probabilities calibrated? | **FLAG** | worst bin off by 0.269 |
| U1 | Usefulness | Does acting on the model beat treating everyone and treating nobody? | PASS | 3 of 14 thresholds |
| U2 | Usefulness | Does it beat the predictors that are already free? | _not assessable_ | -- |
| E1 | External validation | Are the two cohorts comparable enough to compare a C-index across? | **FLAG** | event rates differ by 43.6% |

## Notes

**P1** (PASS) no overall survival time recorded, or a non-positive one

**S1** (**FLAG**) 151 events, 100 predictors.

**S2** (**FLAG**) The ten-events rule is usually applied to the 100 predictors that survived, not the 15113 that competed. Selection is where the degrees of freedom are spent.

**A1** (**FLAG**) Measured as the gap between selecting before the split and selecting inside the training fold.

**A2** (**FLAG**) [0.509, 0.705]. A wide interval is not a small flaw here: it means one more split could have told a different story.

**A3** (**FLAG**) Random predictor sets of the same size, same model, same splits.

**F1** (**FLAG**) Past the median, more than half the cohort is censored rather than observed, and the estimate leans increasingly on the survival model rather than on what was seen.

**R1** (PASS) Kaplan-Meier returns a number past the follow-up without complaining. That number is an extrapolation.

**R2** (**FLAG**) Largest absolute gap between predicted and Kaplan-Meier observed risk across bins of predicted risk.

**U1** (PASS) Counted only where net benefit exceeds both free alternatives.

**U2** (_not assessable_) Stage, grade and nodal status cost nothing. A molecular model that does not beat them has not earned the assay.

**E1** (**FLAG**) Concordance is computed over the pairs censoring leaves comparable. Different censoring, different pairs, different quantity. An external number above the internal one may say nothing about the model.

