# Reporting audit: 100-gene signature, TCGA development, METABRIC external validation

5 pass, **7 flagged**, 0 not assessable, of 12 items.

Verdicts are computed from the analysis, not asserted by its author. An item with no evidence behind it is never a pass.

| | Topic | Question | Verdict | Measured |
|---|---|---|---|---|
| P1 | Participants | Is the sample flow reported? | PASS | 1069 analysed, 13 excluded |
| S1 | Sample size | At least 10 events per predictor in the model? | **FLAG** | 1.51 events per predictor |
| S2 | Sample size | At least 10 events per candidate the model could have chosen? | **FLAG** | 0.0100 events per candidate |
| A1 | Analysis | Is the score unaffected by selecting predictors before the split? | **FLAG** | +0.153 C-index |
| A2 | Analysis | Is the performance estimate precise enough to act on? | **FLAG** | 0.608, interval width 0.197 |
| A3 | Analysis | Does the model beat a null model of the same size? | **FLAG** | 46.2% of random models match it |
| F1 | Performance | Has the cohort been followed as long as the horizon being reported? | PASS | median follow-up 116 vs horizon 60 months |
| R1 | Performance | Is the reporting horizon within the follow-up? | PASS | 60 of 66 months supported |
| R2 | Performance | Are the predicted probabilities calibrated? | PASS | worst bin off by 0.094 |
| U1 | Usefulness | Does acting on the model beat treating everyone and treating nobody? | PASS | 3 of 14 thresholds |
| U2 | Usefulness | Does it improve on the predictors that are already free? | **FLAG** | -0.053 [-0.149, +0.039] C-index |
| E1 | External validation | Are the two cohorts comparable enough to compare a C-index across? | **FLAG** | event rates differ by 43.6% |

## Notes

**P1** (PASS) no overall survival time recorded, or a non-positive one

**S1** (**FLAG**) 151 events, 100 predictors.

**S2** (**FLAG**) The ten-events rule is usually applied to the 100 predictors that survived, not the 15113 that competed. Selection is where the degrees of freedom are spent.

**A1** (**FLAG**) Measured as the gap between selecting before the split and selecting inside the training fold.

**A2** (**FLAG**) [0.509, 0.705]. A wide interval is not a small flaw here: it means one more split could have told a different story.

**A3** (**FLAG**) Random predictor sets of the same size, same model, same splits.

**F1** (PASS) Past the median observation time, fewer than half the patients are still at risk, and the estimate rests on a shrinking group.

**R1** (PASS) The shorter of what the development and evaluation cohorts support. A model states a risk past its own follow-up without complaining, and that number is an extrapolation.

**R2** (PASS) Largest absolute gap between predicted and Kaplan-Meier observed risk across bins of predicted risk.

**U1** (PASS) Counted only where net benefit exceeds both free alternatives.

**U2** (**FLAG**) Change from adding the model to the free predictors, measured in TCGA over 25 repeated splits.

**E1** (**FLAG**) Concordance is computed over the pairs censoring leaves comparable. Different censoring, different pairs, different quantity. An external number above the internal one may say nothing about the model.

