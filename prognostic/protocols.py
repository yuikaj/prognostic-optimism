"""The four validation protocols this project compares.

All four fit the same model to the same cohort with the same hyperparameters.
They differ only in *where the gene selection happens* and *how the split is
drawn*, which is the whole point: any gap between them is optimism, not
biology.

    apparent         select on everything, fit on everything, score the same
                     samples. What a paper reports when it never held anything
                     out.
    selection_leak   select on everything, then split, fit on train, score
                     test. The commonest real sin: the split looks honest, but
                     the test samples already voted on which genes to use.
    honest_random    split first, select inside the training half only.
    honest_site      split by tissue source site, select inside training only.
                     Sites differ enormously in event rate and follow-up, so a
                     model can score on a random split by learning which site a
                     sample came from. This split forbids that.

An unsupervised expression filter runs before all four, identically. It uses
no outcome information, so it cannot leak, and keeping it out of the
comparison means the protocols differ by one thing only. It is not cosmetic:
21 of the naive top 100 genes are detected in under a fifth of samples, where
a single early death among a handful of nonzero samples manufactures an
extreme statistic.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from notproven import REDRAW, bootstrap
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from prognostic.screening import rank_genes

# log2(RSEM+1) > 1 is RSEM > 1, i.e. the gene was seen at all in that sample.
MIN_DETECTED_VALUE = 1.0
MIN_DETECTED_FRACTION = 0.20
PENALIZER = 0.1
TEST_SIZE = 0.3
TIE_DECIMALS = 10


def detected_genes(expr: pd.DataFrame) -> pd.Index:
    """Genes seen in at least a fifth of samples. Uses no outcome information.

    The threshold is written for log2(RSEM+1), where a value above 1 means the
    gene was observed at all. **It is meaningless on microarray data**:
    METABRIC intensities floor around 4.56, so every gene clears it and the
    filter silently becomes a no-op. Anything comparing the two cohorts must
    therefore derive the gene set from the sequencing cohort and apply it to
    both, which `prefilter(expr, reference=...)` exists to do.
    """
    return pd.Index(
        expr.columns[(expr > MIN_DETECTED_VALUE).mean() >= MIN_DETECTED_FRACTION]
    )


def prefilter(expr: pd.DataFrame, reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Drop genes detected in too few samples.

    With `reference`, the detected set is computed on that cohort instead and
    intersected with this one's columns. That is how the microarray cohort gets
    a filter that means something.
    """
    source = expr if reference is None else reference
    keep = detected_genes(source).intersection(expr.columns)
    if len(keep) == 0:
        raise ValueError("expression filter removed every gene")
    return expr.loc[:, keep]


@dataclass(frozen=True)
class RiskModel:
    """A fitted signature: which genes, how they were scaled, and the Cox fit.

    The scaling statistics are stored rather than recomputed, because
    standardising the test set with its own mean and standard deviation is a
    leak that improves the score and leaves no trace in the code that reads it.
    """

    genes: pd.Index
    mean: pd.Series
    std: pd.Series
    fitter: CoxPHFitter

    def risk(self, expr: pd.DataFrame, rescale: str = "train") -> np.ndarray:
        """Predicted hazard for `expr`.

        `rescale="train"` applies the training cohort's own mean and standard
        deviation, which is the only correct choice inside one cohort.

        `rescale="cohort"` standardises with the evaluation cohort's own
        statistics. Within a cohort that is a leak. **Across platforms it is
        the point**: RSEM counts and microarray intensities do not share a
        scale, so a model fitted on one and applied to the other without
        rescaling is being asked a question about units, not about biology. It
        consults no outcome, but it does use the evaluation cohort's expression
        distribution, so it is reported as a named condition rather than
        applied silently.
        """
        return self.fitter.predict_partial_hazard(
            self._scaled(expr, rescale)
        ).to_numpy()

    def _scaled(self, expr: pd.DataFrame, rescale: str) -> pd.DataFrame:
        sub = expr[self.genes]
        if rescale == "train":
            return (sub - self.mean) / self.std
        if rescale == "cohort":
            return (sub - sub.mean()) / sub.std().replace(0.0, 1.0)
        raise ValueError(f"unknown rescale {rescale!r}; use 'train' or 'cohort'")

    def event_probability(
        self, expr: pd.DataFrame, horizon: float, rescale: str = "train"
    ) -> np.ndarray:
        """Predicted probability of the event by `horizon`, per sample.

        A hazard ranks patients; it does not say how likely anything is. Every
        clinical use of a model needs the absolute number instead, and it is
        the absolute number that calibration and net benefit are about. A model
        can rank perfectly and still be unusable because its probabilities are
        wrong.
        """
        surv = self.fitter.predict_survival_function(
            self._scaled(expr, rescale), times=[horizon]
        )
        return 1.0 - surv.to_numpy().ravel()


def fit_risk_model(
    expr: pd.DataFrame, time: np.ndarray, event: np.ndarray, genes: pd.Index
) -> RiskModel:
    """Fit a ridge-penalised Cox model on the selected genes.

    Genes with no variance in *this* training set are dropped. The whole-cohort
    filter cannot prevent it: a gene detected in a fifth of the cohort can
    still be constant inside one fold, and a zero-variance column makes the
    Cox information matrix singular, so the fit fails outright rather than
    quietly. Dropping keeps a fold from taking down a whole protocol run.
    """
    sub = expr[genes]
    std = sub.std()
    usable = std > 0
    if not usable.any():
        raise ValueError("every selected gene is constant in this training set")
    genes = pd.Index(std.index[usable], name=genes.name)
    sub, std = sub[genes], std[genes]
    mean = sub.mean()
    scaled = (sub - mean) / std

    frame = scaled.copy()
    frame["_time"], frame["_event"] = time, event.astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitter = CoxPHFitter(penalizer=PENALIZER, l1_ratio=0.0)
        fitter.fit(frame, "_time", "_event")
    return RiskModel(genes=genes, mean=mean, std=std, fitter=fitter)


def c_index(model: RiskModel, expr, time, event, rescale: str = "train") -> float:
    """Concordance of predicted risk with observed survival.

    The negation is load-bearing. `concordance_index` expects a predicted
    *time*, and the model predicts a *hazard*; passing the hazard unnegated
    returns 1 - c, which looks like a useless model rather than a sign error.

    Risks are compared on the log scale rounded to `TIE_DECIMALS`. Patients
    with identical covariates have identical risk, but the matrix product can
    return values that differ in the last bit, and whether it does depends on
    the linear algebra library. Unrounded, those pairs count as ranked on one
    machine and tied on another, which moved single splits of the clinical
    models by up to 0.0002.
    """
    log_risk = np.round(np.log(model.risk(expr, rescale)), TIE_DECIMALS)
    return float(concordance_index(time, -log_risk, event))


def bootstrap_c_index(
    risk: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Percentile interval for a C-index measured once on a whole cohort.

    Within-cohort protocols get their spread from repeated splits. An external
    validation has no splits to repeat: the model is fitted once and the whole
    other cohort is the test set, so the uncertainty that remains is which
    patients happen to be in it. Resampling patients with replacement is what
    estimates that, and without it two external numbers cannot be compared.

    Resampling is ``notproven``'s, which was extracted from this project and two
    others. One thing changed on the way: the redraw below used to sit inside an
    unbounded ``while True``, and on a cohort with no events at all that loop
    cannot terminate. ``notproven`` caps the redraws and reports that it could not
    estimate, which is strictly better than hanging.
    """
    risk = np.asarray(risk, dtype=float)
    time = np.asarray(time)
    event = np.asarray(event)

    def c_index(rows: list) -> float:
        idx = np.asarray(rows, dtype=int)
        # A resample with no events has an undefined concordance; redraw rather
        # than let it become a silent NaN in the percentile. Tested here rather
        # than left to `concordance_index` to raise, so that the redraw fires on
        # the same condition the published run used and the draws line up.
        if event[idx].sum() == 0:
            return float("nan")
        return concordance_index(time[idx], -risk[idx], event[idx])

    iv = bootstrap(
        range(len(time)), c_index, n_boot=n_boot, seed=seed, on_degenerate=REDRAW,
    )
    return {
        "point": iv.point,
        "ci_low": iv.ci_low,
        "ci_high": iv.ci_high,
        # Successful draws, not requested ones. They coincide unless the cohort
        # is so event-poor that resamples exhaust their redraws, and the whole
        # reason to report it is to make that case visible.
        "n_boot": iv.n_valid_boot,
        "n_samples": iv.n_units,
        "n_events": int(event.sum()),
        "verdict": iv.verdict(),
    }


def _evaluate(expr, clinical, train_idx, eval_idx, select_idx, sizes) -> dict:
    """Select on `select_idx`, fit on `train_idx`, score on `eval_idx`.

    One screen serves every signature length, because the ranking is shared
    and a shorter signature is a prefix of a longer one.
    """
    ranking = rank_genes(
        expr.loc[select_idx],
        clinical.loc[select_idx, "time"].to_numpy(),
        clinical.loc[select_idx, "event"].to_numpy(),
    )
    scores = {}
    for n_genes in sizes:
        model = fit_risk_model(
            expr.loc[train_idx],
            clinical.loc[train_idx, "time"].to_numpy(),
            clinical.loc[train_idx, "event"].to_numpy(),
            ranking[:n_genes],
        )
        scores[n_genes] = c_index(
            model,
            expr.loc[eval_idx],
            clinical.loc[eval_idx, "time"].to_numpy(),
            clinical.loc[eval_idx, "event"].to_numpy(),
        )
    return scores


def random_split(index: pd.Index, seed: int) -> tuple[pd.Index, pd.Index]:
    """Split positions, then look the labels up.

    Splitting the index itself fails on pandas 3, whose string index does not
    accept the integer array scikit-learn indexes it with. The permutation
    depends only on the length, so the splits are the same either way.
    """
    train, test = train_test_split(
        np.arange(len(index)), test_size=TEST_SIZE, random_state=seed
    )
    return index[train], index[test]


def site_split(
    index: pd.Index, sites: pd.Series, seed: int
) -> tuple[pd.Index, pd.Index]:
    """Split so that no source site appears on both sides."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
    train_pos, test_pos = next(
        splitter.split(index, groups=sites.loc[index].to_numpy())
    )
    return index[train_pos], index[test_pos]


def run_protocol(
    name: str,
    expr: pd.DataFrame,
    clinical: pd.DataFrame,
    sizes: Sequence[int],
    seed: int,
) -> dict:
    """Run one protocol once, returning {signature length: C-index}."""
    everything = expr.index

    if name == "apparent":
        return _evaluate(expr, clinical, everything, everything, everything, sizes)
    if name == "selection_leak":
        train, test = random_split(everything, seed)
        return _evaluate(expr, clinical, train, test, everything, sizes)
    if name == "honest_random":
        train, test = random_split(everything, seed)
        return _evaluate(expr, clinical, train, test, train, sizes)
    if name == "honest_site":
        train, test = site_split(everything, clinical["site"], seed)
        return _evaluate(expr, clinical, train, test, train, sizes)
    raise KeyError(f"unknown protocol {name!r}")


PROTOCOLS = ("apparent", "selection_leak", "honest_random", "honest_site")
