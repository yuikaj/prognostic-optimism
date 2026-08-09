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
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from prognostic.screening import rank_genes

# log2(RSEM+1) > 1 is RSEM > 1, i.e. the gene was seen at all in that sample.
MIN_DETECTED_VALUE = 1.0
MIN_DETECTED_FRACTION = 0.20
PENALIZER = 0.1
TEST_SIZE = 0.3


def prefilter(expr: pd.DataFrame) -> pd.DataFrame:
    """Drop genes detected in too few samples. Uses no outcome information."""
    detected = (expr > MIN_DETECTED_VALUE).mean() >= MIN_DETECTED_FRACTION
    if not detected.any():
        raise ValueError("expression filter removed every gene")
    return expr.loc[:, detected]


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

    def risk(self, expr: pd.DataFrame) -> np.ndarray:
        scaled = (expr[self.genes] - self.mean) / self.std
        return self.fitter.predict_partial_hazard(scaled).to_numpy()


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


def c_index(model: RiskModel, expr, time, event) -> float:
    """Concordance of predicted risk with observed survival.

    The negation is load-bearing. `concordance_index` expects a predicted
    *time*, and the model predicts a *hazard*; passing the hazard unnegated
    returns 1 - c, which looks like a useless model rather than a sign error.
    """
    return float(concordance_index(time, -model.risk(expr), event))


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
    train, test = train_test_split(index, test_size=TEST_SIZE, random_state=seed)
    return pd.Index(train), pd.Index(test)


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
