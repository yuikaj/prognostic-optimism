"""Univariate Cox screening for every gene at once.

The naive protocol this project measures screens all ~17k genes, keeps the top
few dozen and fits a model on them. The honest protocol does the same thing
again inside every training fold. That means the screen runs hundreds of
times, so fitting genes one at a time with a general Cox optimiser is not a
performance detail, it is the difference between an experiment that runs and
one that does not.

What is computed is the Cox **score statistic** at beta = 0, which needs no
optimiser at all. For a single covariate x with Breslow handling of ties:

    U = sum over events of ( x_i - mean of x over the risk set at t_i )
    V = sum over events of ( variance of x over the risk set at t_i )
    z = U / sqrt(V)

Sorting by time turns every risk set into a suffix of the sorted array, so the
risk-set means and variances for all genes are two reverse cumulative sums
over an n x g matrix. For a binary covariate this statistic is exactly the
log-rank test, which is how the tests here pin it down.

The score statistic is not identical to the Wald statistic a fitted Cox model
reports. They agree asymptotically and rank genes near-identically, which is
all a screen needs; nothing downstream uses the p-value as a p-value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def cox_score_z(
    expr: np.ndarray | pd.DataFrame,
    time: np.ndarray,
    event: np.ndarray,
) -> np.ndarray:
    """Score-test z for each column of `expr` against survival.

    Parameters
    ----------
    expr : (n_samples, n_genes) expression matrix.
    time : (n_samples,) follow-up time, strictly positive.
    event : (n_samples,) 1 if the event was observed, 0 if censored.

    Returns
    -------
    (n_genes,) array of z statistics. Positive means higher expression goes
    with higher hazard. Genes with no variance inside any risk set return 0
    rather than NaN, so that a downstream `argsort` cannot silently rank a
    constant gene first.
    """
    X = np.asarray(
        expr.to_numpy() if isinstance(expr, pd.DataFrame) else expr, dtype=np.float64
    )
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event).astype(bool)

    if X.ndim != 2:
        raise ValueError(f"expr must be 2-D, got shape {X.shape}")
    if not (len(time) == len(event) == X.shape[0]):
        raise ValueError("expr, time and event disagree on the number of samples")
    if not event.any():
        raise ValueError("no events: the score statistic is undefined")

    order = np.argsort(time, kind="stable")
    X, event = X[order], event[order]

    n = X.shape[0]
    # Risk set at the i-th ordered time is rows i..n-1, so risk-set sums are
    # reverse cumulative sums. Computed once and shared by every gene.
    rev_sum = np.cumsum(X[::-1], axis=0)[::-1]
    rev_sq = np.cumsum((X**2)[::-1], axis=0)[::-1]
    n_risk = np.arange(n, 0, -1, dtype=np.float64)[:, None]

    mean_risk = rev_sum / n_risk
    var_risk = rev_sq / n_risk - mean_risk**2
    np.clip(var_risk, 0.0, None, out=var_risk)  # guard float error near zero

    U = (X[event] - mean_risk[event]).sum(axis=0)
    V = var_risk[event].sum(axis=0)

    z = np.zeros(X.shape[1], dtype=np.float64)
    usable = V > 0
    z[usable] = U[usable] / np.sqrt(V[usable])
    return z


def rank_genes(
    expr: pd.DataFrame, time: np.ndarray, event: np.ndarray
) -> pd.Index:
    """Every gene ordered by |z|, strongest first.

    Ranked by absolute value, so a gene protective of survival competes with a
    harmful one on equal terms, which is what a published signature does.

    Ties break on gene name rather than column order. Two genes with identical
    statistics are rare on real data and common on synthetic data, and a screen
    whose output depends on column order makes a fold's selected signature
    depend on how the matrix was assembled.

    Returning the full ranking rather than a top-k slice is what lets one
    screen serve several signature lengths: the top 10 is the first ten of the
    top 100, so re-screening per length would only burn time.
    """
    z = np.abs(cox_score_z(expr, time, event))
    ranked = pd.DataFrame({"gene": np.asarray(expr.columns), "abs_z": z})
    ranked = ranked.sort_values(["abs_z", "gene"], ascending=[False, True])
    return pd.Index(ranked["gene"].to_numpy(), name="gene")


def top_genes(
    expr: pd.DataFrame,
    time: np.ndarray,
    event: np.ndarray,
    n_genes: int,
) -> pd.Index:
    """The `n_genes` genes most strongly associated with survival."""
    if n_genes < 1:
        raise ValueError(f"n_genes must be at least 1, got {n_genes}")
    if n_genes > expr.shape[1]:
        raise ValueError(f"asked for {n_genes} genes from {expr.shape[1]}")
    return rank_genes(expr, time, event)[:n_genes]
