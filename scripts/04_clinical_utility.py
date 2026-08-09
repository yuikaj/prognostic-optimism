"""Is the model calibrated, and does acting on it beat treating everyone?

Both questions are asked on METABRIC. That is a choice forced by the data:
calibration at a five year horizon means nothing in a cohort whose median
follow-up is 28 months, and Kaplan-Meier will return a number regardless. The
horizon is picked from the follow-up rather than by convention, and the
horizon TCGA can support is reported alongside so the constraint is visible
instead of implied.

Two models are assessed:

  internal   trained on 70% of METABRIC, screened inside that 70%, evaluated
             on the held-out 30%. The honest within-cohort model
  external   trained on all of TCGA and applied to METABRIC with the
             evaluation cohort's own scaling, since the platforms differ

If the internal model is miscalibrated, the external one has no chance, and
that ordering is the point of running both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from prognostic import clinical as C
from prognostic import data as D
from prognostic import protocols as P
from prognostic.screening import rank_genes

OUT = Path(__file__).resolve().parent.parent / "reports" / "04_clinical_utility.json"
SIZE = 100
N_BINS = 5
THRESHOLDS = np.round(np.arange(0.05, 0.71, 0.05), 2)


def assess(predicted, time, event, horizon, label):
    bins = C.calibration_bins(predicted, time, event, horizon, n_bins=N_BINS)
    curve = C.net_benefit(predicted, time, event, horizon, THRESHOLDS)

    usable = curve.dropna(subset=["net_benefit"])
    wins = usable[usable["net_benefit"] > usable["treat_all"] + 1e-9]
    beats_none = usable[usable["net_benefit"] > 1e-9]

    print(
        f"  {label:26s} horizon {horizon:.0f} mo | "
        f"predicted {bins['predicted_mean'].min():.2f} to "
        f"{bins['predicted_mean'].max():.2f} vs observed "
        f"{bins['observed'].min():.2f} to {bins['observed'].max():.2f} | "
        f"beats treat-all at {len(wins)}/{len(usable)} thresholds"
    )

    return {
        "label": label,
        "horizon_months": float(horizon),
        "calibration": bins.to_dict(orient="records"),
        "net_benefit": curve.to_dict(orient="records"),
        "thresholds_evaluated": int(len(usable)),
        "thresholds_beating_treat_all": int(len(wins)),
        "thresholds_beating_treat_none": int(len(beats_none)),
        "threshold_range_beating_treat_all": (
            [float(wins["threshold"].min()), float(wins["threshold"].max())]
            if len(wins)
            else None
        ),
        # A model whose predictions are all in one place cannot support a
        # decision even if every bin happens to land on the diagonal.
        "predicted_spread": float(
            bins["predicted_mean"].max() - bins["predicted_mean"].min()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=SIZE)
    args = parser.parse_args()

    tcga, metabric = D.load_cached("tcga"), D.load_cached("metabric")
    genes = P.detected_genes(tcga.expr).intersection(metabric.expr.columns)
    tcga_expr, metabric_expr = tcga.expr[genes], metabric.expr[genes]

    m_time = metabric.clinical["time"].to_numpy()
    m_event = metabric.clinical["event"].to_numpy()

    horizon = C.usable_horizon(m_time, m_event)
    tcga_horizon = C.usable_horizon(
        tcga.clinical["time"].to_numpy(), tcga.clinical["event"].to_numpy()
    )
    print(
        f"horizon from follow-up: METABRIC {horizon:.0f} months, "
        f"TCGA would only support {tcga_horizon:.0f}"
    )

    results = {
        "endpoint": D.ENDPOINT,
        "signature_size": args.size,
        "n_genes": int(len(genes)),
        "evaluation_cohort": "metabric",
        "horizon_months": float(horizon),
        "tcga_supportable_horizon_months": float(tcga_horizon),
        "n_bins": N_BINS,
        "models": {},
    }

    # Internal: honest within METABRIC.
    train, test = P.random_split(metabric_expr.index, seed=0)
    ranking = rank_genes(
        metabric_expr.loc[train],
        metabric.clinical.loc[train, "time"].to_numpy(),
        metabric.clinical.loc[train, "event"].to_numpy(),
    )
    internal = P.fit_risk_model(
        metabric_expr.loc[train],
        metabric.clinical.loc[train, "time"].to_numpy(),
        metabric.clinical.loc[train, "event"].to_numpy(),
        ranking[: args.size],
    )
    results["models"]["internal_metabric"] = assess(
        internal.event_probability(metabric_expr.loc[test], horizon),
        metabric.clinical.loc[test, "time"].to_numpy(),
        metabric.clinical.loc[test, "event"].to_numpy(),
        horizon,
        "internal (METABRIC 30% held out)",
    )

    # External: trained on all of TCGA, applied to all of METABRIC.
    tcga_ranking = rank_genes(
        tcga_expr,
        tcga.clinical["time"].to_numpy(),
        tcga.clinical["event"].to_numpy(),
    )
    external = P.fit_risk_model(
        tcga_expr,
        tcga.clinical["time"].to_numpy(),
        tcga.clinical["event"].to_numpy(),
        tcga_ranking[: args.size],
    )
    results["models"]["external_tcga_to_metabric"] = assess(
        external.event_probability(metabric_expr, horizon, rescale="cohort"),
        m_time,
        m_event,
        horizon,
        "external (TCGA -> METABRIC)",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
