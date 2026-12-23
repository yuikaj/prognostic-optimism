"""Is the model calibrated, and does acting on it beat treating everyone?

Both questions are asked on METABRIC, at a horizon that every cohort involved
can support. Two cohorts limit it: the one the model was trained on, because a
baseline hazard cannot be learned past the follow-up, and the one it is
evaluated on, because the observed risk cannot be checked past it. "Supported"
means at least a fifth of the cohort is still at risk. TCGA supports 66 months
and METABRIC 192, so a TCGA-trained model can be assessed at five years and
not at ten.

  primary     60 months, both models
  secondary   120 months. Supported for the model trained inside METABRIC. For
              the TCGA-trained model it is an extrapolation, and the results
              file says so in `extrapolates_training_follow_up`

The primary horizon was changed after the fact. The analysis was first run at
120 months, checked against the evaluation cohort's follow-up only. Sixty
months became primary once the training cohort's limit was noticed, with the
120-month results already known. It was not a pre-planned choice.

Two models are assessed:

  internal   trained on 70% of METABRIC, screened inside that 70%, evaluated
             on the held-out 30%. One split (seed 0), not repeated
  external   trained on all of TCGA and applied to METABRIC with the
             evaluation cohort's own scaling, since the platforms differ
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

# The longest conventional horizon that both training cohorts support is
# primary; the other is kept as a labelled secondary analysis.
HORIZON_CANDIDATES = (120.0, 60.0)


def beating_both(curve):
    """Thresholds where the model beats treating everyone *and* nobody.

    Beating treat-all is not the bar. Past a high enough threshold treating
    everyone becomes actively harmful, and a model can "win" there while its
    own net benefit is negative, meaning it loses to doing nothing.
    """
    return curve[
        (curve["net_benefit"] > curve["treat_all"] + 1e-9)
        & (curve["net_benefit"] > 1e-9)
    ]


def assess(predicted, time, event, horizon, label, trained_on, train_time, limit):
    bins = C.calibration_bins(predicted, time, event, horizon, n_bins=N_BINS)
    curve = C.net_benefit(predicted, time, event, horizon, THRESHOLDS)

    usable = curve.dropna(subset=["net_benefit"])
    wins = usable[usable["net_benefit"] > usable["treat_all"] + 1e-9]
    beats_none = usable[usable["net_benefit"] > 1e-9]
    wins_both = beating_both(usable)
    margin = wins_both["net_benefit"] - wins_both["treat_all"].clip(lower=0.0)

    print(
        f"  {label:26s} horizon {horizon:.0f} mo | "
        f"predicted {bins['predicted_mean'].min():.2f} to "
        f"{bins['predicted_mean'].max():.2f} vs observed "
        f"{bins['observed'].min():.2f} to {bins['observed'].max():.2f} | "
        f"beats treat-all at {len(wins)}/{len(usable)}, "
        f"beats both at {len(wins_both)}/{len(usable)}"
    )

    return {
        "label": label,
        "horizon_months": float(horizon),
        "trained_on": trained_on,
        "training_max_supportable_months": float(limit),
        "training_share_at_risk_at_horizon": float((train_time >= horizon).mean()),
        "extrapolates_training_follow_up": bool(horizon > limit),
        "worst_bin_error": float((bins["predicted_mean"] - bins["observed"]).abs().max()),
        "calibration": bins.to_dict(orient="records"),
        "net_benefit": curve.to_dict(orient="records"),
        "thresholds_evaluated": int(len(usable)),
        "thresholds_beating_treat_all": int(len(wins)),
        "thresholds_beating_treat_none": int(len(beats_none)),
        "thresholds_beating_both": int(len(wins_both)),
        # Listed one by one rather than as a range: the winning thresholds
        # need not be next to each other, and a range would hide the gaps.
        "which_thresholds_beat_both": [float(p) for p in wins_both["threshold"]],
        "largest_gain_over_both": float(margin.max()) if len(margin) else 0.0,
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

    m_limit = C.usable_horizon(m_time, m_event)
    tcga_limit = C.usable_horizon(
        tcga.clinical["time"].to_numpy(), tcga.clinical["event"].to_numpy()
    )
    supported = [h for h in HORIZON_CANDIDATES if h <= min(m_limit, tcga_limit)]
    if not supported:
        raise SystemExit(
            f"follow-up supports {tcga_limit:.0f} months in TCGA and "
            f"{m_limit:.0f} in METABRIC, short of every candidate horizon"
        )
    horizon = max(supported)
    secondary = [h for h in HORIZON_CANDIDATES if h != horizon and h <= m_limit]
    print(
        f"primary horizon {horizon:.0f} months (TCGA supports {tcga_limit:.0f}, "
        f"METABRIC {m_limit:.0f}); secondary {secondary}"
    )

    results = {
        "endpoint": D.ENDPOINT,
        "signature_size": args.size,
        "n_genes": int(len(genes)),
        "evaluation_cohort": "metabric",
        "horizon_months": float(horizon),
        "horizon_note": (
            "Chosen after the 120-month results were known, when the training "
            "cohort's follow-up was found not to support them. Not pre-planned."
        ),
        "metabric_max_supportable_months": float(m_limit),
        "tcga_max_supportable_months": float(tcga_limit),
        "horizon_candidates": list(HORIZON_CANDIDATES),
        "n_bins": N_BINS,
        "models": {},
        "secondary_horizons": {},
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

    def assess_both(at):
        held_out = metabric.clinical.loc[test]
        return {
            "internal_metabric": assess(
                internal.event_probability(metabric_expr.loc[test], at),
                held_out["time"].to_numpy(),
                held_out["event"].to_numpy(),
                at,
                "internal (METABRIC 30% held out)",
                "metabric",
                metabric.clinical.loc[train, "time"].to_numpy(),
                C.usable_horizon(
                    metabric.clinical.loc[train, "time"].to_numpy(),
                    metabric.clinical.loc[train, "event"].to_numpy(),
                ),
            ),
            "external_tcga_to_metabric": assess(
                external.event_probability(metabric_expr, at, rescale="cohort"),
                m_time,
                m_event,
                at,
                "external (TCGA -> METABRIC)",
                "tcga",
                tcga.clinical["time"].to_numpy(),
                tcga_limit,
            ),
        }

    results["models"] = assess_both(horizon)
    for other in secondary:
        results["secondary_horizons"][f"{other:.0f}"] = assess_both(other)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
