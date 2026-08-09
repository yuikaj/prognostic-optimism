"""Describe both cohorts before any model is fitted.

The numbers this writes decide the shape of the whole project, so they are
produced once, from the data, into a result file that the README and every
figure read from. Nothing downstream should hardcode them.

Two of them are the reason the project has anything to measure:

  * TCGA carries 151 deaths. At the usual ten-events-per-candidate-predictor
    rule that supports about fifteen predictors, while published signatures
    trained on this cohort routinely carry fifty to two hundred genes.
  * Event rate and follow-up vary enormously between tissue source sites. A
    random split mixes them, so a model can score well by learning which site
    a sample came from. A site-stratified split cannot be gamed that way.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from prognostic import data as D

OUT = Path(__file__).resolve().parent.parent / "reports" / "00_cohorts.json"
MIN_SITE_N = 20  # sites below this are too small for a stable per-site rate


def describe(cohort: D.Cohort) -> dict:
    clinical = cohort.clinical
    by_site = clinical.groupby("site")["event"].agg(["size", "mean"])
    followup = clinical.groupby("site")["time"].median()
    big = by_site[by_site["size"] >= MIN_SITE_N].sort_values("mean")

    return {
        "cohort": cohort.name,
        "n_samples": int(cohort.expr.shape[0]),
        "n_genes": int(cohort.expr.shape[1]),
        "n_events": int(cohort.n_events),
        "n_dropped_no_survival": int(cohort.n_dropped),
        "event_rate": float(cohort.n_events / cohort.expr.shape[0]),
        "median_followup_months": float(clinical["time"].median()),
        "supported_predictors_at_10_epv": int(cohort.n_events // 10),
        "sites": {
            "n_total": int(clinical["site"].nunique()),
            "n_at_least_min": int(len(big)),
            "min_n": MIN_SITE_N,
            "covered_samples": int(big["size"].sum()),
            "event_rate_min": float(big["mean"].min()),
            "event_rate_max": float(big["mean"].max()),
            "followup_months_min": float(followup.reindex(big.index).min()),
            "followup_months_max": float(followup.reindex(big.index).max()),
            "per_site": [
                {
                    "site": str(site),
                    "n": int(row["size"]),
                    "event_rate": float(row["mean"]),
                    "median_followup_months": float(followup[site]),
                }
                for site, row in big.iterrows()
            ],
        },
    }


def main() -> None:
    tcga, metabric = D.load_cached("tcga"), D.load_cached("metabric")
    if list(tcga.expr.columns) != list(metabric.expr.columns):
        raise SystemExit("cohorts are not on a shared gene axis; rebuild the cache")

    summary = {
        "endpoint": D.ENDPOINT,
        "shared_genes": int(tcga.expr.shape[1]),
        "cohorts": [describe(tcga), describe(metabric)],
        "event_ratio_metabric_over_tcga": round(
            metabric.n_events / tcga.n_events, 2
        ),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2) + "\n")

    for c in summary["cohorts"]:
        s = c["sites"]
        print(
            f"{c['cohort']:9s} {c['n_samples']:5d} x {c['n_genes']} genes | "
            f"{c['n_events']:4d} events ({c['event_rate']:.1%}) | "
            f"median follow-up {c['median_followup_months']:5.1f} mo"
        )
        print(
            f"          sites n>={s['min_n']}: {s['n_at_least_min']:2d} covering "
            f"{s['covered_samples']}/{c['n_samples']} | event rate "
            f"{s['event_rate_min']:.1%} to {s['event_rate_max']:.1%} | follow-up "
            f"{s['followup_months_min']:.0f} to {s['followup_months_max']:.0f} mo"
        )
    print(f"\nwrote {OUT.relative_to(OUT.parent.parent)}")


if __name__ == "__main__":
    main()
