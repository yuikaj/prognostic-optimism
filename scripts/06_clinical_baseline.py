"""Does the signature add anything to what the clinic already knows?

Stage, grade, size and nodal status are in the notes before any sequencing
happens. The question a molecular model has to answer is not "does it beat
chance" but "does it beat those", and then "does it add to those", which is
the harder and more useful version.

The arms, all under the honest protocol, all on the same repeated splits so
the differences can be paired:

  clinical    the free variables alone, age included
  age         age at diagnosis alone. The endpoint is death from any cause, so
              age predicts it whatever the tumour does
  clinical_no_age
              the free variables without age, which is what remains of the
              baseline once that is taken away
  npi         the Nottingham Prognostic Index alone, METABRIC only. A
              published composite already used in clinic, which is a sterner
              comparator than a model refitted from the same variables
  signature   the top-k genes, screened inside each training fold
  combined    clinical plus the same genes

Pairing matters more than the individual numbers. The honest interval on any
one arm spans about 0.2 in TCGA, wide enough to swallow the effect; the
per-split difference between two arms evaluated on the *same* split is far
better behaved, which is why the incremental value is reported that way.
"""

from __future__ import annotations

import argparse
import json
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from prognostic import covariates as CV
from prognostic import data as D
from prognostic import protocols as P
from prognostic.screening import rank_genes

OUT = Path(__file__).resolve().parent.parent / "reports" / "06_clinical_baseline.json"
SIZE = 100
REPEATS = 25


def paired(a: list[float], b: list[float]) -> dict:
    """Difference a - b across the same splits, with a percentile interval."""
    diff = np.asarray(a) - np.asarray(b)
    return {
        "mean": float(diff.mean()),
        "p2.5": float(np.percentile(diff, 2.5)),
        "p97.5": float(np.percentile(diff, 97.5)),
        "excludes_zero": bool(
            np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()

    results = {
        "endpoint": D.ENDPOINT,
        "signature_size": args.size,
        "n_repeats": args.repeats,
        "cohorts": {},
    }

    for name in ("tcga", "metabric"):
        cohort = D.load_cached(name)
        expr = P.prefilter(cohort.expr)
        clinical = cohort.clinical
        covs = CV.clinical_covariates(name, expr.index)
        without_age = covs.columns.drop("clin_age")
        arms = {
            "clinical": [], "age": [], "clinical_no_age": [],
            "signature": [], "combined": [],
        }
        if name == "metabric":
            npi = CV.nottingham_index(expr.index)
            arms["npi"] = []

        started = clock.time()
        for seed in range(args.repeats):
            train, test = P.random_split(expr.index, seed)
            t_time = clinical.loc[train, "time"].to_numpy()
            t_event = clinical.loc[train, "event"].to_numpy()
            e_time = clinical.loc[test, "time"].to_numpy()
            e_event = clinical.loc[test, "event"].to_numpy()

            def score(frame, columns):
                model = P.fit_risk_model(frame.loc[train], t_time, t_event, columns)
                return P.c_index(model, frame.loc[test], e_time, e_event)

            arms["clinical"].append(score(covs, covs.columns))
            arms["age"].append(score(covs, pd.Index(["clin_age"])))
            arms["clinical_no_age"].append(score(covs, without_age))
            if name == "metabric":
                arms["npi"].append(score(npi, npi.columns))

            genes = rank_genes(expr.loc[train], t_time, t_event)[: args.size]
            arms["signature"].append(score(expr, genes))

            both = pd.concat([covs, expr[genes]], axis=1)
            arms["combined"].append(score(both, both.columns))

        summary = {
            arm: {
                "mean": float(np.mean(values)),
                "p2.5": float(np.percentile(values, 2.5)),
                "p97.5": float(np.percentile(values, 97.5)),
            }
            for arm, values in arms.items()
        }
        contrasts = {
            "signature_minus_clinical": paired(arms["signature"], arms["clinical"]),
            "combined_minus_clinical": paired(arms["combined"], arms["clinical"]),
            "combined_minus_signature": paired(arms["combined"], arms["signature"]),
            "signature_minus_age": paired(arms["signature"], arms["age"]),
            "signature_minus_clinical_no_age": paired(
                arms["signature"], arms["clinical_no_age"]
            ),
            "clinical_minus_age": paired(arms["clinical"], arms["age"]),
            "clinical_minus_clinical_no_age": paired(
                arms["clinical"], arms["clinical_no_age"]
            ),
        }
        if name == "metabric":
            contrasts["signature_minus_npi"] = paired(arms["signature"], arms["npi"])
            contrasts["combined_minus_npi"] = paired(arms["combined"], arms["npi"])

        results["cohorts"][name] = {
            "covariates": CV.describe(covs),
            "arms": summary,
            "per_repeat": {a: [round(v, 4) for v in vs] for a, vs in arms.items()},
            "contrasts": contrasts,
        }

        shown = "  ".join(f"{a}: {s['mean']:.3f}" for a, s in summary.items())
        print(f"{name:9s} {shown}   ({clock.time() - started:.0f}s)")
        for label, c in contrasts.items():
            verdict = "excludes 0" if c["excludes_zero"] else "includes 0"
            print(
                f"          {label:28s} {c['mean']:+.3f} "
                f"[{c['p2.5']:+.3f}, {c['p97.5']:+.3f}]  {verdict}"
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
