"""Validate each cohort's signature on the other one, in both directions.

A single external validation cannot tell you why the number dropped. Training
on TCGA and testing on METABRIC confounds three things at once: the model
overfitted, the training cohort had 151 events to learn from, and the two
cohorts are on different measurement platforms. Running both directions and
naming the normalisation separates them.

  internal honest   the within-cohort reference line, same gene set, same
                    model, screened inside training only
  external, native  fitted on one platform and applied to the other with the
                    training cohort's scaling. Asks a question about units
  external, cohort  the evaluation cohort standardised with its own
                    statistics. Consults no outcome, but does use the other
                    cohort's expression distribution, so it is a named
                    condition rather than a silent default

The gene set comes from the sequencing cohort for both. The detection
threshold is written for RSEM and does nothing to microarray intensities,
which floor around 4.56, so deriving it from METABRIC would filter nothing.
"""

from __future__ import annotations

import argparse
import json
import time as clock
from pathlib import Path

import numpy as np

from prognostic import data as D
from prognostic import protocols as P
from prognostic.screening import rank_genes

OUT = Path(__file__).resolve().parent.parent / "reports" / "03_external.json"
SIZES = (10, 50, 100)
INTERNAL_REPEATS = 10
N_BOOT = 1000


def internal_reference(expr, clinical, repeats):
    """The honest within-cohort line, on exactly the gene set used externally."""
    per_size = {size: [] for size in SIZES}
    for seed in range(repeats):
        scores = P.run_protocol("honest_random", expr, clinical, SIZES, seed)
        for size, value in scores.items():
            per_size[size].append(value)
    return {
        str(size): {
            "mean": float(np.mean(values)),
            "p2.5": float(np.percentile(values, 2.5)),
            "p97.5": float(np.percentile(values, 97.5)),
            "n_repeats": repeats,
        }
        for size, values in per_size.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=INTERNAL_REPEATS)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    tcga, metabric = D.load_cached("tcga"), D.load_cached("metabric")
    genes = P.detected_genes(tcga.expr).intersection(metabric.expr.columns)
    cohorts = {
        "tcga": (tcga.expr[genes], tcga.clinical),
        "metabric": (metabric.expr[genes], metabric.clinical),
    }
    print(
        f"shared gene set from TCGA detection: {len(genes)} genes "
        f"(METABRIC alone would filter "
        f"{len(metabric.expr.columns) - len(P.detected_genes(metabric.expr))})"
    )

    results = {
        "endpoint": D.ENDPOINT,
        "n_genes": int(len(genes)),
        "signature_sizes": list(SIZES),
        "n_boot": args.n_boot,
        "internal": {},
        "external": {},
    }

    started = clock.time()
    for name, (expr, clinical) in cohorts.items():
        results["internal"][name] = internal_reference(expr, clinical, args.repeats)
        shown = "  ".join(
            f"k={k}: {results['internal'][name][str(k)]['mean']:.3f}" for k in SIZES
        )
        print(f"  internal honest {name:9s} {shown}   ({clock.time() - started:.0f}s)")

    for train_name, test_name in (("tcga", "metabric"), ("metabric", "tcga")):
        train_expr, train_clin = cohorts[train_name]
        test_expr, test_clin = cohorts[test_name]

        # Screening on the whole training cohort is not a leak here: the
        # evaluation cohort is a different study, not a held-out slice.
        ranking = rank_genes(
            train_expr,
            train_clin["time"].to_numpy(),
            train_clin["event"].to_numpy(),
        )
        direction = f"{train_name}_to_{test_name}"
        results["external"][direction] = {}

        for size in SIZES:
            model = P.fit_risk_model(
                train_expr,
                train_clin["time"].to_numpy(),
                train_clin["event"].to_numpy(),
                ranking[:size],
            )
            entry = {}
            for rescale in ("train", "cohort"):
                risk = model.risk(test_expr, rescale=rescale)
                entry[rescale] = P.bootstrap_c_index(
                    risk,
                    test_clin["time"].to_numpy(),
                    test_clin["event"].to_numpy(),
                    n_boot=args.n_boot,
                    seed=size,
                )
            results["external"][direction][str(size)] = entry

        shown = "  ".join(
            f"k={k}: native {results['external'][direction][str(k)]['train']['point']:.3f} "
            f"/ cohort-z {results['external'][direction][str(k)]['cohort']['point']:.3f}"
            for k in SIZES
        )
        print(f"  external {direction:22s} {shown}")

    # What the external step costs, against the honest internal line of the
    # cohort the model was trained on.
    results["external_drop_vs_internal"] = {
        direction: {
            str(size): {
                rescale: round(
                    results["internal"][direction.split("_to_")[0]][str(size)]["mean"]
                    - results["external"][direction][str(size)][rescale]["point"],
                    4,
                )
                for rescale in ("train", "cohort")
            }
            for size in SIZES
        }
        for direction in results["external"]
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
