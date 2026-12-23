"""Run the same signature through four validation protocols.

One cohort, one model, one set of hyperparameters. The only things that change
are where the genes were chosen and how the split was drawn. Whatever
separates the four numbers is optimism.

Repeats exist because a single random split is itself a random variable: with
151 events in TCGA, two seeds can differ by more than the effect being
measured. Reporting one split would make the gap between protocols
indistinguishable from the gap between seeds, so every split-based protocol
runs many times and the spread is reported alongside the mean.
"""

from __future__ import annotations

import argparse
import json
import time as clock
from pathlib import Path

import numpy as np

from prognostic import data as D
from prognostic import protocols as P
from prognostic.screening import cox_score_z, rank_genes

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def out_path(cohort: str) -> Path:
    """The first cohort keeps the bare filename that the figures read."""
    suffix = "" if cohort == "tcga" else f"_{cohort}"
    return REPORTS / f"01_protocols{suffix}.json"


SIZES = (10, 50, 100)
REPEATS = 25


def summarise(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "p2.5": float(np.percentile(array, 2.5)),
        "p97.5": float(np.percentile(array, 97.5)),
        "n_repeats": int(len(array)),
        "values": [round(float(v), 4) for v in array],
    }


def filter_effect(cohort, expr) -> dict:
    """What the expression filter removes from a naive whole-cohort screen."""
    time = cohort.clinical["time"].to_numpy()
    event = cohort.clinical["event"].to_numpy()
    kept = set(expr.columns)
    naive_top = rank_genes(cohort.expr, time, event)[:100]
    return {
        "naive_top_100_removed": int(sum(g not in kept for g in naive_top)),
        "largest_abs_z_before": float(
            np.abs(cox_score_z(cohort.expr, time, event)).max()
        ),
        "largest_abs_z_after": float(np.abs(cox_score_z(expr, time, event)).max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", default="tcga")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args()

    cohort = D.load_cached(args.cohort)
    expr = P.prefilter(cohort.expr)
    clinical = cohort.clinical
    print(
        f"{args.cohort}: {expr.shape[0]} samples, {expr.shape[1]} genes after the "
        f"expression filter ({cohort.expr.shape[1] - expr.shape[1]} dropped), "
        f"{cohort.n_events} events"
    )

    results: dict = {
        "cohort": args.cohort,
        "endpoint": D.ENDPOINT,
        "n_samples": int(expr.shape[0]),
        "n_genes_screened": int(expr.shape[1]),
        "n_events": int(cohort.n_events),
        "penalizer": P.PENALIZER,
        "test_size": P.TEST_SIZE,
        "signature_sizes": list(SIZES),
        "expression_filter": filter_effect(cohort, expr),
        "protocols": {},
    }

    for name in P.PROTOCOLS:
        started = clock.time()
        repeats = 1 if name == "apparent" else args.repeats
        per_size: dict[int, list[float]] = {size: [] for size in SIZES}

        for seed in range(repeats):
            scores = P.run_protocol(name, expr, clinical, SIZES, seed)
            for size, value in scores.items():
                per_size[size].append(value)

        results["protocols"][name] = {
            str(size): summarise(values) for size, values in per_size.items()
        }
        elapsed = clock.time() - started
        shown = "  ".join(
            f"k={size}: {np.mean(values):.3f}" for size, values in per_size.items()
        )
        print(f"  {name:15s} {shown}   ({repeats} runs, {elapsed:.0f}s)")

    # The headline: how much of the apparent number survives each correction.
    apparent = {
        size: results["protocols"]["apparent"][str(size)]["mean"] for size in SIZES
    }
    results["optimism_vs_apparent"] = {
        name: {
            str(size): round(
                apparent[size] - results["protocols"][name][str(size)]["mean"], 4
            )
            for size in SIZES
        }
        for name in P.PROTOCOLS
        if name != "apparent"
    }

    out = out_path(args.cohort)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
