"""What does a signature of random genes score?

Venet, Dumont and Detours showed in 2011 that most random gene expression
signatures are significantly associated with breast cancer outcome. If that
holds here, then "our signature predicts survival" is not evidence of
anything, and the only meaningful question is whether a selected signature
beats a random one of the same size.

The random sets are drawn from exactly the genes the real screen chose from,
fitted with the same model, and scored on the same held-out samples under the
same honest protocol. The only difference is that no outcome was consulted
when picking the genes; their weights are still fitted to survival. Several splits are used rather than one, because a null
distribution measured on a single split describes that split.
"""

from __future__ import annotations

import argparse
import json
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from prognostic import data as D
from prognostic import protocols as P
from prognostic.screening import rank_genes

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def out_path(cohort: str) -> Path:
    """The first cohort keeps the bare filename that the figures read."""
    suffix = "" if cohort == "tcga" else f"_{cohort}"
    return REPORTS / f"02_random_signatures{suffix}.json"


SIZES = (10, 50, 100)
N_RANDOM = 100  # per split; 100 x 5 splits = 500 per length, which is
                # what the committed results and the README report
N_SPLITS = 5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", default="tcga")
    parser.add_argument("--n-random", type=int, default=N_RANDOM)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    args = parser.parse_args()

    cohort = D.load_cached(args.cohort)
    expr = P.prefilter(cohort.expr)
    clinical = cohort.clinical
    genes = np.asarray(expr.columns)

    print(
        f"{args.cohort}: {args.n_random} random signatures x {args.n_splits} splits "
        f"x {len(SIZES)} sizes, drawn from {len(genes)} genes"
    )

    selected: dict[int, list[float]] = {size: [] for size in SIZES}
    random_scores: dict[int, list[float]] = {size: [] for size in SIZES}
    started = clock.time()

    for split_seed in range(args.n_splits):
        train, test = P.random_split(expr.index, split_seed)
        train_time = clinical.loc[train, "time"].to_numpy()
        train_event = clinical.loc[train, "event"].to_numpy()
        test_time = clinical.loc[test, "time"].to_numpy()
        test_event = clinical.loc[test, "event"].to_numpy()

        # The selected signature, scored the honest way on this same split.
        ranking = rank_genes(expr.loc[train], train_time, train_event)
        for size in SIZES:
            model = P.fit_risk_model(
                expr.loc[train], train_time, train_event, ranking[:size]
            )
            selected[size].append(
                P.c_index(model, expr.loc[test], test_time, test_event)
            )

        # Signatures of the same size, genes picked without survival. Drawn from
        # a generator seeded per split so a rerun reproduces the same sets.
        rng = np.random.default_rng(1000 + split_seed)
        for _ in range(args.n_random):
            for size in SIZES:
                picked = pd.Index(rng.choice(genes, size=size, replace=False))
                model = P.fit_risk_model(
                    expr.loc[train], train_time, train_event, picked
                )
                random_scores[size].append(
                    P.c_index(model, expr.loc[test], test_time, test_event)
                )

        done = split_seed + 1
        print(
            f"  split {done}/{args.n_splits} done "
            f"({clock.time() - started:.0f}s elapsed)"
        )

    results = {
        "cohort": args.cohort,
        "endpoint": D.ENDPOINT,
        "n_random_per_split": args.n_random,
        "n_splits": args.n_splits,
        "n_genes_pool": int(len(genes)),
        "sizes": {},
    }

    for size in SIZES:
        null = np.asarray(random_scores[size])
        chosen = float(np.mean(selected[size]))
        # How many random signatures reach the selected one. This is the number
        # that decides whether the screen bought anything at all.
        beaten = float((null >= chosen).mean())
        # The pooled fraction compares scores from five different test sets with
        # one average. This one compares within each split, then averages.
        by_split = null.reshape(args.n_splits, args.n_random)
        within = [
            float((by_split[s] >= selected[size][s]).mean())
            for s in range(args.n_splits)
        ]
        results["sizes"][str(size)] = {
            "selected_mean": chosen,
            "selected_per_split": [round(v, 4) for v in selected[size]],
            "random_mean": float(null.mean()),
            "random_sd": float(null.std(ddof=1)),
            "random_p2.5": float(np.percentile(null, 2.5)),
            "random_p97.5": float(np.percentile(null, 97.5)),
            "random_above_half": float((null > 0.5).mean()),
            "fraction_random_matching_selected": beaten,
            "fraction_matching_within_split": within,
            "fraction_matching_within_split_mean": float(np.mean(within)),
            "n_random_total": int(len(null)),
            # The whole distribution, not just its summary: the histogram in
            # the figures is drawn from this, and a summary cannot be redrawn.
            "values": [round(float(v), 4) for v in null],
        }
        print(
            f"  k={size:3d}  selected {chosen:.3f} | random {null.mean():.3f} "
            f"[{np.percentile(null, 2.5):.3f}, {np.percentile(null, 97.5):.3f}] | "
            f"{(null > 0.5).mean():.0%} of random beat a coin flip | "
            f"{beaten:.1%} match the selected one"
        )

    out = out_path(args.cohort)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {out.name}")


if __name__ == "__main__":
    main()
