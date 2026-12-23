"""Render every figure from the result files.

No number is typed in here. If a figure and the README disagree, the figure is
right, because it was drawn from the JSON the experiment wrote.

Each figure is produced in a light and a dark variant from one palette, so the
set stays consistent wherever it ends up.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "fg": "#1a1a1a",
        "muted": "#6b6b6b",
        "grid": "#e2e2e2",
        "series": ["#b3261e", "#c9821a", "#2f6f4f", "#2d5d8a"],
        "null": "#9aa3ab",
    },
    "dark": {
        "bg": "#14171a",
        "fg": "#e8eaed",
        "muted": "#9aa0a6",
        "grid": "#2a2f34",
        "series": ["#f2645a", "#e8a83c", "#5fc08c", "#6fa8dc"],
        "null": "#5c646b",
    },
}

PROTOCOL_LABELS = {
    "apparent": "apparent (no hold-out)",
    "selection_leak": "split, but screened on everything",
    "honest_random": "screened inside training only",
    "honest_site": "and no site on both sides",
}


def style(ax, theme):
    ax.set_facecolor(theme["bg"])
    ax.figure.set_facecolor(theme["bg"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(theme["grid"])
    ax.tick_params(colors=theme["muted"])
    ax.grid(axis="y", color=theme["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for item in (ax.title, ax.xaxis.label, ax.yaxis.label):
        item.set_color(theme["fg"])


def titled(ax, text, theme):
    """Set a left-aligned title in the theme colour.

    The colour has to be passed here rather than fixed up afterwards.
    `ax.title` is the *centre* title artist; a title set with `loc="left"`
    lives in a separate one, so recolouring `ax.title` changes an artist that
    is never drawn and leaves a black title on a black background. The light
    variant hides this completely, which is how it survived a first pass.
    """
    ax.set_title(text, loc="left", fontsize=11, color=theme["fg"])


def finish(ax, theme):
    """Recolour axis labels and legend once they exist."""
    for item in (ax.xaxis.label, ax.yaxis.label):
        item.set_color(theme["fg"])
    legend = ax.get_legend()
    for text in legend.get_texts() if legend else []:
        text.set_color(theme["fg"])


def save(fig, name, theme_name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}-{theme_name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def figure_protocols(data, theme_name):
    """Four protocols at three signature lengths.

    Error bars rather than a shaded band: there are three measured lengths, and
    filling between them would draw a curve through values nobody computed.
    The four protocols are nudged apart on the x axis because the two honest
    ones land on top of each other, which is itself one of the findings.
    """
    theme = THEMES[theme_name]
    sizes = data["signature_sizes"]
    positions = range(len(sizes))
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    style(ax, theme)
    ax.grid(axis="x", visible=False)

    offsets = [-0.09, -0.03, 0.03, 0.09]
    for i, (name, label) in enumerate(PROTOCOL_LABELS.items()):
        per = data["protocols"][name]
        xs = [p + offsets[i] for p in positions]
        means = [per[str(k)]["mean"] for k in sizes]
        lows = [per[str(k)]["mean"] - per[str(k)]["p2.5"] for k in sizes]
        highs = [per[str(k)]["p97.5"] - per[str(k)]["mean"] for k in sizes]
        colour = theme["series"][i]
        ax.errorbar(
            xs, means, yerr=[lows, highs] if name != "apparent" else None,
            fmt="o-", color=colour, label=label, lw=2, markersize=6,
            capsize=3, elinewidth=1.4, zorder=3 + i,
        )

    ax.axhline(0.5, color=theme["muted"], ls=":", lw=1.2, zorder=1)
    ax.annotate(
        "coin flip", (positions[0] - 0.18, 0.5), xytext=(0, 5),
        textcoords="offset points", color=theme["muted"], fontsize=9,
    )

    # The finding, drawn: what screening before the split is worth.
    last = str(sizes[-1])
    leak = data["protocols"]["selection_leak"][last]["mean"]
    honest = data["protocols"]["honest_random"][last]["mean"]
    x = positions[-1] + 0.22
    ax.annotate(
        "", xy=(x, leak), xytext=(x, honest),
        arrowprops=dict(arrowstyle="<->", color=theme["fg"], lw=1.4),
    )
    ax.text(
        x + 0.04, (leak + honest) / 2,
        f"{leak - honest:+.3f}\nfrom screening\nbefore the split",
        color=theme["fg"], fontsize=9, va="center",
    )

    ax.set_xticks(list(positions))
    ax.set_xticklabels([str(k) for k in sizes])
    ax.set_xlim(-0.35, len(sizes) - 0.35)
    ax.set_xlabel("genes in the signature")
    ax.set_ylabel("C-index")
    titled(
        ax,
        "One model, four validation protocols\n"
        f"{data['cohort'].upper()}, {data['n_events']} events, bars span "
        f"{data['protocols']['honest_random'][last]['n_repeats']} repeated splits",
        theme,
    )
    ax.legend(
        frameon=False, fontsize=9, loc="upper center",
        bbox_to_anchor=(0.42, -0.13), ncol=2,
    )
    finish(ax, theme)
    return save(fig, "01-protocols", theme_name)


def figure_random(data, theme_name, size="100"):
    theme = THEMES[theme_name]
    entry = data["sizes"][size]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    style(ax, theme)

    values = entry["values"]
    ax.hist(values, bins=34, color=theme["null"], edgecolor=theme["bg"], zorder=3)
    ax.axvline(0.5, color=theme["muted"], ls=":", lw=1.2, zorder=4)
    ax.annotate("coin flip", (0.5, 0), xytext=(-38, 6),
                textcoords="offset points", color=theme["muted"], fontsize=9)
    ax.axvline(
        entry["selected_mean"], color=theme["series"][0], lw=2.4, zorder=5,
        label=f"screened signature  {entry['selected_mean']:.3f}",
    )
    ax.set_xlabel("C-index on held-out samples")
    ax.set_ylabel(f"random signatures (of {entry['n_random_total']})")
    titled(
        ax,
        f"{size} genes picked at random do almost as well\n"
        f"{entry['random_above_half']:.0%} of random signatures beat a coin flip; "
        f"{entry['fraction_random_matching_selected']:.0%} match the screened mean",
        theme,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    finish(ax, theme)
    return save(fig, "02-random-signatures", theme_name)




DIRECTION_LABELS = {
    "tcga_to_metabric": "TCGA \u2192 METABRIC",
    "metabric_to_tcga": "METABRIC \u2192 TCGA",
}


def figure_external(data, theme_name):
    """Internal honest line against the external number, both directions."""
    theme = THEMES[theme_name]
    sizes = data["signature_sizes"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)

    for ax, (direction, label) in zip(axes, DIRECTION_LABELS.items()):
        style(ax, theme)
        ax.grid(axis="x", visible=False)
        train_cohort = direction.split("_to_")[0]
        positions = list(range(len(sizes)))

        internal = [data["internal"][train_cohort][str(k)]["mean"] for k in sizes]
        ax.plot(
            positions, internal, "o--", color=theme["series"][2], lw=2,
            label=f"internal honest ({train_cohort.upper()})", zorder=3,
        )

        for j, rescale in enumerate(("train", "cohort")):
            points = [data["external"][direction][str(k)][rescale] for k in sizes]
            xs = [p + (j - 0.5) * 0.10 for p in positions]
            ax.errorbar(
                xs, [e["point"] for e in points],
                yerr=[
                    [e["point"] - e["ci_low"] for e in points],
                    [e["ci_high"] - e["point"] for e in points],
                ],
                fmt="o-", color=theme["series"][j], lw=2, capsize=3,
                elinewidth=1.4, markersize=6, zorder=4 + j,
                label="external, native scale" if rescale == "train"
                else "external, cohort z-score",
            )

        ax.axhline(0.5, color=theme["muted"], ls=":", lw=1.2, zorder=1)
        ax.set_xticks(positions)
        ax.set_xticklabels([str(k) for k in sizes])
        ax.set_xlim(-0.4, len(sizes) - 0.6)
        ax.set_xlabel("genes in the signature")
        titled(ax, label, theme)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        finish(ax, theme)

    axes[0].set_ylabel("C-index")
    finish(axes[0], theme)
    fig.suptitle(
        "At 100 genes the score falls going into METABRIC, not going into TCGA",
        color=theme["fg"], fontsize=12, x=0.02, ha="left", y=1.04,
    )
    return save(fig, "03-external", theme_name)


def figure_calibration(data, theme_name):
    """Predicted against observed risk, primary horizon beside the secondary.

    The two are separate panels because one of them is not a fair test: at the
    longer horizon the external model predicts past its own training follow-up,
    and its label says so.
    """
    theme = THEMES[theme_name]
    panels = [(data["horizon_months"], data["models"], "primary")] + [
        (float(h), models, "secondary")
        for h, models in data["secondary_horizons"].items()
    ]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(5.4 * len(panels), 5.4), squeeze=False
    )

    for ax, (horizon, models, role) in zip(axes[0], panels):
        style(ax, theme)
        ax.plot([0, 1], [0, 1], ls=":", color=theme["muted"], lw=1.4, zorder=1)
        for i, (key, model) in enumerate(models.items()):
            bins = model["calibration"]
            y = [b["observed"] for b in bins]
            lo = [b["observed"] - b["observed_low"] for b in bins]
            hi = [b["observed_high"] - b["observed"] for b in bins]
            beyond = model["extrapolates_training_follow_up"]
            ax.errorbar(
                [b["predicted_mean"] for b in bins], y, yerr=[lo, hi],
                fmt="o--" if beyond else "o-", lw=2, capsize=3, elinewidth=1.4,
                color=theme["series"][0 if "external" in key else 2],
                markerfacecolor=theme["bg"] if beyond else None,
                label=model["label"] + (", extrapolated" if beyond else ""),
                zorder=3 + i,
            )
        ax.set_xlim(0.0, 0.9)
        ax.set_ylim(0.0, 0.9)
        ax.set_aspect("equal")
        ax.set_xlabel(f"predicted risk of death by {horizon:.0f} months")
        titled(ax, f"{horizon:.0f} months ({role})", theme)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        finish(ax, theme)

    axes[0][0].set_ylabel("observed (Kaplan-Meier)")
    finish(axes[0][0], theme)
    limit = data["tcga_max_supportable_months"]
    fig.suptitle(
        "The external model's risks are too spread out at five years\n"
        "METABRIC, quintiles of predicted risk; dotted line is perfect "
        f"calibration.\nTCGA follow-up supports {limit:.0f} months, so its "
        "120-month risks are extrapolated",
        color=theme["fg"], fontsize=11, x=0.06, ha="left", y=1.02,
    )
    return save(fig, "04-calibration", theme_name)


def figure_decision_curve(data, theme_name):
    """Net benefit against the two things a clinic can already do."""
    theme = THEMES[theme_name]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    style(ax, theme)
    horizon = data["horizon_months"]

    ax.axhline(0.0, color=theme["muted"], lw=1.2, ls=":", zorder=1)
    ax.annotate(
        "treat nobody", (0.06, 0), xytext=(0, 5), textcoords="offset points",
        color=theme["muted"], fontsize=9,
    )

    for i, (key, model) in enumerate(data["models"].items()):
        rows = model["net_benefit"]
        ax.plot(
            [r["threshold"] for r in rows], [r["net_benefit"] for r in rows],
            "-", lw=2, zorder=4 + i,
            color=theme["series"][0 if "external" in key else 2],
            label=model["label"],
        )
        # Each model is judged on its own patients, so each has its own
        # treat-everyone line: the held-out 30% is not the whole cohort.
        ax.plot(
            [r["threshold"] for r in rows], [r["treat_all"] for r in rows],
            color=theme["series"][0 if "external" in key else 2],
            lw=1.4, ls="--", alpha=0.7, zorder=2,
            label="treat everyone, same patients",
        )
        won = set(model["which_thresholds_beat_both"])
        ax.plot(
            [r["threshold"] for r in rows if r["threshold"] in won],
            [r["net_benefit"] for r in rows if r["threshold"] in won],
            "o", markersize=6, zorder=6 + i,
            color=theme["series"][0 if "external" in key else 2],
        )

    # Treat-all falls off a cliff at high thresholds and would flatten the rest.
    ax.set_ylim(-0.08, None)
    ax.set_xlabel("threshold probability at which a patient would be treated")
    ax.set_ylabel(f"net benefit at {horizon:.0f} months")
    titled(
        ax,
        "Does acting on the model beat treating everyone?\n"
        "METABRIC, 100-gene signature. Dots: beats both alternatives",
        theme,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    finish(ax, theme)
    return save(fig, "05-decision-curve", theme_name)


ARM_LABELS = {
    "clinical": "clinical variables, with age",
    "clinical_no_age": "clinical variables, no age",
    "age": "age alone",
    "npi": "Nottingham index",
    "signature": "100-gene signature",
    "combined": "clinical + signature",
}


def figure_baseline(data, theme_name):
    """Each arm against the free clinical variables, on the same splits."""
    theme = THEMES[theme_name]
    cohorts = list(data["cohorts"])
    fig, axes = plt.subplots(
        1, len(cohorts), figsize=(11.5, 5.2), sharex=True
    )
    fig.subplots_adjust(wspace=0.55)

    for ax, name in zip(axes, cohorts):
        style(ax, theme)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=theme["grid"], linewidth=0.8, zorder=0)
        arms = data["cohorts"][name]["arms"]
        order = [a for a in ARM_LABELS if a in arms]
        colours = {
            "clinical": theme["series"][3],
            "clinical_no_age": theme["series"][3],
            "age": theme["muted"],
            "npi": theme["muted"],
            "signature": theme["series"][0],
            "combined": theme["series"][2],
        }
        for i, arm in enumerate(order):
            entry = arms[arm]
            ax.errorbar(
                [entry["mean"]], [i],
                xerr=[[entry["mean"] - entry["p2.5"]], [entry["p97.5"] - entry["mean"]]],
                fmt="o", color=colours[arm], capsize=3, elinewidth=1.4,
                markersize=7, zorder=3,
            )
            ax.text(
                entry["mean"], i + 0.36, f"{entry['mean']:.3f}",
                color=theme["fg"], fontsize=9, ha="center",
            )
        ax.axvline(0.5, color=theme["muted"], ls=":", lw=1.2, zorder=1)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([ARM_LABELS[a] for a in order], fontsize=9)
        ax.set_ylim(-0.6, len(order) + 0.9)
        ax.invert_yaxis()
        ax.set_xlabel("C-index")
        contrast = data["cohorts"][name]["contrasts"]["combined_minus_clinical"]
        titled(ax, name.upper(), theme)
        ax.annotate(
            "signature added to clinical:\n"
            f"{contrast['mean']:+.3f} "
            f"[{contrast['p2.5']:+.3f}, {contrast['p97.5']:+.3f}]",
            xy=(0.98, 0.02), xycoords="axes fraction", fontsize=9,
            color=theme["fg"], va="bottom", ha="right",
        )
        finish(ax, theme)

    fig.suptitle(
        "Clinical variables beat the signature, and part of that lead is age",
        color=theme["fg"], fontsize=12, x=0.02, ha="left", y=1.0,
    )
    return save(fig, "06-clinical-baseline", theme_name)


def figure_two_diseases(per_disease, theme_name):
    """The same four protocols in two cancers."""
    theme = THEMES[theme_name]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True)

    for ax, (label, data) in zip(axes, per_disease.items()):
        style(ax, theme)
        ax.grid(axis="x", visible=False)
        sizes = data["signature_sizes"]
        positions = list(range(len(sizes)))
        for i, (name, text) in enumerate(PROTOCOL_LABELS.items()):
            per = data["protocols"][name]
            ax.plot(
                positions, [per[str(k)]["mean"] for k in sizes], "o-",
                color=theme["series"][i], lw=2, markersize=5,
                label=text if ax is axes[0] else None, zorder=3 + i,
            )
        ax.axhline(0.5, color=theme["muted"], ls=":", lw=1.2, zorder=1)
        ax.set_xticks(positions)
        ax.set_xticklabels([str(k) for k in sizes])
        ax.set_xlabel("genes in the signature")
        leak = (
            data["protocols"]["selection_leak"]["100"]["mean"]
            - data["protocols"]["honest_random"]["100"]["mean"]
        )
        titled(
            ax,
            f"{label}, {data['n_events']} events\n"
            f"selection leak worth {leak:+.3f}",
            theme,
        )
        finish(ax, theme)

    axes[0].set_ylabel("C-index")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    finish(axes[0], theme)
    fig.suptitle(
        "Same protocols, second disease: the ladder survives, its size does not",
        color=theme["fg"], fontsize=12, x=0.02, ha="left", y=1.04,
    )
    return save(fig, "07-two-diseases", theme_name)


def main() -> None:
    protocols = json.loads((REPORTS / "01_protocols.json").read_text())
    random_data = json.loads((REPORTS / "02_random_signatures.json").read_text())
    external = json.loads((REPORTS / "03_external.json").read_text())
    clinical = json.loads((REPORTS / "04_clinical_utility.json").read_text())
    baseline = json.loads((REPORTS / "06_clinical_baseline.json").read_text())
    luad = json.loads((REPORTS / "01_protocols_luad.json").read_text())

    written = []
    for theme_name in THEMES:
        written.append(figure_protocols(protocols, theme_name))
        written.append(figure_random(random_data, theme_name))
        written.append(figure_external(external, theme_name))
        written.append(figure_calibration(clinical, theme_name))
        written.append(figure_decision_curve(clinical, theme_name))
        written.append(figure_baseline(baseline, theme_name))
        written.append(
            figure_two_diseases(
                {"Breast (TCGA BRCA)": protocols, "Lung (TCGA LUAD)": luad},
                theme_name,
            )
        )
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
