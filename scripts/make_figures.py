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
        f"{entry['fraction_random_matching_selected']:.0%} match the screened one",
        theme,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    finish(ax, theme)
    return save(fig, "02-random-signatures", theme_name)


def main() -> None:
    protocols = json.loads((REPORTS / "01_protocols.json").read_text())
    random_data = json.loads((REPORTS / "02_random_signatures.json").read_text())

    written = []
    for theme_name in THEMES:
        written.append(figure_protocols(protocols, theme_name))
        written.append(figure_random(random_data, theme_name))
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
