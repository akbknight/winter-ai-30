"""Draw the two pictures from look.json.

  name_it.png    how often you can name a piece's expert from a clue, in the first and last layer
  experts.png    which expert works on which part of a filing, layer by layer, in the first run
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).parent
INK, SOFT, GRID, AXIS, LIGHT, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9ec5f4", "#257de0"
SHADES = LinearSegmentedColormap.from_list("one blue", ["#ffffff", "#cfe2f8", "#7fb2ee", BLUE, "#0b3f7d"])
SOURCE = "H-1B filings from July to September 2026 that the nets never saw. Source: U.S. Department of Labor."
CLUES = {"nothing": "Nothing", "the kind of job": "The filing's occupation", "the part of the filing": "Which part the net is guessing", "the piece": "The piece itself"}


def style():
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11.5, "text.color": INK})


def name_it(look):
    runs = look["runs"]
    last = len(runs[0]["shares"]) - 1
    rows = [(CLUES[c], [float(np.mean([run["name_it"][c][n] for run in runs])) for n in (0, last)]) for c in runs[0]["name_it"]]
    style()
    fig, ax = plt.subplots(figsize=(10.8, 5.6), facecolor="white")
    for y, (name, (first, final)) in enumerate(reversed(rows)):
        for dy, value, color in ((0.17, first, BLUE), (-0.17, final, LIGHT)):
            ax.barh(y + dy, value, height=0.32, color=color, zorder=2)
            ax.annotate(f"{value:.0f}%", (value, y + dy), xytext=(7, 0), textcoords="offset points", va="center", fontsize=10.5, weight="semibold" if color == BLUE else "normal")
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"{t}%" for t in range(0, 101, 20)])
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=SOFT)
    ax.tick_params(axis="y", labelcolor=INK, pad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=LIGHT)], labels=["First layer", "Last layer"],
              loc="lower right", frameon=False, fontsize=10.5)
    fig.suptitle("The word picks the expert far more than the job does", x=0.03, y=0.972, ha="left", fontsize=16.5, weight="semibold")
    fig.text(0.03, 0.876, f"Knowing only this, how often can you name the expert that counts most for a piece? Average of three runs, {look['filings']:,} filings", color=SOFT, fontsize=11)
    fig.text(0.03, 0.022, SOURCE, color=SOFT, fontsize=9)
    fig.subplots_adjust(left=0.235, right=0.965, top=0.845, bottom=0.125)
    fig.savefig(HERE / "name_it.png", dpi=160)


def in_order(table):
    """Experts have no order of their own, so put the ones that do most of the title first, then the employer, and so on."""
    main = table.argmax(0)
    return sorted(range(table.shape[1]), key=lambda e: (main[e], -table[main[e], e]))


def experts(look):
    parts, top = list(look["parts"]), 100
    layers = [2 * np.array(layer) for layer in look["runs"][0]["shares"]]  # out of 100 pieces of a part, how many each expert works on
    count = layers[0].shape[1]
    style()
    fig, axes = plt.subplots(1, len(layers), figsize=(10.8, 5.6), facecolor="white")
    for n, (ax, table) in enumerate(zip(np.atleast_1d(axes), layers)):
        table = table[:, in_order(table)].T
        ax.imshow(table, cmap=SHADES, vmin=0, vmax=top, aspect="auto")
        for e in range(count):
            for p in range(len(parts)):
                ax.text(p, e, f"{table[e, p]:.0f}", ha="center", va="center", fontsize=9.5, color="white" if table[e, p] > 0.65 * top else INK if table[e, p] >= 25 else SOFT)
        ax.set_xticks(range(len(parts)), ["job" if p == "occupation" else p for p in parts], fontsize=9.5, rotation=38, ha="left", rotation_mode="anchor")
        ax.xaxis.tick_top()
        ax.set_yticks([])
        ax.set_xticks(np.arange(len(parts) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(count + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0, colors=SOFT)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel(f"Layer {n + 1}", color=INK, labelpad=9)
    fig.suptitle("Experts lean toward parts of a filing, and one takes nearly all the pay", x=0.03, y=0.972, ha="left", fontsize=16.5, weight="semibold")
    fig.text(0.03, 0.876, f"Out of every 100 pieces read while guessing each part, how many each of a layer's {count} experts works on. A piece goes to two, so even would be 25.",
             color=SOFT, fontsize=11)
    fig.text(0.03, 0.055, "Guessing the pay starts from one piece, the mark that ends the occupation, so the router sees the same piece every time. \"Job\" is the occupation.", color=SOFT, fontsize=9)
    fig.text(0.03, 0.022, f"The first of three runs, on {look['filings']:,} filings. " + SOURCE, color=SOFT, fontsize=9)
    fig.subplots_adjust(left=0.03, right=0.975, top=0.745, bottom=0.155, wspace=0.09)
    fig.savefig(HERE / "experts.png", dpi=160)


if __name__ == "__main__":
    look = json.loads((HERE / "look.json").read_text(encoding="utf-8"))
    name_it(look)
    experts(look)
