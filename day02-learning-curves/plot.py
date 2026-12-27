"""Draw learning_curve.png from results.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LINES = ((True, "Title + employer name", "#f47230"), (False, "Title only", "#257de0"))


def main():
    r = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.6), sharey=True, facecolor="white")
    panels = (("june", f"All June filings ({r['june_rows']:,})"),
              ("june_often", f"Common titles only ({r['often_rows']:,} filings)"))
    for ax, (key, name) in zip(axes, panels):
        for employer, label, color in LINES:
            rows = [c for c in r["curve"] if c["employer"] is employer]
            x, y = [c["size"] for c in rows], [100 * c[key] for c in rows]
            ax.plot(x, y, color=color, lw=2, label=label, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            ax.plot(x, y, "o", ms=8.5, color=color, mec="white", mew=2, zorder=4)
            ax.annotate(f"{y[-1]:.1f}%", (x[-1], y[-1]), xytext=(11, 0), textcoords="offset points", va="center", weight="semibold")
        ax.set_title(name, loc="left", fontsize=12, weight="semibold", pad=10)
        ax.set_xscale("log")
        ax.set_xlim(800, 330_000)
        ax.set_xticks([1_000, 10_000, 100_000], ["1,000", "10,000", "100,000"])
        ax.minorticks_off()
        ax.set_ylim(74, 90.5)
        ax.set_yticks([75, 80, 85, 90], ["75%", "80%", "85%", "90%"])
        ax.set_xlabel("Filings used for training", color=SOFT, labelpad=8)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=SOFT)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    best = 100 * r["title_ceiling_often"]
    axes[1].axhline(best, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), zorder=2)
    axes[1].annotate(f"Best a title-only rule could do: {best:.1f}%", (880, best), xytext=(0, 6), textcoords="offset points", color=SOFT)
    fig.suptitle("From 30,000 filings on, the employer name helps more than extra rows", x=0.055, y=0.975, ha="left", fontsize=17, weight="semibold")
    fig.text(0.055, 0.868, "Accuracy at guessing the occupation group on June 2026 H-1B filings", color=SOFT, fontsize=11.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.046, 0.862), ncols=2, frameon=False, handlelength=1.4, columnspacing=1.8)
    fig.text(0.055, 0.022, "Source: U.S. Department of Labor LCA disclosure data, FY2026 Q3. Points are the average of three random samples; the last one uses every April and May filing.",
             color=SOFT, fontsize=9)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.735, bottom=0.165, wspace=0.09)
    fig.savefig(HERE / "learning_curve.png", dpi=160)


if __name__ == "__main__":
    main()
