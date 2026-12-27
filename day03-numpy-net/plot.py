"""Draw hidden_layer.png from results.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODELS = (("logistic", "Logistic regression", "#767676"), ("net", "Neural net with one hidden layer", "#257de0"))
ROWS = ((False, "Title only"), (True, "Title +\nemployer name"))


def mean(runs, model, employer, key):
    values = [r[key] for r in runs if r["model"] == model and r["employer"] is employer]
    return 100 * sum(values) / len(values)


def main():
    r = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.9), sharey=True, facecolor="white")
    panels = (("all", f"All {r['test_rows']:,} filings", 80), ("new_titles", f"The {r['new_title_rows']:,} with a title not seen in training", 71))
    for ax, (key, name, low) in zip(axes, panels):
        for y, (employer, _) in zip((1, 0), ROWS):
            ends = [mean(r["test"], m, employer, key) for m, _, _ in MODELS]
            ax.plot(ends, [y, y], color=AXIS, lw=2, zorder=2)
            for x, (_, label, color), side in zip(ends, MODELS, (-1, 1)):
                ax.plot(x, y, "o", ms=12, color=color, mec="white", mew=2, zorder=3, label=label if y else None)
                ax.annotate(f"{x:.1f}%", (x, y), xytext=(12 * side, 0), textcoords="offset points", va="center",
                            ha="left" if side > 0 else "right", weight="semibold" if side > 0 else "normal")
        ax.set_title(name, loc="left", fontsize=12, weight="semibold", pad=10)
        ax.set_xlim(low, low + 5)  # both panels cover 5 points, so the gaps can be compared
        ax.set_xticks(range(low, low + 6), [f"{t}%" for t in range(low, low + 6)])
        ax.set_ylim(-0.6, 1.6)
        ax.set_yticks([1, 0], [n for _, n in ROWS])
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=SOFT)
        ax.tick_params(axis="y", labelcolor=INK, pad=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
    fig.suptitle("The hidden layer helps a little. The employer name helps more.", x=0.03, y=0.972, ha="left", fontsize=17, weight="semibold")
    fig.text(0.03, 0.852, "Accuracy at guessing the occupation group on H-1B filings from July to September 2026", color=SOFT, fontsize=11.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.021, 0.845), ncols=2, frameon=False, handletextpad=0.2, columnspacing=1.6)
    fig.text(0.03, 0.026, "Source: U.S. Department of Labor LCA disclosure data, FY2026 Q3 and Q4. Trained on April to June. Neural net numbers are the average of three runs.",
             color=SOFT, fontsize=9)
    fig.subplots_adjust(left=0.135, right=0.975, top=0.68, bottom=0.165, wspace=0.1)
    fig.savefig(HERE / "hidden_layer.png", dpi=160)


if __name__ == "__main__":
    main()
