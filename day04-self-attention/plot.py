"""Draw word_order.png from results.json: every net on the titles as written, and on the same titles read backwards."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
INK, SOFT, GRID, AXIS, GRAY, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#767676", "#257de0"
ROWS = (("average", "Average of\nthe words"), ("attention, order hidden", "Attention, word\norder hidden"), ("attention", "Attention"))


def mean(runs, model, key):
    values = [key(r) for r in runs if r["model"] == model and not r["employer"]]
    return 100 * sum(values) / len(values)


def main():
    r = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK})
    fig, ax = plt.subplots(figsize=(10.8, 4.9), facecolor="white")
    for y, (model, _) in zip((2, 1, 0), ROWS):
        written, back = mean(r["test"], model, lambda x: x["all"]), mean(r["test"], model, lambda x: x["backwards"]["all"])
        same = f"{written:.1f}" == f"{back:.1f}"
        ax.plot([back, written], [y, y], color=AXIS, lw=2, zorder=2)
        # Where both results are the same, the gray dot shows as a ring around the blue one.
        ax.plot(back, y, "o", ms=19 if same else 12, color=GRAY, mec="white", mew=2, zorder=3, label="Read backwards" if y == 0 else None)
        ax.plot(written, y, "o", ms=12, color=BLUE, mec="white", mew=2, zorder=4, label="As written" if y == 0 else None)
        ax.annotate(f"{written:.1f}%" + (" both ways" if same else ""), (written, y), xytext=(16, 0), textcoords="offset points", va="center", weight="semibold")
        if not same:
            ax.annotate(f"{back:.1f}%", (back, y), xytext=(-12, 0), textcoords="offset points", va="center", ha="right", bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax.set_xlim(78, 83)
    ax.set_xticks(range(78, 84), [f"{t}%" for t in range(78, 84)])
    ax.set_ylim(-0.6, 2.6)
    ax.set_yticks([2, 1, 0], [n for _, n in ROWS])
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=SOFT)
    ax.tick_params(axis="y", labelcolor=INK, pad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    fig.suptitle("Attention learned the word order, but it barely helped", x=0.03, y=0.972, ha="left", fontsize=17, weight="semibold")
    fig.text(0.03, 0.852, f"Accuracy at guessing the occupation group from the job title, on {r['test_rows']:,} H-1B filings from July to September 2026", color=SOFT, fontsize=11.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.021, 0.845), ncols=2, frameon=False, handletextpad=0.2, columnspacing=1.6)
    fig.text(0.03, 0.026, "Source: U.S. Department of Labor LCA disclosure data, FY2026 Q3 and Q4. Trained on April to June. Every number is the average of three runs.",
             color=SOFT, fontsize=9)
    fig.subplots_adjust(left=0.155, right=0.975, top=0.735, bottom=0.165)
    fig.savefig(HERE / "word_order.png", dpi=160)


if __name__ == "__main__":
    main()
