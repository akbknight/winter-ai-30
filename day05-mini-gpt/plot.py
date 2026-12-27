"""Draw which_job.png from match.json: how often each method picks the right job out of ten."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
INK, SOFT, GRID, AXIS, GRAY, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9b9b9", "#257de0"


def mean(values):
    return sum(values) / len(values)


def main():
    m = json.loads((HERE / "match.json").read_text(encoding="utf-8"))
    jobs = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["jobs"]["test"]
    rows = [("Guessing", m["guessing"], GRAY), ("Counting what comes next", m["counting"], GRAY), ("The small GPT", mean(m["gpt"]), BLUE),
            ("Words in common", m["shared_words"]["test"], GRAY), ("The small GPT + words", mean([b["test"] for b in m["both"]]), BLUE)]
    note = "Source: O*NET 31.1 Database, U.S. Department of Labor. The GPT numbers are the average of three runs."
    if "ready_made" in m:  # only there after match.py --ready
        ready = m["ready_made"]
        rows += [("Ready-made model", ready["test"][ready["pick"]], GRAY), ("Ready-made model + words", ready["with_words"]["test"], GRAY)]
        note += " The ready-made model is Qwen3 Embedding 0.6B."
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11.5, "text.color": INK})
    fig, ax = plt.subplots(figsize=(10.8, 5.6), facecolor="white")
    for y, (name, value, color) in enumerate(reversed(rows)):
        ax.barh(y, value, height=0.6, color=color, zorder=2)
        ax.annotate("10%" if name == "Guessing" else f"{value:.1f}%", (value, y), xytext=(8, 0), textcoords="offset points", va="center", weight="semibold")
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
    fig.suptitle("Alone, the small GPT loses to matching words. Together they gain 10 points.", x=0.03, y=0.972, ha="left", fontsize=16.5, weight="semibold")
    fig.text(0.03, 0.876, f"Which of ten jobs does this line come from? Share right, on {m['questions']:,} lines from {jobs} occupations the GPT never saw", color=SOFT, fontsize=11.5)
    fig.text(0.03, 0.022, note, color=SOFT, fontsize=9)
    fig.subplots_adjust(left=0.225, right=0.965, top=0.845, bottom=0.125)
    fig.savefig(HERE / "which_job.png", dpi=160)


if __name__ == "__main__":
    main()
