"""Draw sponsorship.png: how each method did on the test, and how often each kind of job says no.

  python plot.py ["title"]          reads results.json and census.json
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f2328", "#59636e"
NAMES = {"nemotron-3-nano:4b": "Nemotron 3 Nano 4B", "qwen3:4b-instruct-2507-q4_K_M": "Qwen3 4B Instruct"}


def nice(name: str) -> str:
    for k, v in NAMES.items():
        name = name.replace(k, v)
    return name[0].upper() + name[1:]


def main() -> None:
    res = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    census = json.loads((HERE / "census.json").read_text(encoding="utf-8"))
    title = sys.argv[1] if len(sys.argv) > 1 else "What job postings say about visa sponsorship"
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 10.6), gridspec_kw={"height_ratios": [6, 11.5], "hspace": 0.3})

    methods = list(res["methods"].items())
    for i, (name, r) in enumerate(methods):
        y = len(methods) - 1 - i
        right_pct = 100 * r["share"]
        top.barh(y, right_pct, color=BLUE, height=0.62, edgecolor="white", linewidth=2)
        top.barh(y, 100 - right_pct, left=right_pct, color=ORANGE, height=0.62, edgecolor="white", linewidth=2)
        top.text(1.5, y, f"{right_pct:.1f}% right", va="center", fontsize=9.5, color="white", weight="bold")
        no = r["no"]
        note = f"finds {100 * no['recall']:.1f}% of the no's" if no["recall"] is not None else ""
        if no["precision"] is not None:
            note += f"; {100 * no['precision']:.1f}% of its no's are right"
        top.text(102, y, note, va="center", fontsize=9, color=MUTED)
    top.set_yticks(range(len(methods)), [nice(n) for n, _ in methods][::-1], fontsize=10, color=INK)
    top.set_xlim(0, 150)
    top.set_xticks([])
    top.set_title(f"Right answers on {res['methods']['rules']['n']} test postings (blue right, orange wrong)", fontsize=11.5, color=INK, pad=10, loc="left")

    kinds = [(k, v) for k, v in census["kinds"].items() if v["n"] >= 300] or list(census["kinds"].items())
    kinds.sort(key=lambda kv: kv[1]["share_no"])
    for y, (name, r) in enumerate(kinds):
        bold = name == "All U.S. postings"
        bottom.barh(y, 100 * r["share_no"], color=BLUE, height=0.62)
        bottom.text(100 * r["share_no"] + 0.4, y, f"{100 * r['share_no']:.1f}%   ({r['n']:,} postings)",
                    va="center", fontsize=9, color=INK if bold else MUTED, weight="bold" if bold else "normal")
    bottom.set_yticks(range(len(kinds)), [k for k, _ in kinds], fontsize=10, color=INK)
    for label, (name, _) in zip(bottom.get_yticklabels(), kinds):
        label.set_weight("bold" if name == "All U.S. postings" else "normal")
    most = max([100 * v["share_no"] for _, v in kinds] + [1])
    bottom.set_xlim(0, most * 1.45)
    bottom.set_xticks([])
    bottom.set_title(f"Share of {census['postings']:,} U.S. postings that say no, by kind of job", fontsize=11.5, color=INK, pad=10, loc="left")

    for ax in (top, bottom):
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle(title, x=0.01, y=0.985, ha="left", fontsize=14, weight="bold", color=INK)
    fig.text(0.01, 0.01, "No: the job won't sponsor a visa, or needs citizenship, a green card, U.S.-person status or a security clearance.\n"
             "Bottom: the phrase list, with four sentences it misreads put right. Test postings come from employers nothing was tuned on.\n"
             "Data: public Ashby, Lever and Greenhouse job feeds, December 2026.", fontsize=9, color=MUTED)
    fig.savefig(HERE / "sponsorship.png", dpi=110, bbox_inches="tight")
    print("sponsorship.png")


if __name__ == "__main__":
    main()
