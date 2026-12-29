"""Draw parser.png from results.json: for each method, how often it was right, wrong, or gave no answer."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
NAMES = {"nemotron-3-nano:4b": "Nemotron 3 Nano 4B", "qwen3:4b-instruct-2507-q4_K_M": "Qwen3 4B Instruct"}
INK, MUTED = "#1f2328", "#59636e"
RIGHT, WRONG, NONE = "#257de0", "#f47230", "#d0d7de"  # gray is for no answer


def label(name: str) -> str:
    for key, nice in NAMES.items():
        name = name.replace(key, nice)
    name = name.replace('"onsite"', '"on-site"')
    return name[0].upper() + name[1:]


def parts(m: dict, key: str) -> tuple[float, float, float]:
    """The shares right, wrong and with no answer, in percent."""
    n = max(m[key]["n"], 1)
    right = m[key]["right"]
    none = m["pay"]["outcomes"].get("said none", 0) if key == "pay" else m["workplace"]["n"] - m["workplace"]["answered"]
    return 100 * right / n, 100 * (n - right - none) / n, 100 * none / n


def main() -> None:
    methods = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["methods"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
    for ax, (key, heading) in zip(axes, (("pay", "Base pay: both numbers and the period"), ("workplace", "Workplace: remote, hybrid or on-site"))):
        rows = [(label(n), parts(m, key)) for n, m in methods.items() if not (key == "pay" and n.startswith("always"))]
        ys = list(range(len(rows)))[::-1]
        for y, (_, (right, wrong, none)) in zip(ys, rows):
            left = 0
            for share, color in ((right, RIGHT), (wrong, WRONG), (none, NONE)):
                ax.barh(y, share, left=left, color=color, height=0.62, edgecolor="white", linewidth=2)
                left += share
            notes = [f"{wrong:.1f}% wrong" if wrong else "", f"{none:.1f}% no answer" if none else ""]
            if right >= 20:
                ax.text(1.5, y, f"{right:.1f}% right", va="center", fontsize=9.5, color="white", weight="bold")
            else:
                notes.insert(0, f"{right:.1f}% right")
            ax.text(102, y, ", ".join(n for n in notes if n), va="center", fontsize=9, color=MUTED)
        ax.set_yticks(ys, [name for name, _ in rows], fontsize=10, color=INK)
        ax.set_xlim(0, 192)
        ax.set_xticks([])
        n = next(iter(methods.values()))[key]["n"]
        ax.set_title(f"{heading}, {n} postings", fontsize=11, color=INK, loc="left")
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(sys.argv[1] if len(sys.argv) > 1 else "Rules against small local models, on postings neither saw while being built",
                 x=0.01, ha="left", fontsize=13, color=INK, weight="bold")
    fig.legend(handles=[Patch(color=c, label=t) for c, t in ((RIGHT, "right"), (WRONG, "wrong"), (NONE, "no answer"))],
               loc="upper right", ncol=3, frameon=False, fontsize=10)
    fig.text(0.01, 0.02, "Right means the same answer the employer entered in its own hiring system. Data: public Ashby and Lever job feeds, December 2026.",
             fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(HERE / "parser.png", dpi=110)
    print("parser.png")


if __name__ == "__main__":
    main()
