"""Draws skills.png from results.json: which skills come together, and how well each method guesses a hidden one."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from skills import pct

HERE = Path(__file__).parent
res = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
h, c, t = res["together"]["heatmap"], res["counts"], res["test"]
names = h["skills"]
M = np.array([[np.nan if v is None else 100 * v for v in row] for row in h["share"]])

fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.5})
a.imshow(M, cmap="Blues", vmin=0, vmax=100)
a.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=9)
a.set_yticks(range(len(names)), names, fontsize=9)
for i in range(len(names)):
    for j in range(len(names)):
        if i != j:
            a.text(j, i, f"{pct(M[i, j] / 100)}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 55 else "#222")
a.set_title("Of the postings that ask for the skill on the left,\nthe % that also ask for the one below", loc="left", fontsize=11, color="#222")
a.tick_params(length=0)
for s in a.spines.values():
    s.set_visible(False)

ms = list(t["methods"])
vals = [100 * t["methods"][m]["top_3"] for m in ms]
b.barh(ms[::-1], vals[::-1], color=["#8a8f98" if m == "Most common skills" else "#2f6fbf" for m in ms[::-1]], height=0.55)
for y, v in enumerate(vals[::-1]):
    b.text(v + 1.5, y, f"{pct(v / 100)}%", va="center", fontsize=10, color="#222")
b.set_xlim(0, 100)
b.set_title("Hide one skill from a posting. How often is it\namong the top 3 guesses from its other skills?", loc="left", fontsize=11, color="#222")
b.spines[["top", "right", "bottom"]].set_visible(False)
b.tick_params(axis="x", bottom=False, labelbottom=False)
b.tick_params(axis="y", length=0, labelsize=10)
first, last = res["seen_between"]
fig.text(0.01, -0.13, f"{c['unique']:,} U.S. job postings for analyst, analytics and data roles from {c['employers']:,} employers, first seen {first} to {last}. "
         f"The test guesses for {t['test_postings']:,} postings from {t['test_employers']} employers whose postings weren't used to make the guesses.", fontsize=8.5, color="#555")
fig.savefig(HERE / "skills.png", dpi=150, bbox_inches="tight")
print("wrote skills.png")
