"""Draws rewrites.png from results.json: how often each method adds or drops something."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
res = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["methods"]
order = ["True bullet, unchanged", "Nemotron 3 Nano 4B, careful prompt", "Qwen3 4B, careful prompt",
         "Nemotron 3 Nano 4B, plain prompt", "Qwen3 4B, plain prompt",
         "Nemotron 3 Nano 4B, plain prompt, then the checker", "Qwen3 4B, plain prompt, then the checker"]
names = order[::-1]
made = [100 * res[n]["made_up"] / res[n]["bullets"] for n in names]
drop = [100 * res[n]["dropped_a_fact"] / res[n]["bullets"] for n in names]
color = ["#8a8f98" if n.startswith("True") else ("#1f4e9c" if "checker" in n else "#5b8fd6") for n in names]
labels = [n.replace(", then the checker", " + checker") for n in names]

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw={"wspace": 0.06})
for ax, vals, title in [(a, made, "Says something the bullet doesn't"), (b, drop, "Drops a number, tool or method the bullet has")]:
    ax.barh(labels, vals, color=color, height=0.62)
    for y, v in enumerate(vals):
        ax.text(v + 2, y, f"{v:.0f}%", va="center", fontsize=10, color="#222")
    ax.set_title(title, fontsize=11, loc="left", color="#222")
    ax.set_xlim(0, 112)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", length=0, labelsize=10)
fig.text(0.01, -0.02, "50 rewrites each: 10 made-up resume bullets x 5 made-up postings. \"+ checker\" keeps a rewrite only when the checker finds nothing added or dropped, and the true bullet otherwise.",
         fontsize=8.5, color="#555")
fig.savefig(HERE / "rewrites.png", dpi=150, bbox_inches="tight")
print("wrote rewrites.png")
