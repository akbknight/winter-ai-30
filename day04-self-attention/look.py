"""Where does each word look? Draws attention.png for the title attention gained the most filings on, against averaging, and the one it lost the most on.

Also prints the other facts in the README. Run train.py first, because this uses the two title-only nets it saves.

Usage: python look.py <data folder>
"""
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap

from words import read, split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
INK, SOFT = "#191919", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def grids(saved, titles):
    """The two number grids for a list of titles, as wide as the longest one."""
    word, place = saved["words"].encode(pl.DataFrame({"title": titles, "employer": [""] * len(titles)}))
    wide = (word >= 0).sum(axis=1).max()
    return word[:, :wide], place[:, :wide]


def answers(saved, titles):
    return saved["names"][saved["net"].predict(*grids(saved, titles))]


def word_orders(filings, enough=5):
    """Sets of words that were filed in more than one order. For each order: the words, the usual group and the number of filings."""
    groups = defaultdict(Counter)
    for title, label in filings.select("title", "label").iter_rows():
        groups[tuple(split(title))][label] += 1
    sets = defaultdict(list)
    for words, count in groups.items():
        if count.total() >= enough:
            sets[tuple(sorted(words))].append((" ".join(words), count.most_common(1)[0][0], count.total()))
    return [orders for orders in sets.values() if len(orders) > 1]


def pairs(filings, title):
    """For every two words of a title: the groups of the filings that have both."""
    found = {pair: Counter() for pair in combinations(split(title), 2)}
    for t, label in filings.select("title", "label").iter_rows():
        have = set(split(t))
        for pair, count in found.items():
            count[label] += have.issuperset(pair)
    return found


def draw(net, titles, notes):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "text.color": INK})
    heads = net["net"].heads
    fig, axes = plt.subplots(len(titles), heads, figsize=(10.8, 8.2), facecolor="white", squeeze=False)
    for line, title, note, top in zip(axes, titles, notes, (0.86, 0.42)):
        looks = net["net"].looks(*grids(net, [title]))[0]
        fig.text(0.03, top, title, fontsize=13, weight="semibold")
        fig.text(0.03, top - 0.03, note, color=SOFT)
        for h, ax in enumerate(line):
            ax.imshow(looks[h], cmap=BLUES, vmin=0, vmax=1)
            for (i, j), share in np.ndenumerate(looks[h]):
                ax.text(j, i, f"{share:.0%}", ha="center", va="center", fontsize=9.5, color="white" if share > 0.65 else INK)
            ax.set_xticks(range(len(looks[h])), split(title), rotation=40, ha="right", rotation_mode="anchor")
            ax.set_yticks(range(len(looks[h])), split(title) if h == 0 else [])
            ax.set_title(f"Head {h + 1}", loc="left", fontsize=10.5, color=SOFT)
            ax.tick_params(length=0, labelcolor=INK)
            ax.set_xticks(np.arange(len(looks[h]) - 1) + 0.5, minor=True)
            ax.set_yticks(np.arange(len(looks[h]) - 1) + 0.5, minor=True)
            ax.grid(which="minor", color="white", lw=2)
            ax.tick_params(which="minor", length=0)
            for side in ax.spines.values():
                side.set_visible(False)
    fig.suptitle("Where each word looks, in a title attention got right and one it got wrong", x=0.03, y=0.975, ha="left", fontsize=17, weight="semibold")
    fig.text(0.03, 0.915, "The word on the left is looking. Each row adds up to 100%.", color=SOFT, fontsize=11.5)
    fig.text(0.03, 0.015, "Source: U.S. Department of Labor LCA disclosure data, FY2026 Q3 and Q4. The net trained on April to June, titles from July to September.", color=SOFT, fontsize=9)
    for line, (low, high) in zip(axes, ((0.555, 0.785), (0.115, 0.345))):
        for h, ax in enumerate(line):
            ax.set_position([0.135 + h * 0.214, low, 0.2, high - low])
    fig.savefig(HERE / "attention.png", dpi=160)


def main():
    folder = Path(sys.argv[1])
    spring, summer = read(folder / "lca_q3.parquet"), read(folder / "lca_q4.parquet")
    nets = {m: joblib.load(folder / f"{m}_title.joblib") for m in ("average", "attention")}
    titles = summer["title"].unique(maintain_order=True).to_list()
    says = {m: dict(zip(titles, answers(net, titles))) for m, net in nets.items()}
    truth = defaultdict(Counter)
    for title, label in summer.select("title", "label").iter_rows():
        truth[title][label] += 1
    gain = {t: truth[t][says["attention"][t]] - truth[t][says["average"][t]] for t in titles}
    best, worst = max(titles, key=gain.get), min(titles, key=gain.get)
    known = set(spring["title"])

    notes = []
    for title in (best, worst):
        n, old, new = truth[title].total(), says["average"][title], says["attention"][title]
        notes.append(f"Attention says {new}, right for {truth[title][new]} of {n} filings. Averaging says {old}, right for {truth[title][old]}.")
        print(f"\n{title}\n  {notes[-1]} In training: {title in known}")
        for i, w in enumerate(split(title)):
            rest = " ".join(split(title)[:i] + split(title)[i + 1:])
            print(f"  without {w!r}: attention says {answers(nets['attention'], [rest])[0]}, averaging says {answers(nets['average'], [rest])[0]}")
        for pair, count in pairs(spring, title).items():
            group, most = count.most_common(1)[0]
            print(f"  training filings with {' and '.join(pair)}: {count.total():,}, {most:,} of them {group}")
    draw(nets["attention"], (best, worst), notes)

    common, filings = summer["title"].value_counts(sort=True).row(0)
    looks = nets["attention"]["net"].looks(*grids(nets["attention"], [common]))[0]
    print(f"\nMost filed title: {common} ({filings:,} filings). How each word looks at the first word, head by head:")
    for i, w in enumerate(split(common)):
        print(f"  {w}: " + ", ".join(f"{share:.0%}" for share in looks[:, i, 0]))
    sets = word_orders(spring)
    size = lambda orders: sum(n for _, _, n in orders)  # noqa: E731
    changed = [orders for orders in sets if len({group for _, group, _ in orders}) > 1]
    filings = sum(map(size, changed))
    print(f"\nSets of words filed in more than one order: {len(sets)}. The order changes the usual group in {len(changed)}.")
    print(f"  Those are {filings:,} of the {spring.height:,} training filings ({filings / spring.height:.1%}). The biggest: {max(changed, key=size)}")
    print(f"  The biggest where it changes nothing: {max((orders for orders in sets if orders not in changed), key=size)}")
    print(f"Filings won {sum(g for g in gain.values() if g > 0):,}, lost {-sum(g for g in gain.values() if g < 0):,}, over {len(titles):,} titles")


if __name__ == "__main__":
    main()
