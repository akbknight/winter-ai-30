"""Does attention help with job titles? The same words go into a net that averages them and into one that lets them look at each other first.

June picks the settings, with training on April and May. Then every model trains on April to June and is tested on July to September.

Usage: python train.py <data folder>
"""
import json
import sys
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from joblib import Parallel, delayed

from attention import TitleNet
from words import EMPLOYER, Words, read, reverse

HERE = Path(__file__).parent
MODELS = ("average", "attention, order hidden", "attention")
TRIES = [dict(zip(("letters", "hidden", "drop", "epochs"), t)) for t in product((False, True), (128, 256), (0.0, 0.5), (4, 8))]
SEEDS = (0, 1, 2)
WORKERS = 8


class Task:
    """Training filings and filings to check on, turned into grids of numbers."""

    def __init__(self, train, check, letters, employer):
        self.letters, self.employer = letters, employer
        self.words = Words(train, letters, employer)
        self.train, self.check = self.words.encode(train), self.words.encode(check)
        self.table = self.words.table()
        self.names, self.y = np.unique(train["label"].to_numpy(), return_inverse=True)
        self.truth = check["label"].to_numpy()
        self.seen = check["title"].is_in(train["title"].unique().implode()).to_numpy()
        self.length = ((self.check[0] >= 0) & (self.check[1] != EMPLOYER)).sum(axis=1)

    def score(self, guess):
        right = guess == self.truth
        return {"all": float(right.mean()), "seen_titles": float(right[self.seen].mean()), "new_titles": float(right[~self.seen].mean())}


def run(task, model, letters, hidden, drop, epochs, seed=0, keep=None):
    started = time.time()
    see = lambda place: np.where(place == EMPLOYER, EMPLOYER, 0) if model == "attention, order hidden" else place  # noqa: E731
    (word, place), (new_word, new_place) = task.train, task.check
    net = TitleNet(task.table, EMPLOYER + 1, len(task.names), heads=0 if model == "average" else 4, hidden=hidden, seed=seed)
    net.fit(word, see(place), task.y, epochs, drop=drop)
    guess = task.names[net.predict(new_word, see(new_place))]
    backwards = task.names[net.predict(reverse(new_word, new_place), see(new_place))]
    if keep:
        joblib.dump({"net": net, "words": task.words, "names": task.names}, keep, compress=3)
    return {"model": model, "employer": task.employer, "letters": letters, "hidden": hidden, "drop": drop, "epochs": epochs, "seed": seed, "weights": net.size(),
            **task.score(guess), "backwards": task.score(backwards), "changed_backwards": float((guess != backwards).mean()),
            "by_length": {str(n): float((guess == task.truth)[np.minimum(task.length, 6) == n].mean()) for n in range(1, 7)}, "seconds": round(time.time() - started, 1)}


def main():
    started, folder = time.time(), Path(sys.argv[1])
    spring, summer = read(folder / "lca_q3.parquet"), read(folder / "lca_q4.parquet")
    june = pl.col("date") >= "2026-06-01"
    pool = Parallel(n_jobs=WORKERS)
    early = {letters: Task(spring.filter(~june), spring.filter(june), letters, employer=False) for letters in (False, True)}
    tries = pool(delayed(run)(early[t["letters"]], model, **t) for t in sorted(TRIES, key=lambda t: -t["epochs"]) for model in ("average", "attention"))
    chosen = {}
    for model in ("average", "attention"):
        ranked = sorted((r for r in tries if r["model"] == model), key=lambda r: -r["all"])
        chosen[model] = {k: ranked[0][k] for k in TRIES[0]}
        print(f"June, {model}: best {ranked[0]['all']:.4f}, new titles {ranked[0]['new_titles']:.4f}, worst {ranked[-1]['all']:.4f}, chosen {chosen[model]}")
    chosen["attention, order hidden"] = chosen["attention"]
    print(f"{len(tries)} tries, {time.time() - started:.0f}s", flush=True)

    need = {(chosen[m]["letters"], e) for m in MODELS for e in (False, True)}
    tasks = {k: Task(spring, summer, *k) for k in need}
    final = pool(delayed(run)(tasks[chosen[m]["letters"], e], m, **chosen[m], seed=s, keep=folder / f"{m}_title.joblib" if m != MODELS[1] and not e and not s else None)
                 for e in (True, False) for s in SEEDS for m in MODELS)
    any_task = next(iter(tasks.values()))
    out = {"train_rows": spring.height, "test_rows": summer.height, "new_title_rows": int((~any_task.seen).sum()), "june_rows": len(early[True].truth),
           "rows_by_length": {str(n): int((np.minimum(any_task.length, 6) == n).sum()) for n in range(1, 7)},
           "chosen": chosen, "june_tries": tries, "test": final, "seconds": round(time.time() - started)}
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"July to September, {summer.height:,} filings, {out['new_title_rows']:,} with a new title")
    for r in sorted(final, key=lambda r: (r["employer"], MODELS.index(r["model"]), r["seed"])):
        print(f"  {r['model']:24} employer {r['employer']!s:5} seed {r['seed']}  all {r['all']:.4f}  seen {r['seen_titles']:.4f}  new {r['new_titles']:.4f}"
              f"  backwards {r['backwards']['all']:.4f} ({r['changed_backwards']:.1%} changed)  {r['weights']:,} weights  {r['seconds']}s")
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
