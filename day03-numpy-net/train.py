"""Does a hidden layer help? The same features go into day 1's logistic regression and into the hand-written net.

June picks the settings, with training on April and May. Then every model trains on April to June and is tested on July to September.

Usage: python train.py <data folder>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from joblib import Parallel, delayed

HERE = Path(__file__).parent
for day in ("day01-lca-baseline", "day02-learning-curves"):
    sys.path.insert(0, str(HERE.parent / day))
from common import clean, group  # noqa: E402
from curves import build, columns  # noqa: E402
from net import Net  # noqa: E402

TRIES = [{"hidden": h, "drop": d, "epochs": e} for h, d in ((0, 0.0), (32, 0.0), (32, 0.5), (128, 0.0), (128, 0.5)) for e in (4, 8)]
SEEDS = (0, 1, 2)
WORKERS = 6


def read(path):
    text = lambda c: pl.col(c).fill_null("").map_elements(clean, return_dtype=pl.String)  # noqa: E731
    return pl.read_parquet(path).filter(pl.col("VISA_CLASS") == "H-1B").select(
        text("JOB_TITLE").alias("title"), text("EMPLOYER_NAME").alias("employer"),
        pl.col("SOC_CODE").map_elements(group, return_dtype=pl.String).alias("label"),
        pl.col("DECISION_DATE").str.slice(0, 10).alias("date"))


class Task:
    """Training filings and filings to check on, turned into numbers the way day 2 did it."""

    def __init__(self, train, check, employer):
        keys = ["title", "employer", "label"] if employer else ["title", "label"]
        rows = train.group_by(keys).len().sort(keys)  # repeated filings merged and counted, as on days 1 and 2
        if not employer:
            rows = rows.with_columns(pl.lit("").alias("employer"))
        self.employer = employer
        features, self.baseline = build(employer)
        features.fit(columns(rows))  # learned from the training filings only
        numbers = lambda t: features.transform(columns(t)).tocsr().astype(np.float32)  # noqa: E731
        self.merged, self.merged_label, self.merged_count = numbers(rows), rows["label"].to_numpy(), rows["len"].to_numpy()
        self.names, self.y = np.unique(train["label"].to_numpy(), return_inverse=True)
        self.X, self.check = numbers(train), numbers(check)
        self.truth = check["label"].to_numpy()
        self.seen = check["title"].is_in(train["title"].unique().implode()).to_numpy()

    def score(self, guess):
        right = guess == self.truth
        return {"all": float(right.mean()), "seen_titles": float(right[self.seen].mean()), "new_titles": float(right[~self.seen].mean())}


def run_baseline(task):
    model = task.baseline.fit(task.merged, task.merged_label, sample_weight=task.merged_count)
    return {"model": "logistic", "employer": task.employer, **task.score(model.predict(task.check))}


def run_net(task, hidden, drop, epochs, seed=0, watch=False):
    started, history = time.time(), []
    some = np.random.default_rng(0).permutation(len(task.y))[:20_000]

    def look(epoch, net):
        history.append({"epoch": epoch, "train": float((net.predict(task.X[some]) == task.y[some]).mean()),
                        **task.score(task.names[net.predict(task.check)])})

    net = Net(task.X.shape[1], hidden, len(task.names), seed=seed)
    net.fit(task.X, task.y, epochs, drop=drop, after_epoch=look if watch else None)
    return {"model": "net", "employer": task.employer, "hidden": hidden, "drop": drop, "epochs": epochs, "seed": seed, "weights": net.size(),
            **task.score(task.names[net.predict(task.check)]), "history": history, "seconds": round(time.time() - started, 1)}


def main():
    started = time.time()
    folder = Path(sys.argv[1])
    spring, summer = read(folder / "lca_q3.parquet"), read(folder / "lca_q4.parquet")
    june = pl.col("date") >= "2026-06-01"
    task = Task(spring.filter(~june), spring.filter(june), employer=False)
    pool = Parallel(n_jobs=WORKERS)
    jobs = [delayed(run_baseline)(task)] + [delayed(run_net)(task, **t, watch=True) for t in sorted(TRIES, key=lambda t: -t["hidden"] * t["epochs"])]
    base, *tries = pool(jobs)
    best = max(tries, key=lambda r: r["all"])
    chosen = {k: best[k] for k in ("hidden", "drop", "epochs")}
    print(f"June, trained on April and May. Logistic regression {base['all']:.4f}, new titles {base['new_titles']:.4f}")
    for r in sorted(tries, key=lambda r: -r["all"]):
        print(f"  hidden {r['hidden']:>3}  drop {r['drop']}  epochs {r['epochs']}  all {r['all']:.4f}  seen {r['seen_titles']:.4f}  new {r['new_titles']:.4f}"
              f"  train {r['history'][-1]['train']:.4f}  {r['seconds']}s")
    print("chosen:", chosen, f"({time.time() - started:.0f}s)")

    finals = [Task(spring, summer, employer) for employer in (False, True)]
    jobs = [delayed(run_net)(t, **chosen, seed=s) for t in finals for s in SEEDS] + [delayed(run_baseline)(t) for t in finals]
    final = pool(jobs)
    out = {"train_rows": spring.height, "test_rows": summer.height, "new_title_rows": int((~finals[0].seen).sum()), "june_rows": len(task.truth),
           "inputs": {"title": finals[0].X.shape[1], "title_employer": finals[1].X.shape[1]}, "june_baseline": base, "june_tries": tries, "chosen": chosen,
           "test": final, "seconds": round(time.time() - started)}
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"July to September, {summer.height:,} filings, {out['new_title_rows']:,} with a new title")
    for r in final:
        print(f"  {r['model']:8}  employer {r['employer']!s:5}  all {r['all']:.4f}  seen {r['seen_titles']:.4f}  new {r['new_titles']:.4f}" + (f"  seed {r['seed']}  {r['weights']:,} weights  {r['seconds']}s" if r["model"] == "net" else ""))
    print("seconds", out["seconds"])


if __name__ == "__main__":
    main()
