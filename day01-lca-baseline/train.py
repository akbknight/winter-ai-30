"""Predict the occupation group from a job title. Train on Q3, test once on Q4.

Usage: python train.py <data folder>
"""
import json
import sys
import time
from pathlib import Path

import joblib
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline, make_union

from common import load

HERE = Path(__file__).parent


def build(c):
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    letters = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True)
    return make_pipeline(make_union(words, letters), LogisticRegression(alpha=1 / c, max_iter=400))


def fit(table, c):
    # Many filings share a title, so train on unique (title, label) pairs weighted by count.
    pairs = table.group_by("title", "label").len().sort("title", "label")
    model = build(c)
    model.fit(pairs["title"].to_list(), pairs["label"].to_list(),
              logisticregression__sample_weight=pairs["len"].to_numpy())
    return model


def lookup(train, test):
    """Baseline: the most common label for that exact title, else the overall most common."""
    counts = train["label"].value_counts().sort("count", "label", descending=[True, False])
    top = counts["label"][0]
    best = (train.group_by("title", "label").len()
            .sort("title", "len", "label", descending=[False, True, False])
            .unique("title", keep="first", maintain_order=True))
    table = dict(zip(best["title"], best["label"]))
    return [table.get(t, top) for t in test["title"]], [top] * test.height


def scores(truth, guess):
    return {"accuracy": round(accuracy_score(truth, guess), 4),
            "macro_f1": round(f1_score(truth, guess, average="macro", zero_division=0), 4)}


def main():
    started = time.time()
    folder = Path(sys.argv[1])
    train, test = load(folder / "lca_q3.parquet"), load(folder / "lca_q4.parquet")

    # Choose the setting inside Q3 only: fit on April and May, check on June.
    early = train.filter(pl.col("date") < "2026-06-01")
    june = train.filter(pl.col("date") >= "2026-06-01")
    tuning = {}
    for c in (1, 4, 16):
        tuning[c] = scores(june["label"], fit(early, c).predict(june["title"].to_list()))
        print("June check, C =", c, tuning[c], round(time.time() - started), "s", flush=True)
    best_c = max(tuning, key=lambda c: tuning[c]["macro_f1"])

    model = fit(train, best_c)
    by_title, most_common = lookup(train, test)
    known = set(train["title"])
    test = test.with_columns(
        pl.Series("model", list(model.predict(test["title"].to_list()))),
        pl.Series("lookup", by_title),
        pl.Series("most_common", most_common),
        pl.Series("seen", [t in known for t in test["title"]]),
    )

    results = {"train_rows": train.height, "test_rows": test.height, "chosen_C": best_c,
               "tuning_june": {str(k): v for k, v in tuning.items()}, "test": {}}
    for name, part in (("all", test), ("seen_titles", test.filter(pl.col("seen"))),
                       ("new_titles", test.filter(~pl.col("seen")))):
        results["test"][name] = {"rows": part.height} | {
            m: scores(part["label"], part[m]) for m in ("most_common", "lookup", "model")}
    results["per_group"] = classification_report(
        test["label"], test["model"], output_dict=True, zero_division=0)
    confused = (test.filter(pl.col("label") != pl.col("model")).group_by("label", "model").len()
                .sort("len", descending=True).head(10))
    results["top_mistakes"] = confused.rows()
    results["seconds"] = round(time.time() - started)

    (HERE / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    joblib.dump(model, folder / "title_model.joblib", compress=3)
    print(json.dumps(results["test"], indent=1))
    print(classification_report(test["label"], test["model"], zero_division=0))
    print("top mistakes (true, guessed, filings):", *confused.rows(), sep="\n  ")
    print(results["seconds"], "seconds")


if __name__ == "__main__":
    main()
