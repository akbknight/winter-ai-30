"""Would more data help, or has the job title run out? Train on more and more April and May filings, check on June.

The July to September test file from day 1 is not opened here, so it stays clean for later.

Usage: python curves.py <data folder>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "day01-lca-baseline"))
from common import clean, group  # noqa: E402

SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)
SEEDS = (0, 1, 2)
OFTEN = 20  # a title needs this many June filings before its label mix means much


def load(folder):
    table = pl.read_parquet(folder / "lca_q3.parquet").filter(pl.col("VISA_CLASS") == "H-1B")
    table = table.select(
        pl.col("JOB_TITLE").map_elements(clean, return_dtype=pl.String).alias("title"),
        pl.col("EMPLOYER_NAME").fill_null("").map_elements(clean, return_dtype=pl.String).alias("employer"),
        pl.col("SOC_CODE").map_elements(group, return_dtype=pl.String).alias("label"),
        pl.col("DECISION_DATE").str.slice(0, 10).alias("date"),
    )
    return table.filter(pl.col("date") < "2026-06-01"), table.filter(pl.col("date") >= "2026-06-01")


def build(employer):
    parts = [
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), 0),
        ("letters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, sublinear_tf=True), 0),
    ]
    if employer:
        parts.append(("employer", OneHotEncoder(handle_unknown="ignore", min_frequency=5), [1]))
    return make_pipeline(ColumnTransformer(parts), LogisticRegression(alpha=1, max_iter=400))


def columns(table):
    return table.select("title", "employer").to_numpy().astype(object)


def fit(table, employer):
    """Same model as day 1. Repeated rows are merged and weighted, which gives the same answer faster."""
    keys = ["title", "employer", "label"] if employer else ["title", "label"]
    rows = table.group_by(keys).len().sort(keys)
    if not employer:
        rows = rows.with_columns(pl.lit("").alias("employer"))
    model = build(employer)
    model.fit(columns(rows), rows["label"].to_list(), logisticregression__sample_weight=rows["len"].to_numpy())
    return model


def sample(pool, size, seed):
    """Nested samples: for one seed, the 3,000 rows contain the 1,000 rows."""
    order = np.random.default_rng(seed).permutation(pool.height)[:size]
    return pool[order]


def ceiling(table):
    """Share of filings a rule could get right if it saw only the title and always picked that title's most common label."""
    counts = table.group_by("title", "label").len()
    return counts.group_by("title").agg(pl.col("len").max())["len"].sum() / table.height


def one(pool, june, size, seed, employer):
    train = sample(pool, size, seed)
    model = fit(train, employer)
    right = pl.Series(model.predict(columns(june)) == june["label"].to_numpy())
    train_right = float(np.mean(model.predict(columns(train)) == train["label"].to_numpy()))
    known = june["title"].is_in(train["title"].unique().implode())
    often = june["often"]
    return {"size": train.height, "seed": seed, "employer": employer, "train": train_right, "june": right.mean(),
            "seen_share": known.mean(), "june_seen": right.filter(known).mean(), "june_new": right.filter(~known).mean(),
            "june_often": right.filter(often).mean()}


def main():
    started = time.time()
    pool, june = load(Path(sys.argv[1]))
    june = june.with_columns((pl.len().over("title") >= OFTEN).alias("often"))
    jobs = [(n, s, e) for n in SIZES for s in SEEDS for e in (False, True)] + [(pool.height, 0, e) for e in (False, True)]
    jobs.sort(reverse=True)  # biggest first so the workers finish together
    runs = Parallel(n_jobs=5)(delayed(one)(pool, june, *j) for j in jobs)
    out = {
        "pool_rows": pool.height, "june_rows": june.height,
        "title_ceiling_all": ceiling(june),
        "title_ceiling_often": ceiling(june.filter(pl.col("often"))),
        "often_rows": int(june["often"].sum()),
        "curve": pl.DataFrame(runs).group_by("employer", "size").agg(
            pl.len().alias("runs"), *(pl.col(c).mean() for c in ("train", "june", "june_seen", "june_new", "june_often", "seen_share")),
            pl.col("june").min().alias("june_low"), pl.col("june").max().alias("june_high")).sort("employer", "size").to_dicts(),
        "seconds": round(time.time() - started),
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "curve"})
    with pl.Config(tbl_rows=20, tbl_cols=20, tbl_width_chars=200, float_precision=4):
        print(pl.DataFrame(out["curve"]))


if __name__ == "__main__":
    main()
