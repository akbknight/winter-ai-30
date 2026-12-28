"""Job filings as short texts for a net to read: title, employer, city, occupation, pay."""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.append(str(Path(__file__).parent.parent / "day05-mini-gpt"))
from jobs import Tokenizer  # noqa: E402

PARTS = ("title", "employer", "city", "occupation", "pay")
LONGEST = {"title": 16, "employer": 16, "city": 10, "occupation": 18}  # pieces kept of each part
ROOM = 2 + sum(LONGEST.values()) + len(LONGEST) - 1
PER_YEAR = {"Year": 1, "Month": 12, "Bi-Weekly": 26, "Week": 52, "Hour": 2080}
LOW, STEP, STEPS = 40_000, 1.05, 48  # pay is one of 48 steps, each 5% above the last
CHECK_FROM = "2026-06-22"  # the last nine days of June pick the settings


def read(path):
    """Approved full-time H-1B jobs. The first piece of each cleaned text is what the net starts from."""
    text = lambda c: pl.col(c).fill_null("").str.to_lowercase().str.replace_all(r"[^\x20-\x7e]+", " ").str.replace_all(r"\s+", " ").str.strip_chars()  # noqa: E731
    yearly = lambda pay, unit: pl.col(pay).cast(pl.Float64, strict=False) * pl.col(unit).replace_strict(PER_YEAR, default=None, return_dtype=pl.Float64)  # noqa: E731
    return pl.read_parquet(path).filter(
        (pl.col("VISA_CLASS") == "H-1B") & (pl.col("CASE_STATUS") == "Certified") & (pl.col("FULL_TIME_POSITION") == "Y")
    ).select(
        pl.col("DECISION_DATE").str.slice(0, 10).alias("date"), text("JOB_TITLE").alias("title"), text("EMPLOYER_NAME").alias("employer"),
        (text("WORKSITE_CITY") + ", " + text("WORKSITE_STATE")).alias("city"), text("SOC_TITLE").alias("occupation"),
        yearly("WAGE_RATE_OF_PAY_FROM", "WAGE_UNIT_OF_PAY").alias("pay"), yearly("PREVAILING_WAGE", "PW_UNIT_OF_PAY").alias("local")
    ).filter(
        (pl.col("pay") <= 20 * pl.col("local")) & (pl.col("title") != "") & (pl.col("occupation") != "")  # far above the local wage is a yearly salary typed as an hourly one
    ).drop("local").sort("date", maintain_order=True)


def split(spring, summer):
    """Learn from April 1 to June 21, pick settings on the rest of June, test on July to September."""
    return {"train": spring.filter(pl.col("date") < CHECK_FROM), "check": spring.filter(pl.col("date") >= CHECK_FROM), "test": summer}


def step_of(pay):
    return np.clip(np.rint(np.log(np.asarray(pay) / LOW) / np.log(STEP)), 0, STEPS - 1).astype(int)


def money(step):
    return LOW * STEP ** np.asarray(step, dtype=float)


class Pieces:
    """Turns filings into numbers. 0 starts a filing, `bar` ends a part, and the last 48 numbers are the pay steps."""

    def __init__(self, tok):
        self.tok, self.bar, self.pay = tok, len(tok.names), len(tok.names) + 1
        self.size = self.pay + STEPS

    @classmethod
    def learn(cls, rows, size=2000):
        return cls(Tokenizer.learn("\n".join(rows[p].str.join("\n").item() for p in LONGEST), size))

    def encode(self, rows):
        """(ids, part): one line per filing. part[i, t] says which part piece t + 1 belongs to. Both are -1 where there is nothing."""
        ids, part = np.full((rows.height, ROOM + 1), -1, np.int64), np.full((rows.height, ROOM), -1, np.int64)
        ids[:, 0], at = 0, np.ones(rows.height, int)
        for n, name in enumerate(LONGEST):
            known = {t: self.tok.encode(t)[:LONGEST[name]] + [self.bar] for t in rows[name].unique()}
            for i, t in enumerate(rows[name]):
                piece = known[t]
                ids[i, at[i]:at[i] + len(piece)], part[i, at[i] - 1:at[i] - 1 + len(piece)] = piece, n
                at[i] += len(piece)
        every = np.arange(rows.height)
        ids[every, at], part[every, at - 1] = self.pay + step_of(rows["pay"]), len(LONGEST)
        return ids, part

    def name(self, piece):
        return "|" if piece == self.bar else f"${money(piece - self.pay):,.0f}" if piece >= self.pay else self.tok.names[piece]


class Lookup:
    """The simple method: what did filings like this one say before? It tries the closest match first."""

    LADDERS = {"occupation": (("title", "employer"), ("title",), ()),
               "pay": (("title", "employer", "city"), ("title", "employer"), ("title", "city"), ("title",), ("occupation", "city"), ("occupation",), ())}

    def __init__(self, rows, least):
        self.tables = {}
        for goal, ladder in self.LADDERS.items():
            best = pl.col("pay").median() if goal == "pay" else pl.col("occupation").mode().sort().first()
            for keys in ladder:
                table = rows.group_by(keys).agg(best.alias("guess"), pl.len().alias("n")).filter(pl.col("n") >= least) if keys else rows.select(best.alias("guess"))
                self.tables[goal, keys] = table

    def guess(self, rows, goal):
        out = rows.with_row_index("row").with_columns(pl.lit(None, pl.Float64 if goal == "pay" else pl.String).alias("answer"))
        for keys in self.LADDERS[goal]:
            table = self.tables[goal, keys]
            if keys:
                out = out.join(table.select(*keys, "guess"), on=keys, how="left").with_columns(pl.coalesce("answer", "guess").alias("answer")).drop("guess")
            else:
                out = out.with_columns(pl.col("answer").fill_null(table["guess"][0]))
        return out.sort("row")["answer"]
