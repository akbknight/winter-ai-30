"""Job titles as numbers: which words a title has, where they stand, and what each word is made of."""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).parent.parent / "day01-lca-baseline"))
from common import clean, group  # noqa: E402

LONGEST = 12  # words kept per title. The longest title in training has 11.
EMPLOYER = LONGEST  # the employer always stands here, after the title


def read(path):
    text = lambda c: pl.col(c).fill_null("").map_elements(clean, return_dtype=pl.String)  # noqa: E731
    return pl.read_parquet(path).filter(pl.col("VISA_CLASS") == "H-1B").select(
        text("JOB_TITLE").alias("title"), text("EMPLOYER_NAME").alias("employer"),
        pl.col("SOC_CODE").map_elements(group, return_dtype=pl.String).alias("label"),
        pl.col("DECISION_DATE").str.slice(0, 10).alias("date"))


def split(title):
    return re.findall(r"\w+", title)[:LONGEST] or ["?"]


def letters(word):
    marked = f"<{word}>"
    return {marked[i:i + n] for n in (3, 4, 5) for i in range(len(marked) - n + 1)}


class Words:
    """Gives every word a number, and says what each word is made of. What counts is learned from the training filings only.

    A word is made of itself, if 2 or more training titles have it, and of its groups of 3 to 5 letters, if 5 or more titles have them.
    That way a new or misspelled word still means something. An employer's whole name is one word. Employers with fewer than 5 training filings share one.
    """

    def __init__(self, train, use_letters, use_employer):
        self.use_letters, self.use_employer, self.number = use_letters, use_employer, {}
        count = Counter(part for t in train["title"].unique() for part in set().union(*map(self.parts, split(t))))
        keep = [part for part, titles in count.items() if titles >= (2 if part[0] == "=" else 5)]
        if use_employer:
            keep += ["@", *("@" + name for name, filings in train["employer"].value_counts().iter_rows() if filings >= 5)]
        self.column = {part: i for i, part in enumerate(sorted(keep))}

    def parts(self, word):
        if word[0] == "@":
            return {word if word in self.column else "@"}
        return {"=" + word} | (letters(word) if self.use_letters else set())

    def encode(self, rows):
        """Two grids with one line per filing: each word's number (-1 for padding), and the place it stands."""
        number = lambda w: self.number.setdefault(w, len(self.number))  # noqa: E731
        titles = {t: [number(w) for w in split(t)] for t in rows["title"].unique(maintain_order=True)}
        word, place = np.full((rows.height, LONGEST + 1), -1), np.zeros((rows.height, LONGEST + 1), int)
        for i, (title, employer) in enumerate(rows.select("title", "employer").iter_rows()):
            n = len(titles[title])
            word[i, :n], place[i, :n] = titles[title], range(n)
            if self.use_employer:
                word[i, n], place[i, n] = number("@" + employer), EMPLOYER
        return word, place

    def table(self):
        """One sparse row per word. The word itself weighs 1, and its letter groups share another 1."""
        line, column, weight = [], [], []
        for word, i in self.number.items():
            own = [part for part in self.parts(word) if part in self.column]
            groups = sum(part[0] not in "=@" for part in own)
            for part in own:
                line.append(i)
                column.append(self.column[part])
                weight.append(1 / groups if part[0] not in "=@" else 1)
        return csr_matrix((weight, (line, column)), shape=(len(self.number), len(self.column)))


def reverse(word, place):
    """The same titles read backwards. The employer stays where it is."""
    n = ((word >= 0) & (place != EMPLOYER)).sum(axis=1, keepdims=True)
    at = np.arange(word.shape[1])[None]
    return np.take_along_axis(word, np.where(at < n, n - 1 - at, at), axis=1)
