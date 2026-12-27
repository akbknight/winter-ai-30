"""Shared pieces: occupation groups, title cleaning, loading."""
import re

import polars as pl

GROUPS = {
    "15-1252": "Software", "15-1251": "Software", "15-1253": "Software",
    "15-2051.01": "BI analyst",
    "15-2051": "Data scientist",
    "15-2031": "Operations research",
    "15-1211": "Systems analyst",
    "15-1242": "Database", "15-1243": "Database",
    "13-1111": "Management analyst",
    "13-1161": "Market research",
    "13-2051": "Financial analyst",
    "13-1081": "Logistics",
    "13-1082": "Project management", "15-1299.09": "Project management",
}


def group(code):
    """Map a SOC code to a group. A detailed code such as 15-2051.01 wins over 15-2051."""
    code = code.strip()
    if code in GROUPS:
        return GROUPS[code]
    base, _, detail = code.partition(".")
    # 13-1081.01 and .02 are still logistics. Other detailed codes are separate jobs.
    if detail in ("", "00") or base == "13-1081":
        return GROUPS.get(base, "Other")
    return "Other"


def clean(title):
    return re.sub(r"\s+", " ", title.lower()).strip()


def load(path):
    table = pl.read_parquet(path).filter(pl.col("VISA_CLASS") == "H-1B")
    return table.select(
        pl.col("JOB_TITLE").map_elements(clean, return_dtype=pl.String).alias("title"),
        pl.col("SOC_CODE").map_elements(group, return_dtype=pl.String).alias("label"),
        pl.col("DECISION_DATE").str.slice(0, 10).alias("date"),
    )
