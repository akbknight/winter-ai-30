"""Convert the two Labor Department LCA files to small Parquet files.

Usage: python prepare.py <data folder>
"""
import sys

import polars as pl

COLUMNS = ["CASE_NUMBER", "CASE_STATUS", "DECISION_DATE", "VISA_CLASS", "JOB_TITLE",
           "SOC_CODE", "SOC_TITLE", "EMPLOYER_NAME", "WORKSITE_STATE"]

folder = sys.argv[1]
for quarter in ("Q3", "Q4"):
    table = pl.read_excel(f"{folder}/LCA_FY2026_{quarter}.xlsx", engine="calamine",
                          infer_schema_length=0)
    table.select(COLUMNS).write_parquet(f"{folder}/lca_{quarter.lower()}.parquet")
    print(quarter, table.height, "rows")
