"""Keep the columns this needs from the Labor Department's two Excel files.

  python prepare.py ../data    reads LCA_FY2026_Q3.xlsx and LCA_FY2026_Q4.xlsx, about a minute

The files come from https://www.dol.gov/agencies/eta/foreign-labor/performance
"""
import sys

import polars as pl

COLUMNS = ["CASE_STATUS", "VISA_CLASS", "DECISION_DATE", "FULL_TIME_POSITION", "JOB_TITLE", "EMPLOYER_NAME", "WORKSITE_CITY", "WORKSITE_STATE",
           "SOC_TITLE", "WAGE_RATE_OF_PAY_FROM", "WAGE_UNIT_OF_PAY", "PREVAILING_WAGE", "PW_UNIT_OF_PAY"]

if __name__ == "__main__":
    for quarter in ("Q3", "Q4"):
        table = pl.read_excel(f"{sys.argv[1]}/LCA_FY2026_{quarter}.xlsx", engine="calamine", infer_schema_length=0, columns=COLUMNS)
        table.select(COLUMNS).write_parquet(f"{sys.argv[1]}/filings_{quarter.lower()}.parquet")
        print(quarter, table.height, "rows", flush=True)
