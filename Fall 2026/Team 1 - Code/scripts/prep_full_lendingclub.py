"""Prepare analysis extracts from the full LendingClub accepted-loan tape."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "accepted_2007_to_2018Q4.csv"
PROCESSED = ROOT / "data" / "processed"

LOAD_COLS = [
    "id",
    "issue_d",
    "loan_status",
    "grade",
    "sub_grade",
    "term",
    "int_rate",
    "installment",
    "loan_amnt",
    "funded_amnt",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "addr_state",
    "dti",
    "fico_range_low",
    "fico_range_high",
    "open_acc",
    "total_acc",
    "revol_bal",
    "revol_util",
    "pub_rec",
    "pub_rec_bankruptcies",
    "mort_acc",
    "emp_length",
    "application_type",
    "earliest_cr_line",
    "total_pymnt",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
]

RESOLVED_PAID = {"Fully Paid", "Does not meet the credit policy. Status:Fully Paid"}
RESOLVED_DEFAULT = {
    "Charged Off",
    "Does not meet the credit policy. Status:Charged Off",
    "Default",
}


def parse_issue_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="%b-%Y", errors="coerce")


def parse_emp_length(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(" years", "", regex=False)
        .str.replace(" year", "", regex=False)
        .str.replace("< 1", "0", regex=False)
        .str.replace("10+", "10", regex=False)
        .str.replace("n/a", "", regex=False)
        .str.replace("nan", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["issue_d"] = parse_issue_date(out["issue_d"])
    out["earliest_cr_line"] = parse_issue_date(out["earliest_cr_line"])
    out["is_default"] = out["loan_status"].isin(RESOLVED_DEFAULT).astype(int)
    out["grade_letter"] = out["grade"].fillna(out["sub_grade"].astype(str).str[0])
    grade_map = {g: i for i, g in enumerate("ABCDEFG")}
    out["sub_grade_number"] = (
        out["sub_grade"].astype(str).str[0].map(grade_map) * 5
        + pd.to_numeric(out["sub_grade"].astype(str).str[1], errors="coerce")
    )
    out["term_months"] = (
        out["term"].astype(str).str.extract(r"(\d+)", expand=False).astype(float)
    )
    out["emp_length_years"] = parse_emp_length(out["emp_length"])
    out["loan_to_income"] = out["loan_amnt"] / out["annual_inc"].replace(0, np.nan)
    out["credit_history_months"] = (
        (out["issue_d"] - out["earliest_cr_line"]).dt.days / 30.44
    )
    cash_cols = [
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "recoveries",
        "collection_recovery_fee",
    ]
    for col in cash_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    out["net_received"] = (
        out["total_rec_prncp"]
        + out["total_rec_int"]
        + out["total_rec_late_fee"]
        + out["recoveries"]
        - out["collection_recovery_fee"]
    )
    out["realized_return"] = out["net_received"] / out["loan_amnt"].replace(0, np.nan) - 1
    return out


def assign_split(issue_d: pd.Series) -> pd.Series:
    split = pd.Series(index=issue_d.index, dtype="object")
    split[(issue_d >= "2014-01-01") & (issue_d <= "2015-12-31")] = "train"
    split[(issue_d >= "2016-01-01") & (issue_d <= "2016-06-30")] = "validation"
    split[(issue_d >= "2016-07-01") & (issue_d <= "2018-12-31")] = "test"
    return split


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Missing raw tape at {RAW_PATH}. See data/SOURCES.md for download instructions."
        )

    PROCESSED.mkdir(parents=True, exist_ok=True)
    print(f"Loading {RAW_PATH} ...")
    raw = pd.read_csv(RAW_PATH, usecols=LOAD_COLS, low_memory=False)
    print(f"Raw shape: {raw.shape}")
    print("loan_status counts:\n", raw["loan_status"].value_counts(dropna=False).head(20))

    resolved = raw["loan_status"].isin(RESOLVED_PAID | RESOLVED_DEFAULT)
    dropped = (~resolved).sum()
    df = build_features(raw.loc[resolved].copy())
    df["split"] = assign_split(df["issue_d"])
    df = df[df["split"].notna()].copy()

    summary = {
        "raw_rows": int(len(raw)),
        "resolved_rows": int(resolved.sum()),
        "unresolved_dropped": int(dropped),
        "analysis_rows": int(len(df)),
        "train_rows": int((df["split"] == "train").sum()),
        "validation_rows": int((df["split"] == "validation").sum()),
        "test_rows": int((df["split"] == "test").sum()),
        "test_default_rate": float(df.loc[df["split"] == "test", "is_default"].mean()),
    }
    print("Summary:", summary)

    out_path = PROCESSED / "analysis_loans.parquet"
    df.to_parquet(out_path, index=False)
    pd.Series(summary).to_json(PROCESSED / "prep_summary.json")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
