"""Quarterly cash/assets with dated links and earnings-release availability."""
import pandas as pd


def cash_to_assets(data, panel, stop):
    """Match the latest available fiscal quarter using Mark's reporting-date proxy."""
    folder = data / "processed/financial_data"
    cols = ["report_dt", "permno_final", "permco_final", "gvkey"]
    links = pd.read_csv(folder / "ccm_holding_link_audit.csv", usecols=cols, parse_dates=["report_dt"])
    links = links.rename(columns={"report_dt":"report", "permno_final":"permno", "permco_final":"permco"})
    w = panel.merge(links, on=["report", "permno", "permco"], how="left", validate="many_to_one")
    assert w.gvkey.notna().all()
    qcols = ["gvkey","lpermno","lpermco","rdq","datadate","atq","cheq","link_start","link_end",
             "link_date_valid","link_policy_valid","needs_review"]
    q = pd.read_parquet(folder / "compustat_quarterly_clean.parquet", columns=qcols,
                        filters=[("rdq", "<", pd.Timestamp(stop).to_pydatetime())])
    q = q.rename(columns={"lpermno":"permno", "lpermco":"permco"})
    q["gvkey"] = q.gvkey.astype(int)
    q = q.loc[q.rdq.notna() & q.datadate.le(q.rdq) & q.link_date_valid & q.link_policy_valid]
    keys = ["gvkey", "permno", "permco"]
    quarters = {key: g for key, g in q.groupby(keys)}
    chosen = []
    for key, weeks in w.groupby(keys):
        if key not in quarters:
            continue
        candidates = weeks[["date"]].merge(quarters[key], how="cross")
        candidates = candidates.loc[candidates.rdq.lt(candidates.date) &
            candidates.link_start.le(candidates.date) &
            (candidates.link_end.isna() | candidates.link_end.ge(candidates.date))]
        latest = candidates.loc[candidates.datadate.eq(candidates.groupby("date").datadate.transform("max"))]
        valid = (~latest.date.duplicated(keep=False) & ~latest.needs_review.fillna(True) &
                 (latest.date - latest.datadate).dt.days.le(185) &
                 latest.atq.gt(0) & latest.cheq.ge(0))
        match = latest.loc[valid, ["date","permco","rdq","datadate","atq","cheq"]].copy()
        match["cash_assets"] = match.cheq / match.atq
        chosen.append(match)
    return w.merge(pd.concat(chosen), on=["date","permco"], how="left", validate="one_to_one")


