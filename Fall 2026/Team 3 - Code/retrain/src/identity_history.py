"""Date-effective CRSP names used by the original weekly cohort builder."""

import re

import pandas as pd

LEGAL_FORMS = {"INCORPORATED": "INC", "CORPORATION": "CORP", "COMPANY": "CO",
               "LIMITED": "LTD"}

def legal_name(name):
    # Keep legal suffixes. A UK Ltd and a US Inc can have the same brand.
    words = name.upper().replace("L.L.C.", "LLC").replace("&", " AND ")
    return " ".join(LEGAL_FORMS.get(w, w) for w in re.findall(r"[A-Z0-9]+", words))

def name_intervals(data):
    names = pd.read_csv(data / "raw/crsp_stock_names.csv",
                        usecols=["permco", "issuernm", "secinfostartdt", "secinfoenddt"],
                        parse_dates=["secinfostartdt", "secinfoenddt"])
    names = names.rename(columns={"secinfostartdt": "start", "secinfoenddt": "end"})
    names = names.dropna().drop_duplicates()
    names = names.loc[~names.issuernm.str.contains("Last Known", case=False)]
    names["key"] = names.issuernm.map({s: legal_name(s) for s in names.issuernm.unique()})
    names = names.loc[names.key.ne("") & names.start.le(names.end)]
    return names.sort_values(["permco", "start", "end"])

def complete_name_windows(panel, names):
    covered = pd.Series(False, index=panel.index)
    companies = panel.groupby("permco").groups
    for issuer, group in names[names.permco.isin(companies)].groupby("permco"):
        rows = pd.Index(companies[issuer])
        dates = panel.loc[rows, "date"]
        blocks = []
        for begin, end in group[["start", "end"]].itertuples(index=False, name=None):
            if blocks and begin <= blocks[-1][1] + pd.Timedelta(days=1):
                blocks[-1][1] = max(end, blocks[-1][1])
            else:
                blocks.append([begin, end])
        for begin, end in blocks:
            covered.loc[rows] |= ((dates - pd.Timedelta(days=90) >= begin) &
                                  (dates - pd.Timedelta(days=1) <= end))
    return covered
