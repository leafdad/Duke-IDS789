"""Export aggregated OLS cross-products from authorized historical model inputs.

Usage: python export_ols_moments.py INPUT_ROOT REPRODUCTION_OUTPUT OUTPUT_CSV
The output contains cross-products by sample and feature, with no security rows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input_root", "run", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    classroom = args.input_root / "独立公开数据_2026-12-07/历史XBI批量匹配_新版周表/课堂周表_行情财务及新版临床.parquet"
    development = args.input_root / "data/analysis/class_validation_dec04/development_panel.parquet"
    fields = ["date", "permco", "period", "target"]
    fit_root = args.run / "fits"
    supplement = pd.read_parquet(args.run / "clinical/课堂全期_去重临床补表.parquet")
    supplement["date"] = pd.to_datetime(supplement["date"])
    records = []
    for model, folder in {"A": "基线重训", "B": "加登记重训"}.items():
        spec = json.loads((fit_root / folder / "preprocess.json").read_text())
        features = spec["features"]
        registry = "verified_registration_90d_lb"
        columns = fields + [feature for feature in features if feature != registry]
        train_valid = pd.read_parquet(development, columns=columns)
        train_valid = train_valid.loc[train_valid.date.dt.year >= 2018]
        test = pd.read_parquet(classroom, columns=columns, filters=[("period", "==", "test")])
        panel = pd.concat([train_valid, test], ignore_index=True)
        if registry in features:
            extra = supplement[["date", "permco", registry]]
            panel = panel.merge(extra, on=["date", "permco"], how="left", validate="one_to_one")
            assert panel[registry].notna().all()
        for split, group in panel.groupby("period"):
            assert len(group) == {"fit": 25048, "validation": 7404, "test": 20121}[split]
            raw = group[features].replace([np.inf, -np.inf], np.nan)
            filled = raw.fillna(pd.Series(spec["median"]))
            scaled = (filled - pd.Series(spec["mean"])) / pd.Series(spec["sd"])
            names = ["intercept", *features, *[f + "_missing" for f in spec["flags"]], "target"]
            joint = np.column_stack([np.ones(len(group)), scaled[features], raw[spec["flags"]].isna(), group.target])
            cross = joint.T @ joint
            for row, row_name in enumerate(names):
                for col, col_name in enumerate(names):
                    records.append({"model": model, "split": split, "row": row_name, "col": col_name, "value": cross[row, col]})
    pd.DataFrame(records).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
