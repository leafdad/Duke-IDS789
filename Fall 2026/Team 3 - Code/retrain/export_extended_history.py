"""Export weekly grouped losses for the earlier-history fit and annual XBI growth factors."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("input_root","run","out"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    result_dir=args.run/"results"
    keys=["date","permco"]
    long=pd.read_parquet(result_dir/"long_predictions.parquet")
    outcomes=pd.read_parquet(result_dir/"predictions.parquet",columns=keys+["target"])
    panel=outcomes.merge(long,on=keys,validate="one_to_one")
    assert len(panel)==len(outcomes)==len(long)==20121
    rows=[]
    for date,group in panel.groupby("date",sort=True):
        for model in ["long_A","long_C"]:
            error=group[model]-group.target
            rows.append(dict(period="test",date=date.date(),model=model,n=len(group),
                squared_error=error.pow(2).sum(),absolute_error=error.abs().sum(),
                rank_ic=group[model].rank().corr(group.target.rank())))
    pd.DataFrame(rows).to_csv(args.out/"weekly_long_history_errors.csv",index=False)
    calendar=pd.read_csv(result_dir/"holding_windows.csv",parse_dates=["entry","exit"])
    calendar[["date","entry","exit"]].to_csv(args.out/"portfolio_calendar.csv",index=False)
    bench=pd.read_parquet(args.input_root/"data/processed/market_data/xbi_benchmark_daily.parquet",columns=["date","xbi_ret"])
    days=bench.loc[(bench.date>calendar.entry.min()) & (bench.date<=calendar.exit.max())].copy()
    assert days.xbi_ret.notna().all()
    passive=[dict(year=year,first_return_date=g.date.min().date(),last_return_date=g.date.max().date(),
        sessions=len(g),gross=(1+g.xbi_ret).prod()-1) for year,g in days.groupby(days.date.dt.year)]
    pd.DataFrame(passive).to_csv(args.out/"xbi_passive_years.csv",index=False)


if __name__=="__main__":
    main()
