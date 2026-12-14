"""Export aggregated forecast errors and portfolio returns that readers can independently recompute."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def summarize(predictions, period, mapping):
    records=[]
    for dt,week in predictions.groupby('date',sort=True):
        for name,col in mapping.items():
            est=week[col] if col else pd.Series(0.,index=week.index)
            error=est-week.target
            rho=est.rank().corr(week.target.rank()) if est.nunique()>1 else np.nan
            records.append(dict(period=period,date=dt.date(),model=name,n=len(week),
                                squared_error=error.pow(2).sum(),absolute_error=error.abs().sum(),rank_ic=rho))
    return pd.DataFrame(records)

def main(run, summary):
    base=pd.read_parquet(run/'fits/基线重训/validation_predictions.parquet')
    clinical=pd.read_parquet(run/'fits/加登记重训/validation_predictions.parquet')
    ids=['date','permco','permno','entry','exit','target']
    frame=base.merge(clinical,on=ids,suffixes=('_base','_clinical'),validate='one_to_one')
    v=summarize(frame,'validation',dict(zero=None,A='linear_base',B='linear_clinical',C='mlp_base',D='mlp_clinical'))
    p=pd.read_parquet(run/'results/predictions.parquet')
    t=summarize(p,'test',{m:m for m in ['zero','A','B','C','D','mlp_zero_slot']})
    pd.concat([v,t]).to_csv(summary/'weekly_forecast_errors.csv',index=False)
    pd.read_csv(run/'results/cash_windows.csv').to_csv(summary/'portfolio_windows.csv',index=False)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
