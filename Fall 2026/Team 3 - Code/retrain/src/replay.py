"""Investable-universe illustration. Rank at signal date before checking fills or subsequent returns."""
import sys
from pathlib import Path
import pandas as pd, numpy as np
from score import FEATURES,REG,predict
from financial_input import cash_to_assets

def comp(x):return np.prod(1+x,axis=0)-1

def run(root,fits,clinical,out):
    import identity_history as tc
    sample=pd.read_csv(out/'holding_windows.csv',parse_dates=['date','entry','exit'])
    data=root/'data';market=data/'processed/market_data'
    h=pd.read_parquet(market/'holding_market_panel.parquet',columns=['report_dt','feature_date','permno_final','permco_final'])
    availability=h.groupby('report_dt').feature_date.max()
    raw=pd.read_parquet(market/'crsp_daily_clean.parquet',columns=['dlycaldt','permno','ret','dlyprc','dlycap','is_delisting'])
    xbi=pd.read_parquet(market/'xbi_benchmark_daily.parquet',columns=['date','xbi_ret']).set_index('date').xbi_ret.sort_index()
    def pivot(c):return raw.pivot(index='dlycaldt',columns='permno',values=c).reindex(xbi.index)
    ret,price,cap,delisted=[pivot(c) for c in ['ret','dlyprc','dlycap','is_delisting']]
    cohorts=[]
    for w in sample.itertuples():
        dt=w.date;report=availability[availability<=dt].index.max();assert (dt-report).days<=120
        names=h[h.report_dt.eq(report)];ids=names.permno_final.astype(int).to_numpy()
        t=xbi.index.get_loc(dt);past=ret.iloc[t-59:t+1][ids].to_numpy(dtype=float,na_value=np.nan);caps=cap.loc[dt,ids].to_numpy(dtype=float,na_value=np.nan)
        df=pd.DataFrame(dict(date=dt,entry=w.entry,exit=w.exit,report=report,permno=ids,permco=names.permco_final.astype(int).to_numpy(),
            stock_ret_20=comp(past[-20:]),stock_ret_60=comp(past),stock_vol_20=np.std(past[-20:],ddof=1,axis=0)*np.sqrt(252),log_market_cap=np.log(np.where(caps>0,caps*1000,np.nan)),xbi_ret_20=comp(xbi.iloc[t-19:t+1].to_numpy())))
        available=price.loc[dt,ids].gt(0)&delisted.loc[dt,ids].eq(False)
        cohorts.append(df.loc[available.to_numpy(dtype=bool,na_value=False)])
    panel=pd.concat(cohorts,ignore_index=True)
    panel=panel.loc[tc.complete_name_windows(panel,tc.name_intervals(data))]
    panel=cash_to_assets(data,panel,'2026-01-01').dropna(subset=['cash_assets'])
    cl=pd.read_parquet(clinical/'2020年末至2025_临床登记周表.parquet',columns=['date','permco',REG]);cl.date=pd.to_datetime(cl.date)
    panel=panel.merge(cl,on=['date','permco'],how='left',validate='one_to_one')
    assert panel[REG].ge(0).all() and (panel.rdq<panel.date).all()
    for l,m,f in [('A','C','基线重训'),('B','D','加登记重训')]:panel[l],panel[m]=predict(panel,fits/f)
    scorer=pd.read_parquet(out/'predictions.parquet')[['date','permco','A','B','C','D','target']]
    match=panel.merge(scorer,on=['date','permco'],suffixes=('','_label'),validate='one_to_one')
    assert len(match)==sum(sample.eligible) and len(panel)>=len(match)
    for model in 'ABCD':np.testing.assert_allclose(match[model],match[model+'_label'],atol=2e-7)
    # Lock names and weights before reading future prices or holding returns.
    membership=[]
    for dt,g in panel.groupby('date'):
        g=g.copy();k=int(np.ceil(len(g)/5))
        for m in 'ABCD':
            pick=g.sort_values([m,'permco'],ascending=[False,True]).head(k)
            g['pick_'+m]=g.permco.isin(pick.permco)
        membership.append(g)
    panel=pd.concat(membership,ignore_index=True);panel.to_parquet(out/'pretrade_scores.parquet',index=False)
    realizations=[]
    for row in panel.itertuples():
        no=row.permno;en=row.entry;ex=row.exit
        if not (price.loc[en,no]>0 and pd.notna(delisted.loc[en,no]) and not delisted.loc[en,no]):
            realizations.append(('unfilled_cash',0.,0.));continue
        flags=delisted.loc[(delisted.index>en)&(delisted.index<=ex),no].fillna(False)
        ends=flags.index[flags.astype(bool)]
        path=ret.loc[(ret.index>en)&(ret.index<=(ends[0] if len(ends) else ex)),no].astype(float)
        if path.isna().any() or path.empty:
            realizations.append(('unresolved',np.nan,np.nan));continue
        gross=comp(path.to_numpy());net=(1-.001)*(1+gross)*(1-.001)-1
        realizations.append(('reported_exit_cash' if len(ends) else 'complete_return',gross,net))
    panel[['status','gross','net']]=pd.DataFrame(realizations,index=panel.index)
    panel[['date','permno','permco','status','gross','net',*['pick_'+m for m in 'ABCD']]].to_parquet(out/'trade_audit.parquet',index=False)
    details=[]
    for dt,g in panel.groupby('date'):
        for m in [*'ABCD','equal_all','XBI']:
            if m=='XBI':
                v=sample.loc[sample.date==dt,'XBI'].item()
                details.append(dict(date=dt,model=m,n=1,unknown=0,cash=0,exits=0,gross=v,net=(1-.001)*(1+v)*(1-.001)-1,loss_scenario=(1-.001)*(1+v)*(1-.001)-1,flat_scenario=(1-.001)*(1+v)*(1-.001)-1));continue
            g2=g[g['pick_'+m]] if m in 'ABCD' else g
            details.append(dict(date=dt,model=m,n=len(g2),unknown=g2.net.isna().sum(),cash=g2.status.eq('unfilled_cash').sum(),exits=g2.status.eq('reported_exit_cash').sum(),
            gross=g2.gross.mean(skipna=False),net=g2.net.mean(skipna=False),loss_scenario=g2.net.fillna(-1).mean(),flat_scenario=g2.net.fillna((1-.001)**2-1).mean()))
    win=pd.DataFrame(details);win.to_csv(out/'pretrade_windows.csv',index=False)
    results=[]
    for m,g in win.groupby('model'):
        def compound(col):return 100*(np.prod(1+g[col].to_numpy())-1)
        results.append(dict(model=m,windows=len(g),unknown=int(g.unknown.sum()),unfilled=g.cash.sum(),exits=g.exits.sum(),gross_pct=compound('gross'),net_pct=compound('net'),loss_scenario_pct=compound('loss_scenario'),flat_scenario_pct=compound('flat_scenario')))
    pd.DataFrame(results).to_csv(out/'pretrade_portfolio.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
