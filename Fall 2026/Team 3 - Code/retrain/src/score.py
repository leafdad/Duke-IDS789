"""Score the frozen validation-era estimators. Run only after the registry queue is settled."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from run_models import FEATURES, KEYS, SEEDS, evaluate, block_delta
REG='verified_registration_90d_lb'

def predict(frame, models, mask=False):
    spec=json.loads((models/'preprocess.json').read_text())
    features=spec['features']; flags=spec['flags']
    x=frame[features].copy().replace([np.inf,-np.inf],np.nan)
    if mask:x[REG]=0.
    z=(x.fillna(pd.Series(spec['median']))-pd.Series(spec['mean']))/pd.Series(spec['sd'])
    vals=np.column_stack([z[features],x[flags].isna()]).astype('float64')
    c=pd.read_csv(models/'linear_coefficients.csv')
    assert c.feature.tolist()==['intercept',*features,*[f+'_missing' for f in flags]]
    linear=np.einsum('ij,j->i',np.column_stack([np.ones(len(x)),vals]),c.coefficient.to_numpy())
    ensemble=[]
    for seed in SEEDS:
        net=nn.Sequential(nn.Linear(vals.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
        net.load_state_dict(torch.load(models/f'mlp_{seed}.pt',map_location='cpu',weights_only=True));net.eval()
        with torch.no_grad():ensemble.append(net(torch.from_numpy(vals.astype('float32'))).ravel().numpy().astype(float))
    return linear,np.mean(ensemble,axis=0)

def portfolio(df,bench,out):
    br=bench.set_index('date').xbi_ret.sort_index()
    assert not br.index.has_duplicates
    rows=[]; prev=None
    for date,g in df.groupby('date',sort=True):
        assert g.entry.nunique()==g.exit.nunique()==1
        en=g.entry.iloc[0];ex=g.exit.iloc[0]
        if prev is not None and en<prev:continue
        daily=br[(br.index>en)&(br.index<=ex)]
        assert len(daily)==20 and daily.notna().all()
        market=np.prod(1+daily)-1
        size=int(np.ceil(len(g)/5));record=dict(date=date,entry=en,exit=ex,eligible=len(g),selected=size,XBI=market,equal_all=g.target.mean()+market)
        for m in 'ABCD':
            chosen=g.sort_values([m,'permco'],ascending=[False,True]).head(size)
            record[m]=chosen.target.mean()+market
        rows.append(record);prev=ex
    windows=pd.DataFrame(rows)
    assert (windows.entry.iloc[1:].to_numpy()>=windows.exit.iloc[:-1].to_numpy()).all()
    windows.to_csv(out/'holding_windows.csv',index=False)
    # Cash between active windows earns zero; flatten and re-establish at each boundary, including unchanged names.
    result=[]
    for m in ['A','B','C','D','equal_all','XBI']:
        g=windows[m].to_numpy()
        net=(1-0.001)*(1+g)*(1-0.001)
        wealth=np.r_[1.,np.cumprod(net)]
        result.append(dict(model=m,windows=len(g),gross_pct=100*(np.prod(1+g)-1),net_pct=100*(wealth[-1]-1),
           profitable_windows=int((g>0).sum()),min_window_drawdown_pct=100*np.min(wealth/np.maximum.accumulate(wealth)-1)))
    perf=pd.DataFrame(result);perf['net_minus_XBI_pp']=perf.net_pct-perf.loc[perf.model=='XBI','net_pct'].iloc[0]
    perf.to_csv(out/'portfolio.csv',index=False)

def main(local, fitted, clinical, out):
    out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    src=local/'独立公开数据_2026-12-07/历史XBI批量匹配_新版周表/课堂周表_行情财务及新版临床.parquet'
    ledger=pd.read_csv(clinical/'全部候选及进度.csv')
    assert not ledger[ledger.year>=2023].decision.eq('待查首版').any()
    w=pd.read_parquet(clinical/'课堂全期_去重临床补表.parquet');w['date']=pd.to_datetime(w.date)
    frame=pd.read_parquet(src,columns=['period',*KEYS,*FEATURES,'target','ticker','rdq','anchor'],filters=[('period','in',['test','validation'])])
    frame=frame.merge(w[['date','permco','course_period',REG]],how='left',on=['date','permco'],validate='one_to_one').sort_values(['date','permco'])
    assert (frame.period==frame.course_period).all() and (frame.rdq<frame.date).all() and (frame.anchor<=frame.date).all()
    assert not frame.duplicated(['date','permco']).any() and frame[REG].ge(0).all()
    valid=frame[frame.period=='validation'];test=frame[frame.period=='test']
    assert len(valid)==7404 and len(test)==20121 and valid.exit.max()<test.date.min() and test.date.nunique()==152 and test.permco.nunique()==223
    p=test[[*KEYS,'ticker','target',REG]].copy();p['zero']=0.
    fits=[('A','C','基线重训',False),('B','D','加登记重训',False),('linear_zero_slot','mlp_zero_slot','同维零登记',True)]
    for a,b,d,mask in fits:
        l,m=predict(valid,fitted/d,mask); archived=pd.read_parquet(fitted/d/'validation_predictions.parquet').sort_values(['date','permco'])
        np.testing.assert_allclose(valid.target,archived.target,atol=1e-12)
        np.testing.assert_allclose(l,archived.linear,atol=1e-12);np.testing.assert_allclose(m,archived.mlp,atol=2e-7)
        p[a],p[b]=predict(test,fitted/d,mask)
    assert np.isfinite(p[['A','B','C','D','target']].to_numpy()).all()
    p.to_parquet(out/'predictions.parquet',index=False)
    metrics=[];groups=['zero','A','B','C','D','mlp_zero_slot']
    for period,part in [('all',p),*p.groupby(p.date.dt.year)]:
        for model in groups:
            metrics.append(dict(period=period,model=model,**evaluate(part,part[model].to_numpy())))
    pd.DataFrame(metrics).to_csv(out/'test_metrics.csv',index=False)
    pairs=[]
    for new,ref in [('B','A'),('D','C'),('C','A'),('D','B'),('D','mlp_zero_slot'),('D','zero')]:
        pairs.append(block_delta(p,new,ref).assign(model=new,reference=ref))
    pd.concat(pairs,ignore_index=True).to_csv(out/'test_intervals.csv',index=False)
    w['year']=w.date.dt.year
    coverage=w.groupby(['course_period','year']).agg(rows=('permco','size'),issuers=('permco','nunique'),weeks=('date','nunique'),positive=(REG,lambda x:(x>0).sum())).reset_index()
    coverage['distinct_NCTs']=w.groupby(['course_period','year']).verified_ncts.apply(lambda x:len(set('|'.join(x).split('|'))-{''})).values
    coverage.to_csv(out/'coverage.csv',index=False)
    p.assign(error_pp=100*(p.D-p.target)).sort_values('error_pp',key=lambda x:x.abs(),ascending=False).head(10).to_csv(out/'largest_errors.csv',index=False)
    portfolio(p,pd.read_parquet(local/'data/processed/market_data/xbi_benchmark_daily.parquet',columns=['date','xbi_ret']),out)
    print(pd.DataFrame(metrics).head(6).to_string(index=False));print(pd.read_csv(out/'portfolio.csv').to_string(index=False))

if __name__=='__main__':
    import sys
    main(*map(Path,sys.argv[1:]))
