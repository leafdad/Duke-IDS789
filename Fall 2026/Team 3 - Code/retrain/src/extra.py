from pathlib import Path
import sys,json
import pandas as pd, numpy as np
from score import predict, FEATURES, REG, SEEDS, evaluate, block_delta
stage,base,local=map(Path,sys.argv[1:])
cl=stage/'clinical';out=stage/'results'
p=pd.read_parquet(out/'predictions.parquet')
week=pd.read_parquet(local/'独立公开数据_2026-12-07/历史XBI批量匹配_新版周表/课堂周表_行情财务及新版临床.parquet',columns=['date','permco',*FEATURES],filters=[('period','==','test')])
p=p.merge(week,on=['date','permco'],validate='one_to_one')
p['long_A'],p['long_C']=predict(p,stage/'long_fit')
metrics=[dict(model=m,**evaluate(p,p[m].to_numpy())) for m in ['A','C','long_A','long_C']]
pd.DataFrame(metrics).to_csv(out/'long_history.csv',index=False)
pd.concat([block_delta(p,'long_'+m,m).assign(model=m) for m in ['A','C']]).to_csv(out/'long_history_intervals.csv',index=False)
p[['date','permco','long_A','long_C']].to_parquet(out/'long_predictions.parquet',index=False)
ledger=pd.read_csv(cl/'年度首版逐项核查.csv',keep_default_na=False)
old=pd.read_csv(base/'临床登记/年度首版逐项核查.csv',keep_default_na=False)
new=ledger[~ledger.nct_id.isin(old.nct_id)]
assert len(new)==899 and new.nct_id.nunique()==899 and ledger.nct_id.nunique()==1946
pd.testing.assert_frame_equal(old.sort_values('nct_id').reset_index(drop=True),ledger[ledger.nct_id.isin(old.nct_id)].sort_values('nct_id').reset_index(drop=True),check_dtype=False)
q=pd.read_csv(cl/'全部候选及进度.csv');assert not q.decision.eq('待查首版').any()
new.to_csv(out/'new_899_decisions.csv',index=False)
inc=new[new.decision.eq('纳入')]
oldw=pd.read_parquet(base/'临床登记/课堂全期_去重临床补表.parquet')
neww=pd.read_parquet(cl/'课堂全期_去重临床补表.parquet')
key=['date','permco'];cols=[*key,REG,'verified_ncts','course_period'];a=oldw[cols].merge(neww[cols],on=key,validate='one_to_one',suffixes=('_old','_new'))
assert (a.course_period_old==a.course_period_new).all() and (a[REG+'_new']>=a[REG+'_old']).all()
assert (a.loc[a.course_period_old!='test','verified_ncts_old']==a.loc[a.course_period_old!='test','verified_ncts_new']).all()
assert all(len(set(v.split('|'))-{''})==n for v,n in zip(neww.verified_ncts,neww[REG]))
test=a[a.course_period_old=='test']
all_visible=set('|'.join(test.verified_ncts_new).split('|'))-{''}
visible=inc[inc.nct_id.isin(all_visible)]
stats=dict(new_reviewed=len(new),new_admitted=len(inc),new_issuers=inc.permco.nunique(),new_visible_test=len(visible),new_visible_issuers=visible.permco.nunique(),old_pos=int(test[REG+'_old'].gt(0).sum()),new_pos=int(test[REG+'_new'].gt(0).sum()),changed_test=int(test[REG+'_new'].ne(test[REG+'_old']).sum()),test_visible_distinct=len(all_visible),overall_issuers=int(neww.permco.nunique()))
(out/'registry_facts.json').write_text(json.dumps(stats,indent=2))
# Reconcile all realized target values to the domestic CRSP/XBI input series.
market=local/'data/processed/market_data'
prices=pd.read_parquet(market/'crsp_daily_clean.parquet',columns=['dlycaldt','permno','ret'])
bench=pd.read_parquet(market/'xbi_benchmark_daily.parquet',columns=['date','xbi_ret']).set_index('date').sort_index()
grid=prices.pivot(index='dlycaldt',columns='permno',values='ret').reindex(bench.index)
largest=0.
for dt,g in p.groupby('date'):
 en,ex=g.entry.iloc[0],g.exit.iloc[0];sr=grid.loc[(grid.index>en)&(grid.index<=ex),g.permno];br=bench.loc[(bench.index>en)&(bench.index<=ex)].xbi_ret
 assert len(br)==20 and sr.notna().all().all()
 y=np.prod(1+sr.to_numpy(),axis=0)-np.prod(1+br.to_numpy())
 largest=max(largest,float(abs(y-g.target.to_numpy()).max()))
assert largest<1e-10
(out/'label_check.json').write_text(json.dumps(dict(reconstructed_rows=len(p),within_week_sorted=True,max_abs_difference=largest),indent=2))
print(stats,metrics)
