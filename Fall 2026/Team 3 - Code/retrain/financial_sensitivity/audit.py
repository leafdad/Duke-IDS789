"""Coverage and reconciliations, calculated before viewing returns or model scores."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

out=Path(sys.argv[1])
p=pd.read_parquet(out/'development_as_filed.parquet')
l=pd.read_csv(out/'filing_evidence.csv',parse_dates=['filed','sec_period','vendor_rdq'])
q=p.sort_values('date').drop_duplicates(['gvkey','datadate']).copy()
assert not p.duplicated(['permco','date']).any()
assert (p.rdq<p.date).all() and (p.filed.dropna()<p.loc[p.filed.notna(),'date']).all()
assert len(p)==32452 and p.exit.max().year==2022
# Assess source and timing against EACH original panel quarter (no repeated weekly votes).
base=q[['gvkey','cik','datadate','rdq','cheq','atq']].rename(columns={'datadate':'sec_period'})
primary=l[l.form!='issuer earnings release'].sort_values(['gvkey','sec_period','filed']).drop_duplicates(['gvkey','sec_period'])
first=l[l.liquid_cash.notna()].sort_values('filed').drop_duplicates(['gvkey','sec_period'])[['gvkey','sec_period','filed','form','url']].rename(columns={'filed':'first_verified_both','form':'first_verified_form','url':'first_verified_url'})
audit=base.merge(primary[['gvkey','sec_period','filed','accn','url','assets','liquid_cash','cash_method']],on=['gvkey','sec_period'],how='left',validate='one_to_one').merge(first,on=['gvkey','sec_period'],how='left',validate='one_to_one')
audit['sec_minus_rdq_days']=(audit.filed-audit.rdq).dt.days
audit['verified_minus_rdq_days']=(audit.first_verified_both-audit.rdq).dt.days
audit['abs_asset_difference_usd']=(audit.assets-1e6*audit.atq).abs()
audit['abs_cash_difference_usd']=(audit.liquid_cash-1e6*audit.cheq).abs()
audit['liquidity_ratio_delta_pp']=100*(audit.liquid_cash/audit.assets-audit.cheq/audit.atq)
audit.to_csv(out/'original_quarter_audit.csv',index=False)
print('original quarters',len(audit),'distinct cik',audit.cik.nunique(), 'matched periodic filings',audit.filed.notna().sum(),'verified amounts',audit.first_verified_both.notna().sum())
diff=audit.sec_minus_rdq_days.dropna()
print('filed vs RDQ',diff.eq(0).sum(),diff.gt(0).sum(),diff.lt(0).sum())
d=audit.verified_minus_rdq_days.dropna()
print('verified public vs RDQ',d.eq(0).sum(),d.gt(0).sum(),d.lt(0).sum())
for name in ['abs_asset_difference_usd','abs_cash_difference_usd','liquidity_ratio_delta_pp']:
    t=audit[name].dropna().abs();print(name,len(t),t.median(),t.quantile(.9),(t<=1000).sum(),(t>.10).sum())
coverage=[]
for group,s in p.groupby('period'):
    both=s.audited_cash_assets.notna() & s.vendor_at_sec_clock.notna()
    known=both&s.runway_known
    c=dict(period=group,company_weeks=len(s),companies=s.permco.nunique(),weeks=s.date.nunique(),sec_cash=s.audited_cash_assets.notna().sum(),matched_cash=both.sum(),matched_companies=s[both].permco.nunique(),matched_quarters=s[both].drop_duplicates(['gvkey','sec_period']).shape[0],runway_state_known=known.sum(),runway_companies=s[known].permco.nunique(),burn_positive=(known&~s.nonburn).sum(),nonburn=(known&s.nonburn).sum(),period_different=(both & s.datadate.ne(s.sec_period)).sum(),median_months=s.loc[known,'runway_months'].median(),identical_ratio_under_one_bp=(both & (s.audited_cash_assets-s.vendor_at_sec_clock).abs().le(.0001)).sum())
    coverage.append(c)
print(pd.DataFrame(coverage).to_string(index=False))
pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
r=p.copy()
r['reason']=np.select([r.filed.isna(),(r.date-r.sec_period).dt.days.gt(185),r.audited_cash_assets.isna(),r.vendor_at_sec_clock.isna(),~r.runway_known],['no source filing','fiscal period older than 185 days',r.cash_method.fillna('unresolved').astype(str),'vendor same-quarter ratio unavailable','cash passes; trailing operating cash flow unavailable'],default='matched cash and OCF')
r.groupby(['period','reason']).size().rename('company_weeks').to_csv(out/'coverage_reasons.csv')
# No release, and no accession supporting any cash flow, may be dated after the weekly cutoff.
f=pd.read_parquet(out/'source_facts.parquet',columns=['accn','filed'])
lookup=f.drop_duplicates('accn').set_index('accn').filed.to_dict()
used=l[l.ttm_ocf.notna()].copy()
for accession_list,day in zip(used.ocf_accessions,used.filed):
    assert all(pd.Timestamp(lookup[acc])<=day for acc in accession_list.split(';'))
print('all OCF evidence available by the disclosure used')
# Queue only cutoffs at which a formal-filing/earnings-date gap can affect this panel.
early_windows=p[['period','gvkey','permco','cik','date','datadate','rdq']].merge(
    audit[['gvkey','sec_period','filed','first_verified_both','first_verified_url','url']],
    left_on=['gvkey','datadate'],right_on=['gvkey','sec_period'],validate='many_to_one')
early_windows=early_windows[early_windows.rdq.lt(early_windows.date)&early_windows.filed.ge(early_windows.date)].copy()
early_windows['amounts_verified_before_week']=early_windows.first_verified_both.lt(early_windows.date)
early_windows.to_csv(out/'early_release_windows.csv',index=False)
