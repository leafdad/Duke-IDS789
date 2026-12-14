"""As-of securities, balance sheets, and trailing operating cash flow. No return label is used."""
from pathlib import Path
from datetime import timedelta
import argparse
import numpy as np
import pandas as pd

def pick(items, tags):
    for t in tags:
        if t in items and len(items[t])==1:
            return next(iter(items[t])),t
    return None,None

def balance(items):
    asset,_=pick(items,['Assets'])
    cash,ct=pick(items,['CashAndCashEquivalentsAtCarryingValue','CashAndCashEquivalents'])
    broad,bt=pick(items,['CashCashEquivalentsAndShortTermInvestments','CashAndShortTermInvestments'])
    invest,it=pick(items,['ShortTermInvestments','MarketableSecuritiesCurrent','AvailableForSaleSecuritiesCurrent'])
    debt,dt=pick(items,['AvailableForSaleSecuritiesDebtSecuritiesCurrent','DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent'])
    equity,et=pick(items,['AvailableForSaleSecuritiesEquitySecuritiesCurrent','MarketableSecuritiesEquitySecuritiesCurrent'])
    if asset is None or asset<=0:return np.nan,'assets unresolved'
    tol=max(2000,asset*1e-7)
    current,_=pick(items,['AssetsCurrent'])
    if current is None:return np.nan,'current assets unavailable'
    # Use the accounting identity to separate current securities from broader,
    # rounded liquidity totals in narrative notes. Never derive cash as a plug.
    combined,co=pick(items,['PrepaidExpenseAndOtherAssetsCurrent','PrepaidExpensesAndOtherCurrentAssets'])
    if combined is not None:noncash=[(combined,co)]
    else:noncash=[pick(items,['PrepaidExpenseCurrent','PrepaidExpense']),pick(items,['OtherAssetsCurrent'])]
    noncash.extend([pick(items,['ReceivablesNetCurrent','AccountsReceivableNetCurrent']),
                    pick(items,['InventoryNet']),pick(items,['IncomeTaxesReceivableCurrent']),
                    pick(items,['ContractWithCustomerAssetNetCurrent'])])
    residual=current-sum(v for v,t in noncash if v is not None)
    candidates=[]
    if cash is not None and invest is not None:candidates.append((cash+invest,ct+' + '+it))
    if cash is not None and (debt is not None or equity is not None):
        candidates.append((cash+(debt or 0)+(equity or 0),' + '.join(t for t in [ct,dt,et] if t)))
    if broad is not None:candidates.append((broad,bt))
    if cash is not None:candidates.append((cash,ct))
    if not candidates:return np.nan,'cash unresolved'
    for value,method in candidates:
        if 0<=value<=min(current,asset)+tol and abs(value-residual)<=tol:
            return value,'current assets reconcile: '+method
    return np.nan,'unreconciled current-asset lines'

def trailing(cur,history):
    # Keys are (start, end) for the same issuer, unit and consolidated OCF tag.
    annual=[(s,e,v) for (s,e),v in cur.items() if 349<=(e-s).days<=380]
    if len(annual)==1:
        s,e,(v,accession)=annual[0];return v,'four-quarter total',accession
    candidates=[]
    for (s,e),(y,acc) in cur.items():
        duration=(e-s).days
        if not (75<=duration<=300):continue
        for (sa,ea),(a,aa) in history.items():
            if ea!=s-timedelta(days=1) or not 349<=(ea-sa).days<=380:continue
            for (sp,ep),(prior,ap) in history.items():
                if sp!=sa or abs((ep-sp).days-duration)>7 or abs((e-ep).days-365)>8:continue
                candidates.append((a+y-prior,'annual + current YTD - prior comparable YTD',f'{aa};{acc};{ap}'))
    if len(set(q[0] for q in candidates))==1:return candidates[0]
    return np.nan,'four quarters unavailable',''

def build(root,out):
    f=pd.read_parquet(out/'source_facts.parquet')
    f=f[f.form.isin(['10-Q','10-K','20-F','40-F','10-KT','10-QT'])].copy()
    for col in ['end','start','filed']:f[col]=pd.to_datetime(f[col])
    f['value']=pd.to_numeric(f.val_text,errors='coerce'); f=f[f.value.notna()]
    rows=[]
    for (cik,unit),issuer in f.groupby(['cik','unit_type']):
        history={}
        for (filed,acc),g in issuer.groupby(['filed','accn'],sort=True):
            asset=g[(g.item=='Assets')&g.start.isna()]
            if asset.empty:continue
            period=asset.end.max()
            if not 0<(filed-period).days<=185:continue
            snapshot=g[(g.end==period)&g.start.isna()]
            items={t:set(v.value) for t,v in snapshot.groupby('item')}
            assets,_=pick(items,['Assets']);cash,method=balance(items)
            cf=g[g.item.isin(['NetCashProvidedByUsedInOperatingActivities','CashFlowsFromUsedInOperatingActivities'])&g.start.notna()]
            cur={}
            for (s,e),v in cf.groupby(['start','end']):
                if e>period or v.value.nunique()!=1:continue
                pair=(v.value.iloc[0],acc)
                history[(s,e)]=pair
                if e==period:cur[(s,e)]=pair
            ocf,formula,components=trailing(cur,history)
            rows.append(dict(cik=cik,unit=unit,filed=filed,sec_period=period,accn=acc,form=g.form.iloc[0],assets=assets,
                             liquid_cash=cash,cash_method=method,ttm_ocf=ocf,ocf_method=formula,ocf_accessions=components,
                             url=f'https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace("-","")}/{acc}-index.htm'))
    ledger=pd.DataFrame(rows)
    # Match the original US-dollar vendor control only in USD. No FX approximation.
    usd=ledger[ledger.unit=='USD'].copy()
    # Preserve the first original periodic filing for each fiscal end. A subsequent
    # restatement or amendment never changes what the model saw on an earlier date.
    usd=usd.sort_values(['cik','sec_period','filed','accn']).drop_duplicates(['cik','sec_period'])
    q=pd.read_parquet(root/'data/processed/financial_data/compustat_quarterly_clean.parquet')
    q['gvkey']=q.gvkey.astype(int)
    q['cik']=pd.to_numeric(q.cik,errors='coerce').astype('Int64')
    w=pd.read_parquet(root/'data/analysis/class_validation_dec04/development_panel.parquet',filters=[('date','>=',pd.Timestamp('2018-01-01'))])
    assert len(w)==32452 and w.exit.max()<pd.Timestamp('2023-01-01')
    mp=q[['gvkey','cik']].drop_duplicates()
    assert not mp.gvkey.duplicated().any()
    w=w.merge(mp,on='gvkey',validate='many_to_one',how='left')
    w['date']=w.date.astype('datetime64[ns]')
    # Keep vendor amounts for discrepancy measurement and the timing-only control.
    q=q[q.link_date_valid&q.link_policy_valid&~q.needs_review.fillna(True)&q.atq.gt(0)&q.cheq.ge(0)].copy()
    q=q.drop_duplicates(['gvkey','datadate'],keep=False)
    q=q[['gvkey','datadate','atq','cheq','rdq']].rename(columns={'datadate':'sec_period','rdq':'vendor_rdq','atq':'vendor_assets_m','cheq':'vendor_cash_m'})
    led=usd.merge(mp.dropna(),on='cik').merge(q,on=['gvkey','sec_period'],how='left',validate='many_to_one')
    overrides=[(1439222,'2020-09-30','0001439222-20-000069',605539000,908449000),
               (875320,'2018-03-31','0000875320-18-000014',2477017000,3952974000)]
    for c,pe,acc,v,assets in overrides:
        match=(led.cik==c)&(led.sec_period==pd.Timestamp(pe))&(led.accn==acc)
        assert match.sum()==1 and led.loc[match,'assets'].iloc[0]==assets
        led.loc[match,'liquid_cash']=v
        led.loc[match,'cash_method']='original filing checked: cash plus separately stated current securities'
    # Document-backed earlier release with both amounts on the same definition.
    releases=[
        ('2018-03-31','2018-04-26',2477017000,3952974000,'https://investors.vrtx.com/node/25061/pdf'),
        ('2021-12-31','2022-01-26',7524900000,13432500000,'https://news.vrtx.com/news-releases/news-release-details/vertex-reports-fourth-quarter-2021-and-full-year-financial')]
    announcements=[]
    for end,day,cash,assets,url in releases:
        early=led[(led.cik==875320)&(led.sec_period==pd.Timestamp(end))].copy()
        assert len(early)==1 and early.liquid_cash.iloc[0]==cash and early.assets.iloc[0]==assets
        early['filed']=pd.Timestamp(day);early['form']='issuer earnings release';early['accn']='VRTX-'+end+'-release'
        early['url']=url;early['cash_method']='issuer release, cash and marketable securities checked against current lines'
        early['ttm_ocf']=np.nan;early['ocf_method']='not verified in early release';early['ocf_accessions']=''
        announcements.append(early)
    led=pd.concat([led,*announcements],ignore_index=True).sort_values(['gvkey','filed','sec_period'])
    led.to_csv(out/'filing_evidence.csv',index=False)
    results=[]
    for key,sub in w.groupby('gvkey'):
        filings=led[led.gvkey==key].sort_values(['filed','sec_period'])
        if len(filings):
            # A stale/late filing for a prior quarter must not supersede a newer period.
            filings=filings[filings.sec_period.eq(filings.sec_period.cummax())].drop_duplicates('filed',keep='last')
        sub=pd.merge_asof(sub.sort_values('date'),filings.drop(columns=['gvkey','cik']),left_on='date',right_on='filed',allow_exact_matches=False,direction='backward')
        good=(sub.date-sub.sec_period).dt.days.between(0,185)&sub.assets.gt(0)
        sub['audited_cash_assets']=(sub.liquid_cash/sub.assets).where(good)
        sub['vendor_at_sec_clock']=(sub.vendor_cash_m/sub.vendor_assets_m).where(sub.audited_cash_assets.notna())
        valid=good&sub.ttm_ocf.notna()&sub.audited_cash_assets.notna()
        sub['runway_known']=valid
        sub['nonburn']=(sub.ttm_ocf>=0)&valid
        burn=valid&sub.ttm_ocf.lt(0)
        sub['runway_months']=(12*sub.liquid_cash/(-sub.ttm_ocf)).where(burn)
        sub['log_runway']=np.log1p(sub.runway_months)
        results.append(sub)
    panel=pd.concat(results,ignore_index=True).sort_values(['date','permco'])
    assert ((panel.filed<panel.date)|panel.filed.isna()).all() and not panel.duplicated(['date','permco']).any()
    panel.to_parquet(out/'development_as_filed.parquet',index=False)
    print(panel.groupby('period').agg(rows=('date','size'),cash=('audited_cash_assets','count'),known=('runway_known','sum'),nonburn=('nonburn','sum')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();build(a.root,a.output)
