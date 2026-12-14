"""Filter the public, accession-level CompanyFacts archive to this development cohort."""
from pathlib import Path
import argparse, bisect, re
import pandas as pd
import pyarrow.parquet as pq

FORMS={'10-K','10-Q','10-KT','10-QT','20-F','40-F','8-K','6-K'}
def extract(root, cache, output):
    d=pd.read_parquet(root/'data/analysis/class_validation_dec04/development_panel.parquet',
                      columns=['gvkey','date'],filters=[('date','>=',pd.Timestamp('2018-01-01'))])
    meta=pd.read_parquet(root/'data/processed/financial_data/compustat_quarterly_clean.parquet',
                         columns=['cik','gvkey'])
    targets=sorted(meta.loc[meta.gvkey.astype(int).isin(d.gvkey.astype(int)),'cik'].dropna().astype(int).unique())
    output.mkdir(exist_ok=True,parents=True)
    pieces=[]
    for tax in ('us','ifrs'):
        file=pq.ParquetFile(cache/f'companyfacts-{tax}.parquet'); ix=file.schema_arrow.names.index('source_folder')
        for k in range(file.num_row_groups):
            bounds=file.metadata.row_group(k).column(ix).statistics
            if bounds and bounds.has_min_max:
                ids=[int(re.search(r'CIK(\d+)',str(v))[1]) for v in (bounds.min,bounds.max)]
                j=bisect.bisect_left(targets,ids[0])
                if j==len(targets) or targets[j]>ids[1]:continue
            vals=file.read_row_group(k,columns=['source_folder','accn','fp','form','filed','start','end','item','unit_type','val_text']).to_pandas()
            vals=vals.loc[vals.form.isin(FORMS)&vals.filed.between('2015-01-01','2022-12-31')&vals.end.ge('2014-01-01')].copy()
            if vals.empty:continue
            vals['cik']=vals.source_folder.str.extract(r'CIK(\d+)')[0].astype(int)
            use=vals.item.str.contains(r'^(?:Assets$|AssetsCurrent$|OtherAssetsCurrent$|PrepaidExpense|Receivables|AccountsReceivable|Inventory|OtherReceivables|IncomeTaxesReceivable|AccruedInterestReceivable|ContractWithCustomerAsset|CashAndCashEquivalents|CashCashEquivalents|CashAndShortTermInvestments|ShortTermInvestments|MarketableSecurities|AvailableForSaleSecurities|DebtSecuritiesAvailableForSale|CashFlowsFromUsedInOperatingActivities$|NetCashProvidedByUsedInOperatingActivities$|CurrentFinancialAssets|OtherShortTermInvestments)',regex=True)
            vals=vals.loc[vals.cik.isin(targets)&use&vals.unit_type.str.fullmatch('[A-Z]{3}',na=False)].copy()
            if len(vals):vals['taxonomy']=tax;pieces.append(vals.drop(columns=['source_folder']))
    a=pd.concat(pieces,ignore_index=True).drop_duplicates()
    a.to_parquet(output/'source_facts.parquet',index=False)
    print('relevant accession facts',len(a),a.cik.nunique(),'CIKs')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cache',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();extract(a.root,a.cache,a.output)
