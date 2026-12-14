"""Apply year-batched V1 decisions to clinical-only rows; never reads test returns."""
import csv,json,re,sys,unicodedata
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path
import pandas as pd
def read(p):
    return pd.read_csv(p,keep_default_na=False,encoding='utf-8-sig')
def dump(df,p): df.to_csv(p,index=False,encoding='utf-8-sig')
def key(name):
    tokens=re.findall('[A-Z0-9]+',unicodedata.normalize('NFKD',name.upper()).replace('&',' AND '))
    forms={'INCORPORATED':'INC','CORPORATION':'CORP','LIMITED':'LTD','COMPANY':'CO'}
    return re.sub(' INC$','',' '.join(forms.get(x,x) for x in tokens)).replace(' ','')
def split(s):return set(s.split('|'))-{''} if s else set()
def win(c,d,avail):return c-timedelta(days=90)<=d<c and avail<c
def main(local,temp,out):
    out.mkdir(exist_ok=True)
    root=local/'独立公开数据_2026-12-07';b=root/'历史XBI批量匹配_新版周表';prior=root/'52周_374项首版登记核查'
    q=read(temp/'year_queue.csv').set_index('nct_id');api=json.loads((temp/'current_registry_index.json').read_text())
    records=[json.loads(l) for l in (temp/'evidence.jsonl').read_text().splitlines()]
    assert len(records)==len({v['id'] for v in records})
    assert set(api)==set(q.index[~q.excluded])
    overrides=json.loads((temp/'overrides.json').read_text())
    holdings=pd.read_parquet(b/'历史XBI周表_临床登记.parquet',columns=['date','permco','permno','ticker','direct_90d_lb'],filters=[('date','>=',pd.Timestamp('2020-10-01'))])
    assert not holdings.duplicated(['date','permco']).any()
    byname=defaultdict(set);byco=defaultdict(set);last={}
    with (local/'data/raw/crsp_stock_names.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if '(last known)' in r['issuernm'].lower() or not r['permco'] or not r['securityenddt']:continue
            a=max(r['secinfostartdt'],r['securitybegdt']);z=min(r['secinfoenddt'],r['securityenddt'])
            if z<'2020-10-01' or a>'2025-12-31' or a>z:continue
            data=(int(r['permco']),r['ticker'],r['issuernm'],a,z);byname[key(r['issuernm'])].add(data);byco[data[0]].add(data)
            last[int(r['permno'])]=r['securityenddt']
    def resolve(name,d):
        ms=sorted(v for v in byname[key(name)] if v[3]<=d<=v[4])
        return ms[0] if len({v[0] for v in ms})==1 else None
    cutoff=defaultdict(list)
    for r in holdings.itertuples():
        if str(r.date.date())<=last.get(int(r.permno),''):cutoff[int(r.permco)].append(r.date.date())
    adds=defaultdict(set);decisions=[]
    for v in records:
        n=v['id'];r=q.loc[n];a=api[n];d=r.posted;posted=date.fromisoformat(d);available=posted
        assert not r.excluded
        date_good=(v['posted']==d+' [Actual]' and a['posted']=={'date':d,'type':'ACTUAL'} and v['submitted']==a['first_qc'] and v['submitted']<=d and not (set(a['aliases'])&set(q.index)))
        lead=v['lead'];co=int(r.permco);match=resolve(lead,d);tags=[];links=[];note=''
        if lead!=r.sponsor_name:tags.append('当前候选与首版名不同')
        if v['collabs']:tags.append('另列合作方')
        if key(r.sponsor_name) in key(v['collabs']) and key(r.sponsor_name)!=key(lead):tags.append('候选仅为合作方')
        if lead=='Ultragenyx Pharmaceutical Inc' and r.roster_last_ticker=='RARE' and d>='2021-02-12':
            match=resolve('Ultragenyx Pharmaceuticals Inc',d)
            tags.append('CRSP复数拼写与发行人法定名对照');links.append('https://ir.ultragenyx.com/static-files/7a42837c-4bdd-4922-b9ae-5e163f25ab95')
        override=overrides.get(n)
        if override:
            tags.append(override['tag']);links+=override['sources'];note=override['note']
            if override['action']=='hold':match=None
            if override['action']=='identify':
                match=resolve(override['historical_name'],d);available=max(posted,date.fromisoformat(override['known']))
                assert match
        if match and match[0]!=co:tags.append('归回另一牵头主体')
        if not match and not note:note='首版法律实体未在首次公开日唯一对应上市主体，或申办方为合作机构/非上市实体。'
        if not date_good:status='保留_公开日期或编号需复核'
        elif v['type']=='Not publicly disclosed in V1':status='保留_首版公开字段遮盖'
        elif v['type']!='Interventional':status='排除_首版非干预'
        elif not match:status='保留_公司归属或角色'
        elif not any(win(c,posted,available) for c in cutoff[match[0]]):status='未计_无合格有效证券持仓周'
        else:status='纳入'
        hits=[]
        if status=='纳入':
            for c in cutoff[match[0]]:
                if win(c,posted,available):adds[c,match[0]].add(n);hits.append(c)
        if match: matched,tk,name,start,end=match
        else:matched=tk=name=start=end=''
        decisions.append(dict(nct_id=n,posted=d,year=r.year,candidate_permco=co,candidate_ticker=r.roster_last_ticker,candidate_sponsor=r.sponsor_name,
            candidate_legal_names_at_post=' | '.join(sorted({v[2] for v in byco[co] if v[3]<=d<=v[4]})),
            original_submitted=v['submitted'],original_lead=lead,original_collaborators=v['collabs'],original_type=v['type'],protocol=v['protocol'],domains=v['domains'],
            current_lead=a['current']['leadSponsor']['name'],permco=matched,historical_ticker=tk,historical_name=name,name_start=start,name_end=end,evidence_available=str(available) if match else '',
            decision=status,reason=note,flags='|'.join(tags),held_company_weeks=len(hits),source=r.registry_url+'?tab=history&a=1#version-content-panel',secondary_sources=' | '.join(links)))
    dec=pd.DataFrame(decisions).sort_values(['year','nct_id']);dump(dec,out/'年度首版逐项核查.csv')
    dump(dec[(dec.decision!='纳入')|dec['flags'].str.contains('当前候选|归回|校正|冲突|交易|候选仅|更名|后于')],out/'角色与实体例外.csv')
    # Reconstruct prior baseline by NCT, including GitHub + prior fixed-window evidence for training.
    prev=pd.read_parquet(prior/'主训练期_去重临床计数.parquet')
    trainmap={(r.date,int(r.permco)):split(r.verified_ncts) for r in prev.itertuples()}
    legacy=defaultdict(list)
    for r in read(b/'试验匹配台账.csv').itertuples():
        if r.tier=='direct_evidence' and r.evidence_date and not r.override:
            legacy[int(r.permco)].append((r.nct_id,date.fromisoformat(r.posted),date.fromisoformat(r.evidence_date)))
    # Only keys from the course cohort for 2022–25; later outcomes and market fields are never read.
    keys=pd.read_parquet(b/'课堂周表_行情财务及新版临床.parquet',columns=['date','permco','period'],filters=[('date','>=',pd.Timestamp('2022-01-01'))])
    cohorts={(r.date.date(),int(r.permco)):r.period for r in keys.itertuples()}
    for k in trainmap:
        if k[0]>=date(2020,10,1):cohorts[k]='fit'
    weekly=[]
    for r in holdings.itertuples():
        c=r.date.date();co=int(r.permco);k=c,co
        old={n for n,d,proof in legacy[co] if win(c,d,proof)}
        assert len(old)==r.direct_90d_lb
        if k in trainmap:old=trainmap[k]
        add=adds[k];assert not (old&add)
        eligible=str(c)<=last.get(int(r.permno),'')
        assert not add or eligible
        weekly.append(dict(date=c,permco=co,permno=r.permno,ticker=r.ticker,security_active=eligible,course_period=cohorts.get(k,'outside_course_rows'),
            prior_verified_lb=len(old),new_verified_ncts='|'.join(sorted(add)),new_verified_count=len(add),verified_registration_90d_lb=len(old|add),verified_ncts='|'.join(sorted(old|add))))
    w=pd.DataFrame(weekly)
    assert sum(dec.held_company_weeks)==w.new_verified_count.sum() and len(cohorts)==int(w.course_period.ne('outside_course_rows').sum())
    w.to_parquet(out/'2020年末至2025_临床登记周表.parquet',index=False)
    classroom=w[w.course_period.ne('outside_course_rows')].copy()
    assert classroom.security_active.all()
    course=classroom[['date','permco','prior_verified_lb','new_verified_count','verified_registration_90d_lb','verified_ncts','course_period']].copy()
    oldtrain=prev[prev.date.map(lambda x:x<date(2020,10,1))][['date','permco','verified_registration_90d_lb','verified_ncts']].copy()
    oldtrain['prior_verified_lb']=oldtrain.verified_registration_90d_lb;oldtrain['new_verified_count']=0;oldtrain['course_period']='fit'
    course=pd.concat([oldtrain,course],ignore_index=True).sort_values(['date','permco'])
    assert not course.duplicated(['date','permco']).any() and len(course[course.course_period=='fit'])==25048 and len(course[course.course_period=='validation'])==7404 and len(course[course.course_period=='test'])==20121
    course.to_parquet(out/'课堂全期_去重临床补表.parquet',index=False)
    coverage=[]
    for yr,g in course.groupby(course.date.map(lambda x:x.year)):
        coverage.append(dict(year=yr,company_weeks=len(g),nonzero_before=int(g.prior_verified_lb.gt(0).sum()),nonzero_after=int(g.verified_registration_90d_lb.gt(0).sum()),issuers_after=int(g.loc[g.verified_registration_90d_lb.gt(0),'permco'].nunique())))
    dump(pd.DataFrame(coverage),out/'课堂覆盖_按公司周年份.csv')
    queue=q.reset_index()[['nct_id','year','posted','permco','sponsor_name','registry_url','prior_github','prior_window','prior_local','excluded','priority_in_year']].merge(dec[['nct_id','decision']],on='nct_id',how='left',validate='one_to_one')
    queue.loc[queue.excluded,'decision']='沿用既有台账';queue['decision']=queue.decision.fillna('待查首版')
    dump(queue,out/'全部候选及进度.csv')
    count=queue.groupby(['year','decision']).size().unstack(fill_value=0);count['合计']=count.sum(axis=1)
    count.to_csv(out/'核查进度_按首次公开年.csv',encoding='utf-8-sig')
    print(count.to_string());print(pd.DataFrame(coverage).to_string(index=False));print('NEW',dec[dec.decision=='纳入'].permco.nunique(),'issuers;',dec.held_company_weeks.gt(0).sum(),'trials')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
