"""Paired, freshly initialized financial feature ablations on the frozen development panel."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

STAGES = ['original', 'matched_coverage', 'as_filed_clock', 'as_filed_values', 'runway_availability', 'burn_status', 'with_runway', 'hybrid_clock', 'hybrid_values', 'hybrid_runway']
EXTRA = ['cash_unavailable', 'runway_known', 'nonburn', 'log_runway']
def net(n):
    return nn.Sequential(nn.Linear(n,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
def fingerprint(model):
    return hashlib.sha256(torch.cat([p.detach().flatten() for p in model.parameters()]).numpy().tobytes()).hexdigest()
def initialize(seed,base_dim,full_dim):
    torch.manual_seed(seed)
    initial=net(base_dim)
    extended=net(full_dim)
    with torch.no_grad():
        extended[0].weight.zero_()
        extended[0].weight[:,:base_dim].copy_(initial[0].weight)
        extended[0].bias.copy_(initial[0].bias)
        for index in [2,4]:
            extended[index].load_state_dict(initial[index].state_dict())
    return extended
def run(out,reference):
    sys.path.insert(0,str(reference))
    from run_models import FEATURES,SEEDS,KEYS,evaluate,block_delta
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frame=pd.read_parquet(out/'development_as_filed.parquet').sort_values(['date','permco']).reset_index(drop=True)
    fit=frame.period.eq('fit'); val=frame.period.eq('validation')
    assert (fit.sum(),val.sum())==(25048,7404) and frame.loc[fit,'exit'].max()<frame.loc[val,'date'].min() and frame.exit.max().year==2022
    assert not frame.duplicated(['date','permco']).any()
    joint=frame.audited_cash_assets.notna()&frame.vendor_at_sec_clock.notna()
    known=joint&frame.runway_known
    preds=frame.loc[val,KEYS+['target']].reset_index(drop=True)
    preds['auditable_cash']=joint[val].to_numpy()
    preds['auditable_runway']=known[val].to_numpy()
    records=[]; seed_stats=[]; curves=[]; coef=[]; prep={}
    flags=[c for c in FEATURES if frame.loc[fit,c].isna().nunique()>1]
    names=[*FEATURES,*[c+'_missing' for c in flags],*EXTRA]
    target=frame.loc[fit,'target'].to_numpy()
    vtarget=preds.target.to_numpy()
    for stage in STAGES:
        x=frame[FEATURES].copy()
        if stage=='matched_coverage':
            x['cash_assets']=frame.cash_assets.where(joint)
        if stage=='as_filed_clock':
            x['cash_assets']=frame.vendor_at_sec_clock.where(joint)
        if stage in ['as_filed_values','runway_availability','burn_status','with_runway']:
            x['cash_assets']=frame.audited_cash_assets.where(joint)
        if stage.startswith('hybrid_'):
            use=frame.vendor_at_sec_clock if stage=='hybrid_clock' else frame.audited_cash_assets
            x['cash_assets']=use.where(joint,frame.cash_assets)
        x=x.replace([np.inf,-np.inf],np.nan)
        fill=x[fit].median();filled=x.fillna(fill);mu=filled[fit].mean();sd=filled[fit].std(ddof=0).replace(0,1)
        e=pd.DataFrame(0.,index=x.index,columns=EXTRA)
        if stage!='original' and not stage.startswith('hybrid_'):
            e['cash_unavailable']=(~joint).astype(float)
        if stage in ['runway_availability','burn_status','with_runway','hybrid_runway']:
            e['runway_known']=known.astype(float)
        months=frame.log_runway.where(known)
        burn_mean=months[fit].mean();burn_sd=months[fit].std(ddof=0)
        if stage in ['burn_status','with_runway','hybrid_runway']:
            e['nonburn']=(known&frame.nonburn).astype(float)
        if stage in ['with_runway','hybrid_runway']:
            e['log_runway']=((months-burn_mean)/burn_sd).fillna(0)
        a=np.column_stack([(filled-mu)/sd,x[flags].isna(),e]).astype('float64')
        assert np.isfinite(a).all()
        prep[stage]=dict(features=names,median=fill.to_dict(),mean=mu.to_dict(),sd=sd.to_dict(),burn_log_mean=burn_mean,burn_log_sd=burn_sd)
        rows=np.column_stack([np.ones(fit.sum()),a[fit]])
        b=np.linalg.lstsq(rows,target,rcond=None)[0]
        preds[stage+'_linear']=np.einsum('ij,j->i',np.column_stack([np.ones(val.sum()),a[val]]),b)
        coef.extend(dict(stage=stage,feature=n,coefficient=c) for n,c in zip(['intercept',*names],b))
        X=torch.from_numpy(a[fit].astype('float32')); V=torch.from_numpy(a[val].astype('float32'))
        Y=torch.from_numpy(target.astype('float32'))
        scores=[]
        for seed in SEEDS:
            model=initialize(seed,len(FEATURES)+len(flags),X.shape[1]); start=fingerprint(model)
            gen=torch.Generator().manual_seed(seed)
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            best=float('inf');best_epoch=0;best_state=None
            for epoch in range(1,51):
                model.train()
                for idx in torch.randperm(len(X),generator=gen).split(256):
                    loss=(model(X[idx]).ravel()-Y[idx]).square().mean()+.0001*sum(p.square().sum() for p in model.parameters() if p.ndim==2)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                model.eval()
                with torch.no_grad():pr=model(V).ravel().numpy().astype(float)
                mse=np.mean((pr-vtarget)**2)
                curves.append(dict(stage=stage,seed=seed,epoch=epoch,rmse_pp=100*np.sqrt(mse)))
                if mse<best:
                    best=mse;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                if epoch-best_epoch>=8:break
            model.load_state_dict(best_state)
            with torch.no_grad():pr=model(V).ravel().numpy().astype(float)
            scores.append(pr)
            seed_stats.append(dict(stage=stage,seed=seed,epochs=epoch,best_epoch=best_epoch,initial_sha256=start,trained_sha256=fingerprint(model),**evaluate(preds,pr)))
            folder=out/'fresh_weights';folder.mkdir(exist_ok=True)
            torch.save(best_state,folder/f'{stage}_{seed}.pt')
        preds[stage+'_mlp']=np.mean(scores,axis=0)
        for kind in ['linear','mlp']:
            for group,sub in [('all',preds),('verified_cash',preds[preds.auditable_cash]),('verified_runway',preds[preds.auditable_runway])]:
                records.append(dict(stage=stage,model=kind,sample=group,n=len(sub),**evaluate(sub,sub[stage+'_'+kind].to_numpy())))
        print(stage,records[-6]['rmse_pp'],records[-3]['rmse_pp'],flush=True)
    preds['zero']=0.
    records.append(dict(stage='zero_excess',model='zero',sample='all',n=len(preds),**evaluate(preds,preds.zero.to_numpy())))
    stats=pd.DataFrame(seed_stats)
    assert stats.groupby('seed').initial_sha256.nunique().eq(1).all() and (stats.initial_sha256!=stats.trained_sha256).all()
    preds.to_parquet(out/'validation_predictions.parquet',index=False)
    pd.DataFrame(records).to_csv(out/'validation_metrics.csv',index=False)
    stats.to_csv(out/'seeds.csv',index=False)
    pd.DataFrame(curves).to_csv(out/'epochs.csv',index=False)
    pd.DataFrame(coef).to_csv(out/'linear_coefficients.csv',index=False)
    (out/'preprocessing.json').write_text(json.dumps(prep,indent=2))
    pairs=list(zip(STAGES[1:7],STAGES[:6]))+list(zip(STAGES[8:],STAGES[7:-1]))+[('hybrid_clock','original'),('hybrid_values','original'),('hybrid_runway','original'),('with_runway','as_filed_values'),('as_filed_values','original'),('with_runway','original')]
    deltas=[]
    for new,old in pairs:
        for model in ['linear','mlp']:
            t=block_delta(preds,new+'_'+model,old+'_'+model)
            deltas.append(t.assign(new=new,old=old,model=model))
    pd.concat(deltas).to_csv(out/'paired_uncertainty.csv',index=False)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path);ap.add_argument('reference_code_directory',type=Path)
    args=ap.parse_args();run(args.output,args.reference_code_directory)
