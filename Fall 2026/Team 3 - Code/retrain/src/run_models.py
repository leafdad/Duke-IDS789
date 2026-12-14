"""Validation-only reproducible baseline on the frozen classroom cohort."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
import torch
from torch import nn

FEATURES=['stock_ret_20','stock_ret_60','stock_vol_20','log_market_cap','xbi_ret_20','cash_assets']
SEEDS=(78912071,78912072,78912073)
KEYS=['date','permco','permno','entry','exit']
def sh(array): return hashlib.sha256(array.tobytes()).hexdigest()
def block_delta(df,pred1,pred0):
    blocks=[]
    for _,g in df.groupby('date',sort=True):
        y=g.target.to_numpy(); a=g[pred1].to_numpy(); b=g[pred0].to_numpy()
        blocks.append([len(y),sum((a-y)**2),sum((b-y)**2),sum(abs(a-y)),sum(abs(b-y)),
                       g[pred1].rank().corr(g.target.rank()),g[pred0].rank().corr(g.target.rank())])
    vals=np.array(blocks)
    def summary(z):
        n,s1,s0,m1,m0=z[:,:5].sum(axis=0)
        return np.array([100*(np.sqrt(s1/n)-np.sqrt(s0/n)),100*(m1-m0)/n,np.nanmean(z[:,5]-z[:,6])])
    rng=np.random.default_rng(20261207)
    L=8; n=len(vals); out=[]
    for _ in range(4000):
        starts=rng.integers(0,n,size=(n+L-1)//L)
        ix=((starts[:,None]+np.arange(L))%n).ravel()[:n];out.append(summary(vals[ix]))
    q=np.quantile(out,[.025,.975],axis=0)
    return pd.DataFrame(dict(metric=['RMSE_pp','MAE_pp','rank_IC'],delta=summary(vals),low=q[0],high=q[1]))
def evaluate(frame,preds):
    e=preds-frame.target.to_numpy()
    tmp=pd.DataFrame({'date':frame.date.to_numpy(),'p':preds,'y':frame.target.to_numpy()})
    ic=[g.p.rank().corr(g.y.rank()) for _,g in tmp.groupby('date') if len(g)>=10 and g.p.nunique()>1 and g.y.nunique()>1]
    return dict(rmse_pp=float(np.sqrt(np.mean(e*e))*100),mae_pp=float(np.abs(e).mean()*100),rank_ic=float(np.mean(ic)) if ic else None,rank_weeks=len(ic))
def main(root,out,clinical=None,fit_start=2018,mask_registry=False):
    if mask_registry and clinical is None:raise ValueError("Constant registry control requires the same clinical input")
    if fit_start==2011 and clinical is not None:raise ValueError("Earlier history supports the financial-only sensitivity")
    features=list(FEATURES)
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    path=root/'data/analysis/class_validation_dec04/development_panel.parquet'
    frame=pd.read_parquet(path,columns=['period',*KEYS,'target','rdq','anchor',*FEATURES],filters=[('date','>=',pd.Timestamp(f'{min(2018,fit_start)}-01-01')),('exit','<',pd.Timestamp('2023-01-01'))]).sort_values(['date','permco'])
    if clinical is not None:
        study_col='verified_registration_90d_lb'
        supplement=pd.read_parquet(clinical,columns=['date','permco','course_period',study_col],filters=[('course_period','in',['fit','validation'])])
        supplement['date']=pd.to_datetime(supplement.date)
        supplement=supplement.rename(columns={'course_period':'period'})
        assert len(supplement)==len(frame)
        frame=frame.merge(supplement,on=['date','permco','period'],how='left',validate='one_to_one').sort_values(['date','permco'])
        assert frame[study_col].notna().all() and frame[study_col].ge(0).all()
        if mask_registry:frame[study_col]=0.0
        features.append(study_col)
    fit=frame[frame.period=='fit'];valid=frame[frame.period=='validation']
    assert (len(fit),len(valid))==((50256 if fit_start==2011 else 25048),7404) and fit.exit.max()<valid.date.min()
    assert valid.date.min().year==2022 and fit.exit.max().year==2021 and frame.exit.max().year==2022
    assert not frame.duplicated(['date','permco']).any() and (frame.rdq<frame.date).all() and (frame.anchor<=frame.date).all()
    assert (frame.date<frame.entry).all() and (frame.entry<frame.exit).all() and np.isfinite(frame.target).all()
    if fit_start==2021:
        fit=fit[fit.date.dt.year==2021]
        assert len(fit)==8508
    x0=fit[features].replace([np.inf,-np.inf],np.nan); fill=x0.median();z=x0.fillna(fill);mu=z.mean();sd=z.std(ddof=0).replace(0,1)
    flags=list(x0.columns[x0.isna().nunique()>1])
    def transform(frame):
        x=frame[features].replace([np.inf,-np.inf],np.nan)
        return np.column_stack([(x.fillna(fill)-mu)/sd,x[flags].isna()]).astype('float64')
    x=transform(fit);v=transform(valid); y=fit.target.to_numpy();labels=valid.target.to_numpy()
    assert np.isfinite(x).all() and np.isfinite(v).all()
    # OLS with intercept, no optimizer/checkpoint state.
    design=np.column_stack([np.ones(len(x)),x]); beta=np.linalg.lstsq(design,y,rcond=None)[0]
    preds=valid[KEYS+['target']].copy();preds['zero']=0.;preds['linear']=np.einsum('ij,j->i',np.column_stack([np.ones(len(v)),v]),beta)
    assert np.isfinite(preds.linear).all() and np.isfinite(beta).all()
    X=torch.from_numpy(x.astype('float32'));V=torch.from_numpy(v.astype('float32'));Y=torch.from_numpy(y.astype('float32'))
    curves=[];fits=[];out_scores=[]
    for seed in SEEDS:
        torch.manual_seed(seed);gen=torch.Generator().manual_seed(seed)
        net=nn.Sequential(nn.Linear(X.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
        init=sh(torch.cat([p.detach().flatten() for p in net.parameters()]).numpy())
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        best=float('inf');best_epoch=0;best_state=None
        for epoch in range(1,51):
            net.train()
            for idx in torch.randperm(len(X),generator=gen).split(256):
                loss=(net(X[idx]).ravel()-Y[idx]).square().mean()+.0001*sum(p.square().sum() for p in net.parameters() if p.ndim==2)
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            net.eval()
            with torch.no_grad(): pr=net(V).ravel().numpy().astype(float)
            mse=np.mean((pr-labels)**2);curves.append(dict(seed=seed,epoch=epoch,validation_rmse_pp=100*np.sqrt(mse)))
            if mse<best:
                best=mse;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
            if epoch-best_epoch>=8:break
        net.load_state_dict(best_state)
        with torch.no_grad(): pr=net(V).ravel().numpy().astype(float)
        preds[f'mlp_{seed}']=pr
        final=sh(torch.cat([p.detach().flatten() for p in net.parameters()]).numpy())
        assert init!=final
        fits.append(dict(seed=seed,epochs_run=epoch,best_epoch=best_epoch,initial_sha256=init,fitted_sha256=final,**evaluate(valid,pr)))
        torch.save(best_state,out/f'mlp_{seed}.pt')
    preds['mlp']=preds[[f'mlp_{s}' for s in SEEDS]].mean(axis=1)
    for name in ['zero','linear','mlp']:out_scores.append(dict(model=name,**evaluate(valid,preds[name].to_numpy())))
    preds.to_parquet(out/'validation_predictions.parquet',index=False)
    pd.DataFrame(fits).to_csv(out/'seeds.csv',index=False);pd.DataFrame(curves).to_csv(out/'epochs.csv',index=False)
    pd.DataFrame(out_scores).to_csv(out/'validation_metrics.csv',index=False)
    block_delta(preds,'mlp','linear').to_csv(out/'mlp_minus_linear.csv',index=False)
    pd.DataFrame(dict(feature=['intercept',*features,*[c+'_missing' for c in flags]],coefficient=beta)).to_csv(out/'linear_coefficients.csv',index=False)
    (out/'preprocess.json').write_text(json.dumps(dict(features=features,mean=mu.to_dict(),sd=sd.to_dict(),median=fill.to_dict(),flags=flags),indent=2))
    cohort={k:dict(rows=len(f),weeks=f.date.nunique(),companies=f.permco.nunique(),first=str(f.date.min().date()),last=str(f.date.max().date()),max_exit=str(f.exit.max().date()),keys_sha256=hashlib.sha256(f[KEYS].to_csv(index=False).encode()).hexdigest()) for k,f in [('train',fit),('validation',valid)]}
    (out/'protocol.json').write_text(json.dumps(dict(cohort=cohort,criterion='pooled RMSE; paired circular 8-week bootstrap, 4000 repeats, descriptive on validation',seeds=SEEDS,learning_rate=.001,batch_size=256,penalty=.0001,patience=8,max_epochs=50,hidden=[32,16],primary_prediction='equal-weight mean of three fresh MLPs',linear='OLS with intercept fitted via least squares',input=str(path),training_year_start=fit_start,mask_registry=mask_registry,clinical_input=str(clinical) if clinical else None,torch=torch.__version__),indent=2))
    print(pd.DataFrame(out_scores).to_string(index=False));print(cohort)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);a.add_argument('--clinical',type=Path);a.add_argument('--fit-start',type=int,choices=[2011,2018,2021],default=2018);a.add_argument('--mask-registry',action='store_true');args=a.parse_args();main(args.root,args.out,args.clinical,args.fit_start,args.mask_registry)
