"""Fit post-evaluation estimators on all eligible historical labels. No test scoring here."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from financial_input import cash_to_assets
from identity_history import complete_name_windows, name_intervals
from market_panel import weekly_panel
from run_models import FEATURES, SEEDS
from score import REG

def fit_block(frame, features, epochs, destination):
    destination.mkdir()
    x = frame[features].replace([np.inf,-np.inf],np.nan)
    median = x.median()
    filled = x.fillna(median)
    mean, std = filled.mean(), filled.std(ddof=0).replace(0,1)
    flags = list(x.columns[x.isna().nunique() > 1])
    values = np.column_stack([(filled-mean)/std, x[flags].isna()]).astype('float64')
    y = frame.target.to_numpy()
    assert np.isfinite(values).all() and np.isfinite(y).all()
    spec = dict(features=features, mean=mean.to_dict(), sd=std.to_dict(), median=median.to_dict(), flags=flags)
    (destination/'preprocess.json').write_text(json.dumps(spec, indent=2))
    design = np.column_stack([np.ones(len(y)),values])
    coefficients = np.linalg.lstsq(design,y,rcond=None)[0]
    pd.DataFrame({'feature':['intercept',*features,*[v+'_missing' for v in flags]],
                  'coefficient':coefficients}).to_csv(destination/'linear_coefficients.csv',index=False)
    train = torch.tensor(values,dtype=torch.float32)
    target = torch.tensor(y,dtype=torch.float32)
    fingerprints = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        shuffle = torch.Generator().manual_seed(seed)
        model = nn.Sequential(nn.Linear(train.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
        def fingerprint():
            return hashlib.sha256(torch.cat([p.detach().flatten() for p in model.parameters()]).numpy().tobytes()).hexdigest()
        initial = fingerprint()
        optimizer = torch.optim.Adam(model.parameters(),lr=.001)
        for _ in range(int(epochs.loc[seed])):
            for batch in torch.randperm(len(train),generator=shuffle).split(256):
                penalty = sum(p.square().sum() for p in model.parameters() if p.ndim==2)
                loss = (model(train[batch]).ravel()-target[batch]).square().mean()+.0001*penalty
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        fingerprints[str(seed)] = dict(epochs=int(epochs.loc[seed]),initial=initial,fitted=fingerprint())
        torch.save(model.state_dict(), destination/f'mlp_{seed}.pt')
    model_card = dict(usage='Post-evaluation research scores; no subsequent evaluation in the dataset.',
                      rows=len(frame),issuers=int(frame.permco.nunique()),weeks=int(frame.date.nunique()),
                      first_cutoff=str(frame.date.min().date()),last_cutoff=str(frame.date.max().date()),
                      last_label_exit=str(frame.exit.max().date()),seeds=fingerprints)
    (destination/'model_card.json').write_text(json.dumps(model_card,indent=2))
    return model_card

def main(root, audit, evaluated, out):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    data = root/'data'
    market, _ = weekly_panel(data/'processed',{'all':('2011-01-01','2026-01-01')})
    dated = market.loc[complete_name_windows(market,name_intervals(data))]
    market = cash_to_assets(data,dated,'2026-01-01').dropna(subset=['cash_assets']).sort_values(['date','permco'])
    keys=['date','permco']
    assert len(market)==79444 and not market.duplicated(keys).any()
    old = pd.read_parquet(audit/'课堂全期_去重临床补表.parquet',columns=[*keys,REG])
    wide = pd.read_parquet(audit/'2020年末至2025_临床登记周表.parquet',columns=[*keys,REG])
    overlay = pd.concat([old,wide]).drop_duplicates()
    overlay["date"] = pd.to_datetime(overlay.date)
    assert not overlay.duplicated(keys).any()
    clinical = market[market.date.dt.year>=2018].merge(overlay,how='left',on=keys,validate='one_to_one')
    assert clinical[REG].ge(0).all() and len(clinical)==54236
    out.mkdir(exist_ok=False)
    saved={}
    for name,frame,columns,selection in [('financial',market,FEATURES,evaluated/'long_fit'),
                                         ('financial_clinical',clinical,[*FEATURES,REG],evaluated/'fits/加登记重训')]:
        epochs = pd.read_csv(selection/'seeds.csv').set_index('seed').best_epoch
        saved[name] = fit_block(frame,columns,epochs,out/name)
    print(json.dumps({k:{x:v[x] for x in ('rows','weeks','issuers','last_label_exit')} for k,v in saved.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ['root','audit','evaluated','out']:p.add_argument(field,type=Path)
    main(**vars(p.parse_args()))
