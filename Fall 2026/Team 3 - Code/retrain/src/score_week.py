"""Score a CSV of dated, point-in-time issuer observations with a released model pair."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from score import predict, REG

def score(models, rows):
    spec=json.loads((models/'preprocess.json').read_text())
    card=json.loads((models/'model_card.json').read_text())
    keys=['date','permco']
    required=keys+spec['features']
    missing=set(required)-set(rows)
    if missing: raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    x=rows[required].copy()
    x['date']=pd.to_datetime(x.date,format='%Y-%m-%d',errors='raise')
    if x.empty or x[keys].isna().any().any() or x.duplicated(keys).any():
        raise ValueError('Provide at least one observation and unique, complete date/permco keys.')
    if (x.date<=pd.Timestamp(card['last_label_exit'])).any():
        raise ValueError('Use a cutoff after the final training label became known.')
    for f in spec['features']: x[f]=pd.to_numeric(x[f],errors='raise')
    if np.isinf(x[spec['features']].to_numpy()).any():raise ValueError('Infinite feature value.')
    if x[list(set(spec['features'])-set(spec['flags']))].isna().any().any():
        raise ValueError('A required financial or registration field is missing.')
    if REG in x and ((x[REG]<0) | (x[REG]%1!=0)).any():
        raise ValueError('The registration count must be a nonnegative integer.')
    torch.set_num_threads(1)
    ols,mlp=predict(x,models)
    result=x[keys].copy();result['linear_excess_pp']=100*ols;result['mlp_excess_pp']=100*mlp
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['models','input','output']:p.add_argument(arg,type=Path)
    args=p.parse_args()
    score(args.models,pd.read_csv(args.input)).to_csv(args.output,index=False)
