from pathlib import Path
import sys
import pandas as pd
out=Path(sys.argv[1]);w=pd.read_csv(out/'cash_windows.csv').pivot(index='date',columns='model',values='net')
def net(x):return 100*((1+x).prod()-1)
pd.DataFrame([dict(omitted=i,D_minus_C_pp=net(w.D.drop(i))-net(w.C.drop(i)),D_minus_XBI_pp=net(w.D.drop(i))-net(w.XBI.drop(i))) for i in w.index]).to_csv(out/'portfolio_omit_one.csv',index=False)
