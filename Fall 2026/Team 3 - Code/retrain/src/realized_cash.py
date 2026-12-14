"""Reconcile every unpriced holding in the frozen simulation against dated source records."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Values are dollars per original share. Each CVR receives a zero mark.
CASH = {
    15282: ("KDNY", 40.00, "https://www.sec.gov/Archives/edgar/data/1435049/000119312523210803/d103891d8k.htm"),
    14054: ("MRTX", 58.00, "https://www.bms.com/investors/shareholder-services/mirati-faqs.html"),
    19639: ("INBX", 30.00, "https://www.sec.gov/Archives/edgar/data/2007919/000200791925000081/inhibrx-20250630.htm"),
    21589: ("VERV", 10.50, "https://investor.lilly.com/node/52626"),
    19070: ("ETNB", 14.50, "https://www.sec.gov/Archives/edgar/data/1785173/000119312525257616/d48446d8k.htm"),
    26126: ("MTSR", 65.60, "https://www.sec.gov/Archives/edgar/data/78003/000007800325000159/pfe-20251113.htm"),
    18772: ("AKRO", 54.00, "https://www.novonordisk.com/content/nncorp/global/en/news-and-media/news-and-ir-materials/news-details.html?id=916467"),
}
PRICE_ONLY = {
    90178: ("ALNY", "https://www.sec.gov/Archives/edgar/data/1178670/000117867024000008/alny-20231231.htm"),
    16383: ("CRSP", "https://www.sec.gov/Archives/edgar/data/1674416/000095017024017571/crsp-20231231.htm"),
}
FEE = 0.001

def net_return(gross):
    return (1 - FEE) ** 2 * (1 + gross) - 1

def reconcile(local, out):
    keys = ["date", "permno"]
    dates = pd.read_parquet(out / "pretrade_scores.parquet", columns=[*keys, "entry", "exit"])
    trades = pd.read_parquet(out / "trade_audit.parquet").merge(dates, on=keys, validate="one_to_one")
    pending = trades.loc[trades.status.eq("unresolved")]
    assert set(pending.permno) == set(CASH) | set(PRICE_ONLY) and pending.permno.is_unique
    fields = ["PERMNO", "DlyCalDt", "DlyPrc", "DlyCumFacPr", "DlyDelFlg", "DlyRet", "DlyRetMissFlg"]
    raw = pd.read_csv(local / "data/raw/crsp_daily_stock_ciz.csv", usecols=fields,
                      parse_dates=["DlyCalDt"], low_memory=False).drop_duplicates()
    audit = []
    for row in pending.itertuples():
        x = raw.loc[(raw.PERMNO == row.permno) & raw.DlyCalDt.between(row.entry, row.exit)].sort_values("DlyCalDt")
        assert x.DlyCalDt.is_unique and x.DlyCalDt.iloc[0] == row.entry
        entry = x.DlyPrc.iloc[0]
        assert entry > 0
        spin_credit = 0.
        if row.permno in CASH:
            ticker, cash, source = CASH[row.permno]
            if ticker == "INBX":
                # New INBX is a different security. Liquidate the distributed 1/4 share at its first regular close.
                spin = raw.loc[(raw.PERMNO == 25044) & (raw.DlyCalDt == x.DlyCalDt.iloc[-1]), "DlyPrc"].unique()
                assert len(spin) == 1 and spin[0] > 0
                spin_credit = spin[0] / 4
            exit_value = cash + spin_credit
            assert x.DlyDelFlg.iloc[-1] == "Y"
            np.testing.assert_allclose(1+x.DlyRet.iloc[-1], exit_value/x.DlyPrc.iloc[-2], rtol=2e-6)
            method = "closing cash consideration and separately priced spin-off, zero CVR credit" if spin_credit else "cash consideration only, zero CVR credit"
        else:
            ticker, source = PRICE_ONLY[row.permno]
            assert x.DlyCalDt.iloc[-1] == row.exit and x.DlyCumFacPr.dropna().nunique() == 1
            exit_value = x.DlyPrc.iloc[-1]
            assert exit_value > 0
            method = "endpoint closing prices with unchanged split factor, no dividend credit"
        gross = exit_value / entry - 1
        trades.loc[row.Index, ["gross","net"]] = [gross, net_return(gross)]
        audit.append(dict(ticker=ticker, window_start=str(row.entry.date()), window_end=str(row.exit.date()),
                          entry_price=entry, cash_or_exit_price=exit_value, spin_credit_per_parent=spin_credit,
                          gross_return=gross, method=method, source=source))
    assert trades[["gross","net"]].notna().all().all()
    pd.DataFrame(audit).to_csv(out / "cash_sources.csv", index=False)
    return trades

def summarize(local, out):
    trades = reconcile(local, out)
    calendar = pd.read_csv(out / "holding_windows.csv", parse_dates=["date","entry","exit"])
    rows = []
    for w in calendar.itertuples():
        active = trades.loc[trades.date == w.date]
        for model in ["A","B","C","D","XBI","equal_all"]:
            if model == "XBI":
                gross, net = w.XBI, net_return(w.XBI)
                buys, sales = 1-FEE, (1-FEE)*(1+gross)
            else:
                basket = active if model == "equal_all" else active.loc[active["pick_"+model]]
                gross, net = basket.gross.mean(), basket.net.mean()
                filled = basket.status.ne("unfilled_cash")
                buys = (1-FEE)*filled.mean()
                sales = (1-FEE)*(1+basket.gross[filled]).sum()/len(basket)
            rows.append(dict(date=w.date, model=model, net=net, gross=gross,
                             buy_notional_per_open_nav=buys, sale_notional_per_open_nav=sales))
    windows = pd.DataFrame(rows)
    windows.to_csv(out / "cash_windows.csv", index=False)
    stats = []
    for model, g in windows.groupby("model", sort=False):
        wealth = np.r_[1., np.cumprod(1 + g.net.to_numpy())]
        stats.append(dict(model=model, gross_pct=100*(np.prod(1+g.gross)-1),
                          net_pct=100*(wealth[-1]-1), profitable_windows=int((g.net>0).sum()),
                          avg_one_way_turnover_pct=50*(g.buy_notional_per_open_nav+g.sale_notional_per_open_nav).mean(),
                          terminal_observation_drawdown_pct=100*(wealth/np.maximum.accumulate(wealth)-1).min()))
    bench = pd.read_parquet(local/"data/processed/market_data/xbi_benchmark_daily.parquet",
                            columns=["date","xbi_ret"]).set_index("date").xbi_ret.sort_index()
    held = bench.loc[(bench.index > calendar.entry.min()) & (bench.index <= calendar.exit.max())]
    gross = np.prod(1+held)-1
    stats.append(dict(model="XBI_buy_hold", gross_pct=100*gross, net_pct=100*net_return(gross)))
    pd.DataFrame(stats).to_csv(out/"cash_replay.csv", index=False)

if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
