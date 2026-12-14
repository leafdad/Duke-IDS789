"""Weekly historical holding and twenty-session return conventions used in the project."""
import pandas as pd
import numpy as np

def compounded(returns):
    return np.prod(1.0 + returns, axis=0) - 1.0

def weekly_panel(root, periods):
    market = root / "market_data"
    before_test = [("dlycaldt", "<", pd.Timestamp(max(stop for _, stop in periods.values())).to_pydatetime())]
    stocks = pd.read_parquet(
        market / "crsp_daily_clean.parquet", filters=before_test,
        columns=["dlycaldt", "permno", "ret", "dlyprc", "dlycap", "is_delisting"],
    )
    bench = pd.read_parquet(
        market / "xbi_benchmark_daily.parquet", filters=before_test,
        columns=["dlycaldt", "ret", "dlyprc"],
    ).set_index("dlycaldt").sort_index()
    holdings = pd.read_parquet(
        market / "holding_market_panel.parquet",
        columns=["report_dt", "feature_date", "permno_final", "permco_final"],
        filters=[("report_dt", "<", pd.Timestamp(max(stop for _, stop in periods.values())).to_pydatetime())],
    )
    if not bench.index.is_unique or holdings.duplicated(["report_dt", "permco_final"]).any():
        raise ValueError("Expected unique benchmark dates and one security per company per report.")
    calendar = bench.index
    securities = np.sort(stocks.permno.unique())

    def grid(field):
        wide = stocks.pivot(index="dlycaldt", columns="permno", values=field)
        return wide.reindex(index=calendar, columns=securities).to_numpy(dtype=float, na_value=np.nan)

    returns, prices, caps, delists = (grid(col) for col in ("ret", "dlyprc", "dlycap", "is_delisting"))
    bench_ret = bench.ret.to_numpy(dtype=float)
    snapshots = holdings.groupby("report_dt")
    last_anchor = snapshots.feature_date.max()  # Entire mapped snapshot available under Mark's proxy.
    week_ends = pd.Series(calendar, index=calendar).resample("W-FRI").max().dropna()
    pieces = []
    counts = {}
    for period, (start, stop) in periods.items():
        start, stop = pd.Timestamp(start), pd.Timestamp(stop)
        tally = dict(cutoffs=0, no_fresh_snapshot_weeks=0, boundary_weeks=0,
                     member_rows=0, cutoff_unavailable=0, entry_unavailable=0,
                     incomplete_target=0, retained=0)
        for cutoff in week_ends[(week_ends >= start) & (week_ends < stop)]:
            tally["cutoffs"] += 1
            t = calendar.get_loc(cutoff)
            entry, exit_ = t + 1, t + 21
            if exit_ >= len(calendar) or calendar[exit_] >= stop:
                tally["boundary_weeks"] += 1
                continue
            eligible_reports = last_anchor.index[last_anchor <= cutoff]
            if eligible_reports.empty or (cutoff - eligible_reports.max()).days > 120:
                tally["no_fresh_snapshot_weeks"] += 1
                continue
            report = eligible_reports.max()
            h = snapshots.get_group(report)
            ids = h.permno_final.to_numpy(dtype=int)
            idx = pd.Index(securities).get_indexer(ids)
            if (idx < 0).any():
                raise ValueError("Historical holding missing from the stock axis")
            if t < 59:
                raise ValueError("Insufficient lookback calendar")
            past = returns[t-59:t+1, idx]
            forward = returns[entry+1:exit_+1, idx]
            benchmark_window = bench_ret[entry+1:exit_+1]
            assert len(forward) == len(benchmark_window) == 20
            at_cutoff = (prices[t, idx] > 0) & (delists[t, idx] == 0)
            at_entry = (prices[entry, idx] > 0) & (delists[entry, idx] == 0)
            complete = np.isfinite(forward).all(axis=0) & np.isfinite(benchmark_window).all()
            if not (bench.dlyprc.iloc[entry] > 0 and bench.dlyprc.iloc[exit_] > 0):
                raise ValueError("Missing XBI endpoint")
            keep = at_cutoff & at_entry & complete
            tally["member_rows"] += len(ids)
            tally["cutoff_unavailable"] += int((~at_cutoff).sum())
            tally["entry_unavailable"] += int((at_cutoff & ~at_entry).sum())
            tally["incomplete_target"] += int((at_cutoff & at_entry & ~complete).sum())
            tally["retained"] += int(keep.sum())
            cap = caps[t, idx]
            frame = pd.DataFrame({
                "period": period, "date": cutoff, "entry": calendar[entry], "exit": calendar[exit_],
                "report": report, "anchor": last_anchor.loc[report], "permno": ids,
                "permco": h.permco_final.to_numpy(dtype=int),
                "stock_ret_20": compounded(past[-20:]), "stock_ret_60": compounded(past),
                "stock_vol_20": np.std(past[-20:], axis=0, ddof=1) * np.sqrt(252),
                "log_market_cap": np.log(np.where(cap > 0, cap * 1000., np.nan)),
                "xbi_ret_20": compounded(bench_ret[t-19:t+1]),
                "target": compounded(forward) - compounded(benchmark_window),
            })
            pieces.append(frame.loc[keep])
        counts[period] = tally
    panel = pd.concat(pieces, ignore_index=True).sort_values(["date", "permno"]).reset_index(drop=True)
    assert not panel.duplicated(["date", "permco"]).any()
    assert (panel.anchor <= panel.date).all() and (panel.date < panel.entry).all()
    # Independent labeled-date slice and direct scalar multiplication for one row per period.
    for period, (_, stop) in periods.items():
        sample = panel.loc[panel.period == period]
        assert len(sample) and sample.exit.max() < pd.Timestamp(stop)
        row = sample.iloc[len(sample)//2]
        days = calendar[(calendar > row.entry) & (calendar <= row.exit)]
        raw = stocks[stocks.permno == row.permno].set_index("dlycaldt")
        y = (1 + raw.loc[days, "ret"]).prod() - (1 + bench.loc[days, "ret"]).prod()
        assert len(days) == 20 and np.isclose(y, row.target, atol=1e-12)
        counts[period].update(weeks=int(sample.date.nunique()), issuers=int(sample.permco.nunique()),
                              first_cutoff=str(sample.date.min().date()), last_cutoff=str(sample.date.max().date()))
    return panel, counts
