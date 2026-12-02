"""Walk-forward backtest: fit on earlier days, test on later unseen days, judge on P&L after fees.

python -m weather.backtest --data wdata
Writes wdata/backtest/{results.json,bets.csv,calib.csv} and wdata/model/params.json (fit on ALL days,
used by the live job).
"""
import argparse
import json
import os
from datetime import date

import numpy as np
import pandas as pd

from . import model as M
from .common import (CITIES, DEFAULT_MARGIN, FIRST_HOUR, LAST_HOUR, STAKE, bet_pnl, contracts_for,
                     edge_after_fee, fee, in_bracket, lst_day_bounds)

MARGINS = [0.02, 0.03, 0.05, 0.08, 0.10, 0.15]


def load(data_dir):
    hd = os.path.join(data_dir, "history")
    st = pd.read_csv(os.path.join(hd, "settled.csv"))
    cd = pd.read_csv(os.path.join(hd, "candles.csv"))
    ob = pd.read_csv(os.path.join(hd, "obs.csv"), parse_dates=["valid"])
    fc = pd.read_csv(os.path.join(hd, "fcst.csv"), parse_dates=["valid"])
    for df in (ob, fc):
        df["valid"] = pd.to_datetime(df.valid, utc=True)
    return st, cd, ob, fc


def features(st, ob, fc):
    rows = []
    days = st.groupby(["city", "date"]).value.first().reset_index()
    for city, g in days.groupby("city"):
        o = ob[ob.city == city]
        fm, fs = M.fc_mean(fc[fc.city == city])
        for r in g.itertuples():
            d = date.fromisoformat(r.date)
            a, _ = lst_day_bounds(d, CITIES[city]["std_off"])
            a = pd.Timestamp(a)
            oo = o[(o.valid > a - pd.Timedelta(hours=1)) & (o.valid <= a + pd.Timedelta(hours=25))]
            for f in M.day_features(a, oo, fm, fs):
                f.update(city=city, date=r.date, X=r.value)
                rows.append(f)
    return pd.DataFrame(rows)


def price_table(st, cd):
    """(ticker, ts) -> bid/ask, forward-filled up to 2 hours."""
    cd = cd.dropna(subset=["bid", "ask"]).sort_values(["ticker", "ts"])
    return {t: g[["ts", "bid", "ask"]].to_numpy() for t, g in cd.groupby("ticker")}


def px_at(tab, ticker, ts):
    a = tab.get(ticker)
    if a is None:
        return None
    i = np.searchsorted(a[:, 0], ts, side="right") - 1
    if i < 0 or ts - a[i, 0] > 7200:
        return None
    bid, ask = a[i, 1], a[i, 2]
    if not (0 <= bid < ask <= 1):
        return None
    return bid, ask


def score(feat, st, tab, params):
    """Model + market probability for every (city-day, hour, bracket)."""
    mk = st.groupby(["city", "date"])
    out = []
    for r in feat.itertuples():
        try:
            ms = mk.get_group((r.city, r.date))
        except KeyError:
            continue
        dist = M.temp_dist(params, r.city, r.h, r.M, r.e, r.Rf)
        if not dist:
            continue
        ts = int(r.t.timestamp())
        for m in ms.itertuples():
            lo = None if pd.isna(m.lo) else int(m.lo)
            hi = None if pd.isna(m.hi) else int(m.hi)
            p = M.bracket_prob(dist, lo, hi)
            q = px_at(tab, m.ticker, ts)
            out.append(dict(city=r.city, date=r.date, h=r.h, ts=ts, ticker=m.ticker, lo=lo, hi=hi,
                            p=min(max(p, 0.0), 1.0), y=int(m.result == "yes"),
                            bid=q[0] if q else np.nan, ask=q[1] if q else np.nan))
    df = pd.DataFrame(out, columns=["city", "date", "h", "ts", "ticker", "lo", "hi", "p", "y", "bid", "ask"])
    # market-implied probability: mids normalized within each event-hour (only if every bracket quoted)
    df["mid"] = (df.bid + df.ask) / 2
    g = df.groupby(["city", "date", "h"])
    full = g.mid.transform(lambda s: s.notna().all())
    df["pm"] = np.where(full, df.mid / g.mid.transform("sum"), np.nan)
    return df


def simulate(sc, margin, stake=STAKE, hours=(FIRST_HOUR, LAST_HOUR), pmin=0.02, pmax=0.97):
    """First time (per market & side) edge after fees beats the margin -> one $stake paper bet."""
    bets, done = [], set()
    s = sc[(sc.h >= hours[0]) & (sc.h <= hours[1])].dropna(subset=["bid", "ask"]).sort_values("ts")
    for r in s.itertuples():
        for side, pwin, price in (("YES", r.p, r.ask), ("NO", 1 - r.p, 1 - r.bid)):
            key = (r.ticker, side)
            if key in done or not (pmin <= price <= pmax):
                continue
            if edge_after_fee(pwin, price, stake) > margin:
                won = (r.y == 1) if side == "YES" else (r.y == 0)
                pnl, c = bet_pnl(price, won, stake)
                bets.append(dict(city=r.city, date=r.date, h=r.h, ticker=r.ticker, side=side, p_model=pwin,
                                 price=price, contracts=c, fee=fee(price, c), won=int(won), pnl=round(pnl, 4)))
                done.add(key)
    return pd.DataFrame(bets)


def logloss(p, y):
    p = np.clip(p, 0.01, 0.99)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def summarize(sc, bets):
    both = sc.dropna(subset=["pm"])
    res = {"rows": int(len(sc)), "compared_rows": int(len(both)), "days": int(sc[["city", "date"]].drop_duplicates().shape[0])}
    if len(both):
        res["logloss_model"] = logloss(both.p.values, both.y.values)
        res["logloss_market"] = logloss(both.pm.values, both.y.values)
        res["brier_model"] = float(np.mean((both.p - both.y) ** 2))
        res["brier_market"] = float(np.mean((both.pm - both.y) ** 2))
        byh = both.groupby("h").apply(lambda g: pd.Series({
            "model": logloss(g.p.values, g.y.values), "market": logloss(g.pm.values, g.y.values)}))
        res["logloss_by_hour"] = {int(k): v for k, v in byh.round(4).to_dict("index").items()}
    if len(bets):
        res.update(bets=int(len(bets)), win_rate=float(bets.won.mean()), pnl=float(bets.pnl.sum()),
                   pnl_per_bet=float(bets.pnl.mean()), fees=float(bets.fee.sum()),
                   avg_price=float(bets.price.mean()), avg_model_p=float(bets.p_model.mean()))
        # bootstrap CI on mean P&L per bet, resampling whole days (bets on a day are correlated)
        days = bets.groupby(["city", "date"]).pnl.agg(["sum", "count"]).to_numpy()
        rng = np.random.default_rng(7)
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(days), len(days))
            bs.append(days[i, 0].sum() / days[i, 1].sum())
        res["pnl_per_bet_ci90"] = [float(np.quantile(bs, 0.05)), float(np.quantile(bs, 0.95))]
        res["by_city"] = bets.groupby("city").pnl.agg(["count", "sum", "mean"]).round(3).to_dict("index")
        res["by_side"] = bets.groupby("side").pnl.agg(["count", "sum", "mean"]).round(3).to_dict("index")
        bk = pd.cut(bets.price, [0, .1, .25, .5, .75, .9, 1])
        res["by_price"] = {str(k): v for k, v in bets.groupby(bk, observed=True).pnl.agg(
            ["count", "sum", "mean"]).round(3).to_dict("index").items()}
        hb = pd.cut(bets.h, [6, 10, 13, 16, 20])
        res["by_hour"] = {str(k): v for k, v in bets.groupby(hb, observed=True).pnl.agg(
            ["count", "sum", "mean"]).round(3).to_dict("index").items()}
    else:
        res.update(bets=0, pnl=0.0)
    return res


def calib_table(sc):
    b = pd.cut(sc.p, [0, .05, .15, .3, .5, .7, .85, .95, 1.0], include_lowest=True)
    t = sc.groupby(b, observed=True).agg(n=("y", "size"), model_p=("p", "mean"), hit=("y", "mean"),
                                         market_p=("pm", "mean")).reset_index()
    t["bucket"] = t.p.astype(str)
    return t.drop(columns="p")


def run(data_dir, test_frac=0.4):
    st, cd, ob, fc = load(data_dir)
    st = st.dropna(subset=["value"])
    feat = features(st, ob, fc)
    feat = feat.dropna(subset=["X"])
    tab = price_table(st, cd)
    dates = sorted(feat.date.unique())
    cut = dates[int(len(dates) * (1 - test_frac))]
    tr, te = feat[feat.date < cut], feat[feat.date >= cut]
    print(f"days: train {tr.date.nunique()} ({dates[0]}..{cut}) test {te.date.nunique()}")

    # choose the margin on the TRAIN period only, using out-of-sample predictions within train
    tdates = sorted(tr.date.unique())
    mid = tdates[len(tdates) // 2]
    p_a = M.fit(tr[tr.date < mid])
    sc_val = score(tr[tr.date >= mid], st, tab, p_a)
    val = {m: summarize(sc_val, simulate(sc_val, m)) for m in MARGINS}
    ok = [m for m in MARGINS if val[m].get("bets", 0) >= 20]
    margin = max(ok, key=lambda m: val[m]["pnl_per_bet"]) if ok else DEFAULT_MARGIN

    params = M.fit(tr)
    sc = score(te, st, tab, params)
    test_bets = simulate(sc, margin)
    res = {"train_days": [str(dates[0]), str(cut)], "test_days": [str(cut), str(dates[-1])],
           "chosen_margin": margin,
           "validation_by_margin": {str(m): {k: val[m].get(k) for k in ("bets", "pnl_per_bet", "win_rate")}
                                    for m in MARGINS},
           "test": summarize(sc, test_bets),
           "test_by_margin": {str(m): {k: v for k, v in summarize(sc, simulate(sc, m)).items()
                                       if k in ("bets", "pnl", "pnl_per_bet", "win_rate", "pnl_per_bet_ci90")}
                              for m in MARGINS}}
    od = os.path.join(data_dir, "backtest")
    os.makedirs(od, exist_ok=True)
    test_bets.to_csv(os.path.join(od, "bets.csv"), index=False)
    calib_table(sc).to_csv(os.path.join(od, "calib.csv"), index=False)
    sc.to_csv(os.path.join(od, "scores_test.csv.gz"), index=False)

    # final params for live use: fit on everything
    final = M.fit(feat)
    final["margin"] = margin
    final["fit_days"] = [str(dates[0]), str(dates[-1])]
    os.makedirs(os.path.join(data_dir, "model"), exist_ok=True)
    M.save(final, os.path.join(data_dir, "model", "params.json"))
    with open(os.path.join(od, "results.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res["test"], indent=1, default=float)[:3000])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="wdata")
    ap.add_argument("--test-frac", type=float, default=0.4)
    a = ap.parse_args()
    run(a.data, a.test_frac)
