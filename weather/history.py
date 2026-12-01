"""Build / extend the history dataset used for backtesting and fitting.

python -m weather.history --data wdata --since 2026-05-01
Writes wdata/history/{settled,candles,obs,fcst}.csv (incremental; safe to re-run).
"""
import argparse
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .common import CITIES, lst_day_bounds
from .data import iem_obs, market_candles, model_forecasts, pmap, settled_markets


def event_day(ev):
    return datetime.strptime(ev.split("-")[1], "%y%b%d").date()


def _merge(path, new, keys):
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old, new]).drop_duplicates(keys, keep="last")
    new.to_csv(path, index=False)
    return new


def build(data_dir, since):
    hd = os.path.join(data_dir, "history")
    os.makedirs(hd, exist_ok=True)
    today = datetime.now(timezone.utc).date()
    sp = os.path.join(hd, "settled.csv")
    start = since
    if os.path.exists(sp):
        old = pd.read_csv(sp)
        if len(old):
            start = max(since, pd.to_datetime(old.close_time).max().date() - timedelta(days=4))
    print("settled markets since", start)
    frames = []
    for city, c in CITIES.items():
        df = settled_markets(c["series"], datetime(start.year, start.month, start.day, tzinfo=timezone.utc))
        if len(df):
            df["city"] = city
            df["date"] = df.event.map(lambda e: str(event_day(e)))
            frames.append(df)
        print(city, len(df))
    settled = _merge(sp, pd.concat(frames) if frames else pd.DataFrame(), ["ticker"])
    settled = settled[pd.to_datetime(settled.date).dt.date >= since]

    # candles for any market we don't have yet
    cp = os.path.join(hd, "candles.csv")
    have = set(pd.read_csv(cp).ticker.unique()) if os.path.exists(cp) else set()
    todo = settled[~settled.ticker.isin(have)]
    print("candles to fetch:", len(todo))

    def one(r):
        d = date.fromisoformat(r.date)
        a, _ = lst_day_bounds(d, CITIES[r.city]["std_off"])
        s, e = int(a.timestamp()) + 4 * 3600, int(a.timestamp()) + 23 * 3600
        try:
            return market_candles(CITIES[r.city]["series"], r.ticker, s, e, hist=(r.src == "hist"))
        except Exception as ex:
            print("candle fail", r.ticker, ex)
            return []

    rows = []
    for chunk_start in range(0, len(todo), 300):
        chunk = list(todo.iloc[chunk_start:chunk_start + 300].itertuples())
        for res in pmap(one, chunk, workers=5):
            rows += res
        print("  candles", min(chunk_start + 300, len(todo)), "/", len(todo))
    if rows:
        _merge(cp, pd.DataFrame(rows), ["ticker", "ts"])

    # station obs + model forecasts (re-pull the last few days to fill late data)
    op, fp = os.path.join(hd, "obs.csv"), os.path.join(hd, "fcst.csv")
    o_start = start - timedelta(days=2)
    obs_frames, fc_frames = [], []
    for city, c in CITIES.items():
        d0 = o_start
        while d0 <= today:
            d1 = min(d0 + timedelta(days=60), today + timedelta(days=1))
            try:
                o = iem_obs(c["iem"], d0, d1)
                o["city"] = city
                obs_frames.append(o)
            except Exception as ex:
                print("obs fail", city, ex)
            try:
                f = model_forecasts(city, d0, min(d1, today))
                f["city"] = city
                fc_frames.append(f)
            except Exception as ex:
                print("fcst fail", city, ex)
            d0 = d1 + timedelta(days=1)
        print("obs/fcst", city)
    if obs_frames:
        o = pd.concat(obs_frames)
        o["valid"] = o.valid.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        _merge(op, o[["city", "valid", "tmpf", "max6"]], ["city", "valid"])
    if fc_frames:
        f = pd.concat(fc_frames)
        f["valid"] = f.valid.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        f["f"] = f.f.round(2)
        _merge(fp, f[["city", "valid", "model", "f"]], ["city", "valid", "model"])
    print("history done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="wdata")
    ap.add_argument("--since", default="2026-05-01")
    a = ap.parse_args()
    build(a.data, date.fromisoformat(a.since))
