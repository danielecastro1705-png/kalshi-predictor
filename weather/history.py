"""Build / extend the history dataset used for backtesting and fitting.

python -m weather.history --data wdata --since 2026-05-01
Writes wdata/history/{settled,candles,obs,fcst}.csv (incremental; safe to re-run).
"""
import argparse
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .common import CITIES, lst_day_bounds
from .data import event_candles, iem_obs, market_candles, model_forecasts, pmap, settled_markets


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
    print("settled markets since", start, flush=True)
    frames = []
    for city, c in CITIES.items():
        df = settled_markets(c["series"], datetime(start.year, start.month, start.day, tzinfo=timezone.utc))
        if len(df):
            df["city"] = city
            df["date"] = df.event.map(lambda e: str(event_day(e)))
            frames.append(df)
        print(city, len(df), flush=True)
    settled = _merge(sp, pd.concat(frames) if frames else pd.DataFrame(), ["ticker"])
    settled = settled[pd.to_datetime(settled.date).dt.date >= since]

    # candles for any market we don't have yet: one call per event for recent (live-API) events,
    # one call per market for archived ones. Saved after every batch so a timeout never loses work.
    cp = os.path.join(hd, "candles.csv")
    have = set(pd.read_csv(cp).ticker.unique()) if os.path.exists(cp) else set()
    todo = settled[~settled.ticker.isin(have)]
    jobs = []
    for (ev, src), g in todo.groupby(["event", "src"]):
        r = g.iloc[0]
        if src == "live":
            jobs.append(("event", r.city, ev, r.date, None))
        else:
            jobs += [("market", r.city, ev, r.date, t) for t in g.ticker]
    print(f"candle jobs: {len(jobs)} ({len(todo)} markets)", flush=True)

    def one(job):
        kind, city, ev, d, tk = job
        a, _ = lst_day_bounds(date.fromisoformat(d), CITIES[city]["std_off"])
        s, e = int(a.timestamp()) + 4 * 3600, int(a.timestamp()) + 23 * 3600
        try:
            if kind == "event":
                return event_candles(CITIES[city]["series"], ev, s, e)
            return market_candles(CITIES[city]["series"], tk, s, e, hist=True)
        except Exception as ex:
            print("candle fail", ev, tk, ex, flush=True)
            return []

    for k in range(0, len(jobs), 400):
        rows = []
        for res in pmap(one, jobs[k:k + 400], workers=4):
            rows += res
        if rows:
            _merge(cp, pd.DataFrame(rows), ["ticker", "ts"])
        print(f"  candles {min(k + 400, len(jobs))}/{len(jobs)} jobs, +{len(rows)} rows", flush=True)

    # station obs + model forecasts: each file tracks its own coverage per city (re-pull the last 2 days)
    op, fp = os.path.join(hd, "obs.csv"), os.path.join(hd, "fcst.csv")

    def start_for(path, city):
        if not os.path.exists(path):
            return since
        df = pd.read_csv(path, usecols=["city", "valid"])
        v = pd.to_datetime(df[df.city == city].valid)
        if v.empty or v.min().date() > since + timedelta(days=1):
            return since
        return max(since, v.max().date() - timedelta(days=2))

    obs_frames, fc_frames = [], []
    for city, c in CITIES.items():
        for path, kind in ((op, "obs"), (fp, "fcst")):
            d0 = start_for(path, city)
            while d0 <= today:
                d1 = min(d0 + timedelta(days=60), today + timedelta(days=1))
                try:
                    if kind == "obs":
                        o = iem_obs(c["iem"], d0, d1)
                        o["city"] = city
                        obs_frames.append(o)
                    else:
                        f = model_forecasts(city, d0, min(d1, today))
                        f["city"] = city
                        fc_frames.append(f)
                except Exception as ex:
                    print(kind, "fail", city, ex, flush=True)
                d0 = d1 + timedelta(days=1)
        print("obs/fcst", city, flush=True)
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
