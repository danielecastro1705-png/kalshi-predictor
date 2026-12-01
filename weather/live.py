"""Live step (run every ~20 min by GitHub Actions). PAPER ONLY - never places orders.

python -m weather.live --data wdata
- computes bracket probabilities for today's markets from forecasts + today's obs
- reads live order books, logs a paper bet when edge after fees beats the margin (once per market & side)
- settles finished paper bets, keeps an hourly calibration log, writes live/latest.json for the dashboard
"""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import model as M
from .common import (CITIES, DEFAULT_MARGIN, FIRST_HOUR, KALSHI, LAST_HOUR, STAKE, bet_pnl, bracket_of,
                     contracts_for, edge_after_fee, event_ticker, fee, get_json, lst_day_bounds, lst_now)
from .data import fill_price, iem_obs, model_forecasts, nws_forecast_high, nws_obs, open_markets, orderbook

BET_COLS = ["logged_utc", "city", "date", "h", "ticker", "lo", "hi", "side", "p_model", "price", "contracts",
            "fee", "edge", "obs_max", "status", "result", "won", "pnl"]
CAL_COLS = ["date", "city", "h", "ticker", "lo", "hi", "p", "bid", "ask", "y"]


def _read(path, cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in cols:
            if c not in df:
                df[c] = np.nan
        return df[cols]
    return pd.DataFrame(columns=cols)


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def event_results(ev):
    j = get_json(f"{KALSHI}/markets", {"event_ticker": ev, "limit": 50}) or {}
    return {m["ticker"]: m.get("result") for m in j.get("markets", []) if m.get("result") in ("yes", "no")}


def city_view(city, params, now):
    c = CITIES[city]
    lnow = lst_now(c["std_off"], now)
    day = lnow.date()
    a, b = lst_day_bounds(day, c["std_off"])
    a = pd.Timestamp(a)
    h_now = (now - a.to_pydatetime()).total_seconds() / 3600
    out = dict(city=city, name=c["name"], date=str(day), lst=lnow.strftime("%H:%M"), h=round(h_now, 2))
    # observations
    obs = iem_obs(c["iem"], (a - pd.Timedelta(hours=2)).date(), (now + timedelta(days=1)).date())
    obs = obs[obs.valid <= pd.Timestamp(now)]
    try:
        n5 = nws_obs(c["icao"], hours=min(24, h_now + 1))
        n5 = n5[n5.valid > a]
    except Exception:
        n5 = pd.DataFrame(columns=["valid", "tmpf"])
    fc = model_forecasts(city, day - timedelta(days=1), day + timedelta(days=1))
    fm, fs = M.fc_mean(fc)
    rows = M.day_features(a, obs, fm, fs, hours=[h_now])
    if not rows:
        out["error"] = "no forecast/obs"
        return out, None
    f = rows[0]
    Mx = f["M"]
    if len(n5):  # 5-min obs are whole-degree C -> use as a soft lower bound (minus 1F)
        m5 = float(np.round(n5.tmpf.max())) - 1
        Mx = m5 if np.isnan(Mx) else max(Mx, m5)
    per_model = {m: round(float(g[(g.valid >= a) & (g.valid < a + pd.Timedelta(days=1))].f.max()), 1)
                 for m, g in fc.groupby("model")}
    nws = nws_forecast_high(city, [day, day + timedelta(days=1)])
    out.update(obs_max=None if np.isnan(Mx) else round(Mx, 1), temp_now=None if np.isnan(f["T"]) else round(f["T"], 1),
               fc_day_max=round(f["Fday"], 1), fc_rest_max=None if np.isnan(f["Rf"]) else round(f["Rf"], 1),
               fc_err_now=round(f["e"], 1), models=per_model, nws_high=nws.get(day),
               nws_high_tomorrow=nws.get(day + timedelta(days=1)))
    dist = M.temp_dist(params, city, int(round(h_now)), Mx, f["e"], f["Rf"]) if params else {}
    out["dist"] = {int(k): round(v, 4) for k, v in sorted(dist.items()) if v >= 0.002}
    # tomorrow: forecast-only view (info, no bets)
    tm = fm[(fm.index >= a + pd.Timedelta(days=1)) & (fm.index < a + pd.Timedelta(days=2))]
    if params and len(tm) >= 18:
        dt = M.temp_dist(params, city, M.HOURS[0], np.nan, 0.0, float(tm.max()))
        out["tomorrow"] = dict(date=str(day + timedelta(days=1)), fc_max=round(float(tm.max()), 1),
                               dist={int(k): round(v, 4) for k, v in sorted(dt.items()) if v >= 0.002})
    return out, dist


def run(data_dir):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    ld = os.path.join(data_dir, "live")
    os.makedirs(ld, exist_ok=True)
    pp = os.path.join(data_dir, "model", "params.json")
    params = M.load(pp) if os.path.exists(pp) else None
    margin = (params or {}).get("margin", DEFAULT_MARGIN)
    bets = _read(os.path.join(ld, "bets.csv"), BET_COLS)
    cal = _read(os.path.join(ld, "calib.csv"), CAL_COLS)
    latest = dict(updated_utc=now.isoformat(), margin=margin, stake=STAKE,
                  model_fit_days=(params or {}).get("fit_days"), cities=[], errors=[])
    done = set(zip(bets.ticker, bets.side))
    new_bets, new_cal = [], []
    for city, c in CITIES.items():
        try:
            view, dist = city_view(city, params, now)
        except Exception as ex:
            latest["errors"].append(f"{city}: {ex!r}"[:300])
            continue
        ev = event_ticker(c["series"], datetime.fromisoformat(view["date"]))
        view["event"] = ev
        mkts = []
        try:
            ms = [m for m in open_markets(c["series"]) if m.get("event_ticker") == ev]
        except Exception as ex:
            ms = []
            latest["errors"].append(f"{city} markets: {ex!r}"[:300])
        h = view["h"]
        for m in ms:
            br = bracket_of(m)
            if br is None:
                continue
            lo, hi = br
            p = M.bracket_prob(dist, lo, hi) if dist else None
            try:
                ya, na = orderbook(m["ticker"])
            except Exception:
                ya, na = [], []
            yf, nf = fill_price(ya, STAKE), fill_price(na, STAKE)
            best_bid = (1 - na[0][0]) if na else None
            row = dict(ticker=m["ticker"], label=m.get("yes_sub_title") or m["ticker"], lo=lo, hi=hi,
                       p=None if p is None else round(p, 4),
                       yes_ask=ya[0][0] if ya else None, yes_bid=best_bid,
                       yes_fill=round(yf[0], 4) if yf else None, no_fill=round(nf[0], 4) if nf else None,
                       volume=m.get("volume_fp"))
            if p is not None:
                for side, pw, fl in (("YES", p, yf), ("NO", 1 - p, nf)):
                    if not fl:
                        continue
                    price = fl[0]
                    ed = edge_after_fee(pw, price, STAKE)
                    row[f"edge_{side.lower()}"] = round(ed, 4)
                    ok = (FIRST_HOUR <= h <= LAST_HOUR + 0.99 and 0.02 <= price <= 0.97 and ed > margin
                          and (m["ticker"], side) not in done)
                    if ok:
                        cn = contracts_for(price, STAKE)
                        new_bets.append(dict(logged_utc=now.isoformat(), city=city, date=view["date"], h=round(h, 2),
                                             ticker=m["ticker"], lo=lo, hi=hi, side=side, p_model=round(pw, 4),
                                             price=round(price, 4), contracts=cn, fee=fee(price, cn),
                                             edge=round(ed, 4), obs_max=view.get("obs_max"), status="open"))
                        done.add((m["ticker"], side))
                        row["bet"] = side
                # hourly calibration log (first run in each LST hour)
                hk = int(h)
                if not ((cal.ticker == m["ticker"]) & (cal.h == hk)).any() and \
                        not any(r["ticker"] == m["ticker"] and r["h"] == hk for r in new_cal):
                    new_cal.append(dict(date=view["date"], city=city, h=hk, ticker=m["ticker"], lo=lo, hi=hi,
                                        p=round(p, 4), bid=best_bid, ask=ya[0][0] if ya else None, y=np.nan))
            mkts.append(row)
        view["markets"] = sorted(mkts, key=lambda r: (r["lo"] if r["lo"] is not None else -999))
        latest["cities"].append(view)

    if new_bets:
        bets = pd.concat([bets, pd.DataFrame(new_bets)], ignore_index=True)
    if new_cal:
        cal = pd.concat([cal, pd.DataFrame(new_cal)], ignore_index=True)

    # settle finished days
    today = {c: lst_now(CITIES[c]["std_off"], now).date().isoformat() for c in CITIES}
    pend_ev = set()
    for df in (bets[bets.status == "open"], cal[cal.y.isna()]):
        for r in df.itertuples():
            if r.date < today[r.city]:
                pend_ev.add(r.ticker.rsplit("-", 1)[0])
    results = {}
    for ev in pend_ev:
        try:
            results.update(event_results(ev))
        except Exception:
            pass
    for i, r in bets[bets.status == "open"].iterrows():
        res = results.get(r.ticker)
        if res:
            won = (res == "yes") if r.side == "YES" else (res == "no")
            pnl, _ = bet_pnl(float(r.price), won, STAKE)
            bets.loc[i, ["status", "result", "won", "pnl"]] = ["settled", res, int(won), round(pnl, 4)]
    for i, r in cal[cal.y.isna()].iterrows():
        res = results.get(r.ticker)
        if res:
            cal.loc[i, "y"] = 1 if res == "yes" else 0
    cutoff = (now - timedelta(days=150)).date().isoformat()
    cal = cal[cal.date >= cutoff]

    bets.to_csv(os.path.join(ld, "bets.csv"), index=False)
    cal.to_csv(os.path.join(ld, "calib.csv"), index=False)
    with open(os.path.join(ld, "latest.json"), "w") as f:
        json.dump(_clean(latest), f, indent=1)
    print(f"{now} cities={len(latest['cities'])} new_bets={len(new_bets)} settled_events={len(results) > 0} "
          f"errors={latest['errors']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="wdata")
    run(ap.parse_args().data)
