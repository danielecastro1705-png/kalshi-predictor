"""Data fetchers: Kalshi (markets, candles, order books), IEM station obs, Open-Meteo forecasts, NWS."""
import io
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd

from .common import (CITIES, KALSHI, MODELS, bracket_of, candle_px, fnum, get_json, get_text,
                     lst_day_bounds)


# ---------------- Kalshi ----------------
def _paged(url, params, key="markets", max_pages=200):
    out, cursor = [], None
    for _ in range(max_pages):
        p = dict(params)
        if cursor:
            p["cursor"] = cursor
        j = get_json(url, p) or {}
        out += j.get(key, [])
        cursor = j.get("cursor")
        if not cursor or not j.get(key):
            break
    return out


def settled_markets(series, since):
    """All settled markets for a series closing after `since` (datetime, UTC): live + historical API."""
    ts = int(since.timestamp())
    live = _paged(f"{KALSHI}/markets", {"series_ticker": series, "status": "settled", "limit": 1000,
                                         "min_close_ts": ts})
    hist = _paged(f"{KALSHI}/historical/markets", {"series_ticker": series, "limit": 1000,
                                                   "min_close_ts": ts})
    rows, seen = [], set()
    for src, ms in (("live", live), ("hist", hist)):
        for m in ms:
            t = m.get("ticker")
            if t in seen or m.get("result") not in ("yes", "no"):
                continue
            b = bracket_of(m)
            if b is None:
                continue
            seen.add(t)
            ct = pd.Timestamp(m["close_time"])
            if ct < pd.Timestamp(since):
                continue
            rows.append(dict(ticker=t, event=m["event_ticker"], src=src, lo=b[0], hi=b[1],
                             result=m["result"], value=fnum(m.get("expiration_value")),
                             close_time=m["close_time"], volume=fnum(m.get("volume_fp", m.get("volume")))))
    return pd.DataFrame(rows)


def market_candles(series, ticker, start_ts, end_ts, hist=False):
    if hist:
        url = f"{KALSHI}/historical/markets/{ticker}/candlesticks"
    else:
        url = f"{KALSHI}/series/{series}/markets/{ticker}/candlesticks"
    j = get_json(url, {"start_ts": start_ts, "end_ts": end_ts, "period_interval": 60}) or {}
    rows = []
    for c in j.get("candlesticks", []):
        rows.append(dict(ticker=ticker, ts=int(c["end_period_ts"]), bid=candle_px(c, "yes_bid"),
                         ask=candle_px(c, "yes_ask")))
    return rows


def event_candles(series, event, start_ts, end_ts):
    """All brackets of one event in one call (live API only, i.e. events settled after the archive cutoff)."""
    j = get_json(f"{KALSHI}/series/{series}/events/{event}/candlesticks",
                 {"start_ts": start_ts, "end_ts": end_ts, "period_interval": 60}) or {}
    rows = []
    for t, cs in zip(j.get("market_tickers", []), j.get("market_candlesticks", [])):
        for c in cs or []:
            rows.append(dict(ticker=t, ts=int(c["end_period_ts"]), bid=candle_px(c, "yes_bid"),
                             ask=candle_px(c, "yes_ask")))
    return rows


def open_markets(series):
    j = get_json(f"{KALSHI}/markets", {"series_ticker": series, "status": "open", "limit": 200}) or {}
    return j.get("markets", [])


def market(ticker):
    j = get_json(f"{KALSHI}/markets/{ticker}") or {}
    return j.get("market")


def orderbook(ticker, depth=20):
    """Returns (yes_asks, no_asks) as ascending [(price, size)], from the bid ladders.
    A YES ask at p is someone's NO bid at 1-p (and vice versa)."""
    j = get_json(f"{KALSHI}/markets/{ticker}/orderbook", {"depth": depth}) or {}
    ob = j.get("orderbook_fp") or j.get("orderbook") or {}

    def lv(key_d, key_c):
        lvls = ob.get(key_d)
        if lvls is None and ob.get(key_c) is not None:
            lvls = [[p / 100.0, s] for p, s in ob.get(key_c) or []]
        return [(fnum(p), fnum(s)) for p, s in (lvls or [])]

    yes_bids = lv("yes_dollars", "yes")
    no_bids = lv("no_dollars", "no")
    yes_asks = sorted((round(1 - p, 4), s) for p, s in no_bids)
    no_asks = sorted((round(1 - p, 4), s) for p, s in yes_bids)
    return yes_asks, no_asks


def fill_price(asks, stake):
    """Average price to buy `stake` dollars of contracts walking the ask ladder; (avg, contracts) or None."""
    left, cost, n = stake, 0.0, 0
    for p, s in asks:
        if p <= 0 or p >= 1:
            continue
        can = int(min(s, left // p))
        if can <= 0:
            break
        cost += can * p
        n += can
        left -= can * p
        if left < p:
            break
    if n == 0:
        return None
    return cost / n, n


# ---------------- Station observations (IEM ASOS archive, ~real-time) ----------------
def iem_obs(iem_id, start, end):
    """Routine + special METARs. tmpf has 0.1C precision on hourly obs; max_tmpf_6hr is the
    6-hour max group (synoptic hours). Times UTC."""
    params = [("station", iem_id), ("data", "tmpf"), ("data", "max_tmpf_6hr"), ("tz", "Etc/UTC"),
              ("format", "onlycomma"), ("latlon", "no"), ("missing", "M"), ("report_type", "3"),
              ("report_type", "4"),
              ("year1", start.year), ("month1", start.month), ("day1", start.day),
              ("year2", end.year), ("month2", end.month), ("day2", end.day)]
    txt = get_text("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params)
    df = pd.read_csv(io.StringIO(txt), na_values=["M"])
    if df.empty:
        return pd.DataFrame(columns=["station", "valid", "tmpf", "max6"])
    df = df.rename(columns={"max_tmpf_6hr": "max6"})
    if "max6" not in df:
        df["max6"] = float("nan")
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    return df[["station", "valid", "tmpf", "max6"]]


def nws_obs(icao, hours=6):
    """Latest NWS observations (includes 5-minute obs at many ASOS). Temps in F; whole-C 5-min
    readings carry +/-1F conversion uncertainty, so callers should treat them as a soft bound."""
    start = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    j = get_json(f"https://api.weather.gov/stations/{icao}/observations", {"start": start}) or {}
    rows = []
    for f in j.get("features", []):
        p = f["properties"]
        t = (p.get("temperature") or {}).get("value")
        if t is None:
            continue
        rows.append(dict(valid=pd.Timestamp(p["timestamp"]), tmpf=t * 9 / 5 + 32))
    return pd.DataFrame(rows)


_POINTS = {}


def nws_forecast_high(city, days):
    """NWS hourly gridpoint forecast -> max temp (F) for each LST day in `days`."""
    c = CITIES[city]
    try:
        if city not in _POINTS:
            _POINTS[city] = get_json(f"https://api.weather.gov/points/{c['lat']},{c['lon']}")["properties"][
                "forecastHourly"]
        j = get_json(_POINTS[city]) or {}
        per = j.get("properties", {}).get("periods", [])
        df = pd.DataFrame([dict(t=pd.Timestamp(p["startTime"]).tz_convert("UTC"),
                                f=p["temperature"] if p.get("temperatureUnit") == "F" else p["temperature"] * 9 / 5 + 32)
                           for p in per])
        out = {}
        for d in days:
            a, b = lst_day_bounds(d, c["std_off"])
            s = df[(df.t >= a) & (df.t < b)]
            out[d] = float(s.f.max()) if len(s) >= 6 else None
        return out
    except Exception:
        return {d: None for d in days}


# ---------------- Forecast models (Open-Meteo previous-runs API) ----------------
def model_forecasts(city, start_day, end_day):
    """Hourly 2m temp (F) from each model as it was forecast ~24-48h before each valid hour
    ('previous_day1'). Using the 24h-old run avoids look-ahead in backtests, and the same field is used
    live, so live == backtest. Returns long df: valid (UTC), model, f."""
    c = CITIES[city]
    j = get_json("https://previous-runs-api.open-meteo.com/v1/forecast", {
        "latitude": c["lat"], "longitude": c["lon"], "start_date": str(start_day), "end_date": str(end_day),
        "hourly": "temperature_2m_previous_day1", "models": ",".join(MODELS),
        "temperature_unit": "fahrenheit", "timezone": "GMT"}, timeout=90)
    h = (j or {}).get("hourly") or {}
    t = pd.to_datetime(h.get("time", []), utc=True)
    frames = []
    for m in MODELS:
        v = h.get(f"temperature_2m_previous_day1_{m}")
        if v is None and len(MODELS) == 1:
            v = h.get("temperature_2m_previous_day1")
        if v is None:
            continue
        frames.append(pd.DataFrame({"valid": t, "model": m, "f": pd.to_numeric(pd.Series(v), errors="coerce")}))
    if not frames:
        return pd.DataFrame(columns=["valid", "model", "f"])
    return pd.concat(frames).dropna()


def pmap(fn, items, workers=6):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))
