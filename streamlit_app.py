"""
Kalshi 15-Minute Predictor V7
=============================

What is new compared with V1-V6
- Trains and tests on REAL Kalshi results (the official 60-second BRTI average and YES/NO outcome
  for every past contract) instead of Coinbase stand-ins.
- Asks the question that matters for trading: does the model beat KALSHI'S OWN PRICE,
  after fees? It does not ask whether it beats a coin flip.
- Settlement-aware math: models the 60-second average used at settlement, including inside the
  final minute.
- Corrects the gap between Coinbase and Kalshi's index (BRTI) using recent settlements.
- Blended model: learns from history how much to weight the statistical model, the Kalshi price
  and momentum, so the result is independent but still uses Kalshi.
- Logs every snapshot and fills in the real result automatically, so live accuracy is tracked
  honestly.
- Paper trading with Kalshi's real taker fee formula. It never places real orders.

Run:  streamlit run kalshi_v7.py
"""

import json
import math
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
COINBASE = "https://api.exchange.coinbase.com"
ASSETS = {
    "BTC": {"series": "KXBTC15M", "product": "BTC-USD", "kraken": "XBTUSD", "bitstamp": "btcusd",
            "gemini": "btcusd", "kfut": "PF_XBTUSD", "deribit": "BTC"},
    "ETH": {"series": "KXETH15M", "product": "ETH-USD", "kraken": "ETHUSD", "bitstamp": "ethusd",
            "gemini": "ethusd", "kfut": "PF_ETHUSD", "deribit": "ETH"},
}
# One coin per app, so BTC and ETH never share memory, data or backups. The ETH app's entry file
# (eth_app.py) sets APP_ASSET=ETH; everything else defaults to BTC.
APP_ASSET = os.environ.get("APP_ASSET", "BTC").upper()
if APP_ASSET not in ASSETS:
    APP_ASSET = "BTC"
KRAKEN = "https://api.kraken.com/0/public"
BITSTAMP = "https://www.bitstamp.net/api/v2"
# Streamlit re-executes this file on every rerun; keep shared objects in one persistent place.
import sys as _sys
import types as _types
_SHARED = _sys.modules.setdefault("_kalshi_v7_shared", _types.SimpleNamespace(status={}, pollers={}))
STATUS = _SHARED.status   # data source -> (ok, message, time)
HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "v7_data.db")
WINDOW = 900          # seconds per contract
AVG = 60              # settlement averaging window, seconds
TAKER_RATE = 0.07     # Kalshi general taker fee: ceil(0.07 * C * P * (1-P)) to the cent
VOL_HALFLIFE = 30     # minutes, EWMA volatility
BASIS_HALFLIFE = 4    # contracts, EWMA of BRTI-minus-Coinbase gap
TRAIN_DAYS = 60       # history used by automatic training (more windows = tighter confidence thresholds)
KIND_NAMES = {"kalshi": "Kalshi's own price (it scored most accurate)",
              "blend": "Blend (stat model + Kalshi price + momentum)",
              "logit_all": "All features (logistic regression)",
              "gbm": "All features (gradient boosting)",
              "logit_candle": "All features + candle patterns",
              "late_blend": "Minute 7–10 specialist (blend)",
              "late_logit": "Minute 7–10 specialist (all features + candles)"}
PIPE_KINDS = ("logit_all", "gbm", "logit_candle", "late_logit")
RETRAIN_HOURS = 24
CONF_TARGETS = (0.80, 0.85, 0.90)   # "only call when at least this likely to be right"    # retrain automatically once the model is this old

# Force IPv4: some cloud hosts have no IPv6 route, which makes every request wait out its timeout.
try:
    import socket as _socket
    import urllib3.util.connection as _u3c
    _u3c.allowed_gai_family = lambda: _socket.AF_INET
except Exception:  # noqa: BLE001
    pass

_session = requests.Session()
_session.headers["User-Agent"] = "kalshi-v7-research"


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def get_json(url, params=None, tries=5, timeout=12):
    last = None
    host = url.split("/")[2]
    for i in range(tries):
        t0 = time.time()
        try:
            STATUS["_last request"] = (True, f"{host} (try {i + 1})", time.strftime("%H:%M:%S", time.gmtime()))
            r = _session.get(url, params=params, timeout=(4, timeout))
            print(f"[v7] {host} {r.status_code} {time.time() - t0:.1f}s", flush=True)
            if r.status_code == 429:
                time.sleep(2.5 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            print(f"[v7] {host} FAILED after {time.time() - t0:.1f}s: {e}", flush=True)
            last = e
            time.sleep(1.0 * (i + 1))
    raise RuntimeError(f"Request failed: {url} ({last})")


def fnum(x, default=np.nan):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def to_ts(s):
    return int(pd.Timestamp(s).tz_convert("UTC").timestamp()) if pd.Timestamp(s).tzinfo \
        else int(pd.Timestamp(s, tz="UTC").timestamp())


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def fee_per_contract(price, contracts=10):
    """Kalshi taker fee per contract for an order of `contracts` at `price` dollars."""
    if not (0 < price < 1):
        return 0.0
    total = math.ceil(TAKER_RATE * contracts * price * (1 - price) * 100 - 1e-9) / 100
    return total / contracts


# ----------------------------------------------------------------------------------------------
# Core probability model
# ----------------------------------------------------------------------------------------------
def settle_prob(S, K, tau, sigma_min, k=1.0, obs_avg=None):
    """
    Probability that the 60-second settlement average is >= K (a tie resolves YES).
    S         : current price on the index scale (Coinbase + basis correction)
    tau       : seconds until close
    sigma_min : per-minute log-return volatility
    k         : volatility multiplier, fitted in the backtest
    obs_avg   : average of prices already observed inside the final minute (live only)
    """
    s = k * sigma_min / math.sqrt(60.0)               # per-second log vol
    if tau > AVG:
        mean = S
        var = s * s * ((tau - AVG) + AVG / 3.0)
    else:
        m = max(float(tau), 0.0)
        base = obs_avg if obs_avg is not None else S
        mean = (AVG - m) / AVG * base + m / AVG * S
        var = s * s * m ** 3 / (3.0 * AVG * AVG)
    sd = S * math.sqrt(max(var, 0.0))
    if sd < 1e-9:
        return 1.0 if mean >= K else 0.0
    return float(norm.sf((K - mean) / sd))


def settle_prob_vec(S, K, tau, sigma_min, k=1.0):
    """Vectorised version for tau > 60 s (used in the backtest)."""
    s = k * np.asarray(sigma_min) / math.sqrt(60.0)
    var = s * s * ((np.asarray(tau) - AVG) + AVG / 3.0)
    sd = np.asarray(S) * np.sqrt(np.maximum(var, 1e-18))
    return norm.sf((np.asarray(K) - np.asarray(S)) / sd)


def blend_prob(model, p_stat, p_mkt, zmom):
    """Blend learned in the backtest. Falls back to the statistical model if there is none."""
    if not model or p_mkt is None or not np.isfinite(p_mkt):
        return None
    c = model["coef"]
    x = c[0] * logit(p_stat) + c[1] * logit(p_mkt) + c[2] * zmom + model["intercept"]
    return float(sigmoid(x))


# ----------------------------------------------------------------------------------------------
# Data: Coinbase and Kalshi
# ----------------------------------------------------------------------------------------------
def note(source, ok, msg=""):
    STATUS[source] = (ok, str(msg)[:160], time.strftime("%H:%M:%S", time.gmtime()))


def _bitstamp_candles(pair, start_ts, end_ts, progress=None):
    start_ts, end_ts = int(start_ts), int(end_ts)
    frames, t = [], start_ts
    total = max(1, end_ts - start_ts)
    while t < end_ts:
        j = get_json(f"{BITSTAMP}/ohlc/{pair}/", {"step": 60, "limit": 1000, "start": t}, tries=3, timeout=8)
        rows = j.get("data", {}).get("ohlc", [])
        if not rows:
            break
        df = pd.DataFrame(rows)
        frames.append(df)
        last = int(df["timestamp"].astype(int).max())
        if last + 60 <= t:
            break
        t = last + 60
        if progress:
            progress(min(1.0, (t - start_ts) / total))
        time.sleep(0.15)
    if not frames:
        raise RuntimeError("Bitstamp returned no candles")
    df = pd.concat(frames).drop_duplicates("timestamp")
    df["end"] = df["timestamp"].astype(int) + 60
    df = df[(df["end"] > start_ts) & (df["end"] <= end_ts + 60)]
    return df.set_index("end").sort_index()[["open", "high", "low", "close", "volume"]].astype(float)


def price_candles(asset, start_ts, end_ts, progress=None):
    """1-minute candles from Coinbase, falling back to Bitstamp."""
    a = ASSETS[asset]
    try:
        c = coinbase_candles(a["product"], start_ts, end_ts, progress)
        if len(c) < 10:
            raise RuntimeError("too few candles")
        note("Coinbase candles", True)
        return c
    except Exception as e:  # noqa: BLE001
        note("Coinbase candles", False, e)
    c = _bitstamp_candles(a["bitstamp"], start_ts, end_ts, progress)
    note("Bitstamp candles", True)
    return c


def spot_price(asset):
    """Latest price: Coinbase, then Kraken, then Bitstamp."""
    a = ASSETS[asset]
    try:
        p = fnum(get_json(f"{COINBASE}/products/{a['product']}/ticker", tries=1, timeout=4)["price"])
        note("Coinbase price", True)
        return p, "Coinbase"
    except Exception as e:  # noqa: BLE001
        note("Coinbase price", False, e)
    try:
        j = get_json(f"{KRAKEN}/Ticker", {"pair": a["kraken"]}, tries=1, timeout=4)
        p = fnum(next(iter(j["result"].values()))["c"][0])
        note("Kraken price", True)
        return p, "Kraken"
    except Exception as e:  # noqa: BLE001
        note("Kraken price", False, e)
    p = fnum(get_json(f"{BITSTAMP}/ticker/{a['bitstamp']}/", tries=1, timeout=4)["last"])
    note("Bitstamp price", True)
    return p, "Bitstamp"


def coinbase_candles(product, start_ts, end_ts, progress=None):
    """1-minute candles indexed by candle END time (unix seconds). Columns: open high low close."""
    start_ts, end_ts = int(start_ts), int(end_ts)
    frames, step, t = [], 300 * 60, start_ts
    n_chunks = max(1, math.ceil((end_ts - start_ts) / step))
    i = 0
    while t < end_ts:
        e = min(t + step, int(end_ts))
        data = get_json(f"{COINBASE}/products/{product}/candles", {
            "granularity": 60,
            "start": datetime.fromtimestamp(t, timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(e, timezone.utc).isoformat(),
        }, tries=2, timeout=6)
        if data:
            frames.append(pd.DataFrame(data, columns=["time", "low", "high", "open", "close", "volume"]))
        t = e
        i += 1
        if progress:
            progress(i / n_chunks)
        time.sleep(0.12)
    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    df = pd.concat(frames).drop_duplicates("time").sort_values("time")
    df["end"] = df["time"].astype(int) + 60
    return df.set_index("end")[["open", "high", "low", "close", "volume"]].astype(float)


DERIBIT = "https://www.deribit.com/api/v2/public"


def deribit_perp_candles(start_ts, end_ts, cur="BTC"):
    """BTC perpetual futures 1-minute candles from Deribit (index = candle end time)."""
    start_ts, end_ts = int(start_ts), int(end_ts)
    frames, t, step = [], start_ts, 12 * 3600
    while t < end_ts:
        e = min(t + step, end_ts)
        j = get_json(f"{DERIBIT}/get_tradingview_chart_data", {
            "instrument_name": f"{cur}-PERPETUAL", "resolution": "1",
            "start_timestamp": t * 1000, "end_timestamp": e * 1000}, tries=3, timeout=10).get("result", {})
        if j.get("ticks"):
            frames.append(pd.DataFrame({"end": (np.asarray(j["ticks"]) // 1000 + 60).astype(int),
                                        "close": j["close"], "volume": j.get("volume", [0] * len(j["ticks"]))}))
        t = e
        time.sleep(0.1)
    if not frames:
        raise RuntimeError("Deribit returned no futures candles")
    return pd.concat(frames).drop_duplicates("end").set_index("end").sort_index().astype(float)


KRAKEN_FUT = "https://futures.kraken.com/api/charts/v1"


def kraken_futures_candles(start_ts, end_ts, symbol="PF_XBTUSD"):
    """BTC perpetual futures (Kraken Futures PF_XBTUSD) 1-minute trade candles, index = candle end time."""
    start_ts, end_ts = int(start_ts), int(end_ts)
    rows, t, step = [], start_ts, 12 * 3600
    while t < end_ts:
        e = min(t + step, end_ts)
        j = get_json(f"{KRAKEN_FUT}/trade/{symbol}/1m", {"from": t, "to": e}, tries=2, timeout=10)
        for c in j.get("candles", []):
            ts = int(c["time"])
            ts = ts // 1000 if ts > 10**12 else ts
            rows.append((ts + 60, fnum(c.get("close")), fnum(c.get("volume"), 0.0)))
        t = e
        time.sleep(0.1)
    if not rows:
        raise RuntimeError("Kraken Futures returned no candles")
    return (pd.DataFrame(rows, columns=["end", "close", "volume"]).drop_duplicates("end")
            .set_index("end").sort_index().astype(float))


def deribit_dvol(start_ts, end_ts, cur="BTC"):
    """DVOL: Deribit's 30-day implied volatility index for BTC (annualized %), 1-minute closes."""
    start_ts, end_ts = int(start_ts), int(end_ts)
    rows, t, step = [], start_ts, 900 * 60
    while t < end_ts:
        e = min(t + step, end_ts)
        j = get_json(f"{DERIBIT}/get_volatility_index_data", {
            "currency": cur, "resolution": "60", "start_timestamp": t * 1000,
            "end_timestamp": e * 1000}, tries=3, timeout=10).get("result", {})
        rows += j.get("data", [])
        t = e
        time.sleep(0.1)
    if not rows:
        raise RuntimeError("Deribit returned no DVOL data")
    s = pd.Series({int(r[0]) // 1000 + 60: float(r[4]) for r in rows}).sort_index()
    return s


def extra_sources(asset, start_ts, end_ts):
    """Extra real-time context: BTC futures (Deribit), implied volatility (DVOL), second exchange
    (Bitstamp). Any source that fails is skipped and its features become 0."""
    out = {}
    blocked = _SHARED.__dict__.setdefault("blocked", {})     # source -> retry-after time (403s etc.)
    labels = {"kfut": "Kraken Futures", "perp": "Deribit futures", "dvol": "Deribit DVOL",
              "bstamp": "Bitstamp candles"}
    A = ASSETS[asset]
    for name, fn in (("kfut", lambda: kraken_futures_candles(start_ts, end_ts, A["kfut"])),
                     ("perp", lambda: deribit_perp_candles(start_ts, end_ts, A["deribit"])),
                     ("dvol", lambda: deribit_dvol(start_ts, end_ts, A["deribit"])),
                     ("bstamp", lambda: _bitstamp_candles(ASSETS[asset]["bitstamp"], start_ts, end_ts))):
        if name == "perp" and "kfut" in out:
            continue                                  # one futures source is enough
        if time.time() < blocked.get(name, 0):
            continue
        try:
            out[name] = fn()
            note(labels[name], True, f"{len(out[name])} minutes")
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if "403" in msg or "451" in msg or "Forbidden" in msg:
                blocked[name] = time.time() + 6 * 3600   # blocked for this server: stop retrying for 6h
                msg = "blocked for this server (skipping for 6h): " + msg
            note(labels[name], False, msg)
    if "kfut" in out:
        out["perp"] = out.pop("kfut")
    return out


def extra_feats(candles, extras):
    """Per-minute features from the extra sources, aligned to the Coinbase candle index."""
    idx = candles.index
    c = candles["close"]
    r = np.log(c).diff()
    sig = r.ewm(halflife=VOL_HALFLIFE, min_periods=20).std().clip(lower=1e-5)
    out = pd.DataFrame(index=idx)
    zero = pd.Series(0.0, index=idx)
    perp = extras.get("perp")
    if perp is not None and len(perp):
        pc = perp["close"].reindex(idx).ffill(limit=3)
        prem = np.log(pc / c) / sig
        out["pprem"] = (prem - prem.rolling(60, min_periods=10).mean()).clip(-5, 5)   # futures premium shift
        out["pmom1"] = (np.log(pc).diff() / sig - r / sig).clip(-5, 5)               # futures leading spot
        out["pmom3"] = ((np.log(pc / pc.shift(3)) - np.log(c / c.shift(3))) / (sig * math.sqrt(3))).clip(-5, 5)
    bs = extras.get("bstamp")
    if bs is not None and len(bs):
        bc = bs["close"].reindex(idx).ffill(limit=3)
        x = np.log(bc / c) / sig
        out["xex"] = (x - x.rolling(60, min_periods=10).mean()).clip(-5, 5)          # cross-exchange gap
    dv = extras.get("dvol")
    if dv is not None and len(dv):
        iv = (dv.reindex(idx).ffill(limit=10) / 100) / math.sqrt(525600)              # per-minute implied vol
        out["iv_sigma"] = iv
        out["ivr"] = np.log(iv / sig).clip(-2, 2)
    for col in ("pprem", "pmom1", "pmom3", "xex", "ivr"):
        out[col] = out[col].fillna(0.0) if col in out else zero
    if "iv_sigma" not in out:
        out["iv_sigma"] = np.nan
    return out


def kalshi_book(ticker):
    """Order book summary: best YES/NO bids + size, contracts bid within 5c of the best, imbalance."""
    j = get_json(f"{KALSHI}/markets/{ticker}/orderbook", {"depth": 20}, tries=1, timeout=5)
    ob = j.get("orderbook_fp") or j.get("orderbook") or {}

    def levels(side):
        raw = ob.get(f"{side}_dollars")
        if raw is None:                                   # older format: [[cents, qty], ...]
            raw = [(fnum(p) / 100, q) for p, q in (ob.get(side) or [])]
        lv = sorted(((fnum(p), fnum(q, 0.0)) for p, q in raw or []), reverse=True)
        return [(p, q) for p, q in lv if np.isfinite(p)]
    y, n = levels("yes"), levels("no")
    yb, yq = (y[0] if y else (np.nan, 0.0))
    nb, nq = (n[0] if n else (np.nan, 0.0))
    yd5 = sum(q for p, q in y if p >= yb - 0.05) if y else 0.0
    nd5 = sum(q for p, q in n if p >= nb - 0.05) if n else 0.0
    imb = (yd5 - nd5) / (yd5 + nd5) if yd5 + nd5 > 0 else 0.0
    return yb, yq, nb, nq, yd5, nd5, imb


def kalshi_settled(series, days):
    """All settled contracts that closed in the last `days` days."""
    min_close = int(time.time() - days * 86400)
    out, cursor = [], None
    for _ in range(200):
        params = {"series_ticker": series, "status": "settled", "limit": 1000, "min_close_ts": min_close}
        if cursor:
            params["cursor"] = cursor
        try:
            j = get_json(f"{KALSHI}/markets", params)
        except RuntimeError:
            params.pop("min_close_ts", None)       # fallback if the filter is rejected
            j = get_json(f"{KALSHI}/markets", params)
        mk = j.get("markets", [])
        out += mk
        cursor = j.get("cursor")
        if not cursor or not mk:
            break
        if mk and to_ts(mk[-1]["close_time"]) < min_close:
            break
    rows = []
    for m in out:
        res = (m.get("result") or "").lower()
        strike = fnum(m.get("floor_strike"))
        if res not in ("yes", "no") or not np.isfinite(strike):
            continue
        close = to_ts(m["close_time"])
        if close < min_close:
            continue
        rows.append({
            "ticker": m["ticker"], "open": to_ts(m["open_time"]), "close": close,
            "strike": strike, "exp_value": fnum(m.get("expiration_value")),
            "y": 1 if res == "yes" else 0,
        })
    return pd.DataFrame(rows).drop_duplicates("ticker").sort_values("close").reset_index(drop=True)


def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS kcandles (ticker TEXT, end_ts INTEGER, bid REAL, ask REAL,
            PRIMARY KEY (ticker, end_ts));
        CREATE TABLE IF NOT EXISTS kfetched (ticker TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS books (ts INTEGER, ticker TEXT, yb REAL, yq REAL, nb REAL, nq REAL,
            yd5 REAL, nd5 REAL, imb REAL);
        CREATE TABLE IF NOT EXISTS snapshots (ts INTEGER, asset TEXT, ticker TEXT, tau REAL,
            price REAL, strike REAL, sigma REAL, p_stat REAL, p_mkt REAL, p_blend REAL,
            yes_bid REAL, yes_ask REAL);
        CREATE TABLE IF NOT EXISTS openings (ticker TEXT PRIMARY KEY, asset TEXT, ts INTEGER,
            p_stat REAL, p_mkt REAL, p_blend REAL);
        CREATE TABLE IF NOT EXISTS paper (ticker TEXT PRIMARY KEY, asset TEXT, ts INTEGER,
            side TEXT, price REAL, fee REAL, prob REAL, edge REAL);
        CREATE TABLE IF NOT EXISTS results (ticker TEXT PRIMARY KEY, y INTEGER);
        CREATE TABLE IF NOT EXISTS finals (ticker TEXT PRIMARY KEY, asset TEXT, ts INTEGER, minute INTEGER,
            p REAL);
        CREATE TABLE IF NOT EXISTS finals2 (ticker TEXT PRIMARY KEY, asset TEXT, ts INTEGER, minute INTEGER,
            p REAL, called INTEGER, thr REAL);
        CREATE INDEX IF NOT EXISTS books_tt ON books (ticker, ts);
        CREATE TABLE IF NOT EXISTS xprices (ts INTEGER, asset TEXT, cb REAL, kr REAL, bs REAL, gm REAL,
            med REAL);
        CREATE TABLE IF NOT EXISTS practice (ticker TEXT, asset TEXT, minute INTEGER, ts INTEGER, p REAL,
            PRIMARY KEY (ticker, minute));
    """)
    return con


def _fetch_one_candles(row):
    j = get_json(f"{KALSHI}/series/{row['series']}/markets/{row['ticker']}/candlesticks", {
        "start_ts": row["open"] - 60, "end_ts": row["close"], "period_interval": 1})
    recs = []
    for c in j.get("candlesticks", []):
        bid = fnum((c.get("yes_bid") or {}).get("close_dollars"))
        ask = fnum((c.get("yes_ask") or {}).get("close_dollars"))
        recs.append((row["ticker"], int(c["end_period_ts"]), bid, ask))
    return row["ticker"], recs


def kalshi_candles(series, markets, progress=None):
    """Minute-by-minute Kalshi YES bid/ask for every contract (cached in v7_data.db)."""
    con = db()
    done = {r[0] for r in con.execute("SELECT ticker FROM kfetched")}
    todo = [{"series": series, **r} for r in markets[["ticker", "open", "close"]].to_dict("records")
            if r["ticker"] not in done]
    n = len(todo)
    with ThreadPoolExecutor(max_workers=3) as ex:
        for i, (tk, recs) in enumerate(ex.map(_fetch_one_candles, todo)):
            con.executemany("INSERT OR REPLACE INTO kcandles VALUES (?,?,?,?)", recs)
            con.execute("INSERT OR REPLACE INTO kfetched VALUES (?)", (tk,))
            if i % 25 == 0:
                con.commit()
                if progress:
                    progress((i + 1) / max(n, 1))
    con.commit()
    tickers = tuple(markets["ticker"])
    q = "SELECT ticker, end_ts, bid, ask FROM kcandles WHERE ticker IN (%s)" % ",".join("?" * len(tickers))
    df = pd.read_sql_query(q, con, params=tickers)
    con.close()
    return df


# ----------------------------------------------------------------------------------------------
# Feature building (shared by backtest and live)
# ----------------------------------------------------------------------------------------------
def vol_series(candles):
    r = np.log(candles["close"]).diff()
    return r.ewm(halflife=VOL_HALFLIFE, min_periods=20).std().clip(lower=1e-5)


def basis_offsets(markets, candles):
    """Gap between Kalshi's settlement average and Coinbase over the same final minute."""
    ohlc4 = candles[["open", "high", "low", "close"]].mean(axis=1)
    proxy = markets["close"].map(ohlc4)
    off = (markets["exp_value"] - proxy).where(markets["exp_value"].notna())
    return off


FEATURE_NAMES = ["stat model (logit)", "Kalshi price (logit)", "1-min momentum", "5-min momentum",
                 "15-min momentum", "Kalshi price change 1m", "Kalshi price change 3m", "volume surge",
                 "volatility regime", "minute of window", "hour (sin)", "hour (cos)",
                 "implied-vol model (logit)", "futures premium shift", "futures lead 1m", "futures lead 3m",
                 "cross-exchange gap", "implied vs realized vol"]


def candle_feats(candles):
    """Per-minute market features from 1-minute candles (index = candle end time)."""
    c = candles["close"]
    r = np.log(c).diff()
    sig = r.ewm(halflife=VOL_HALFLIFE, min_periods=20).std().clip(lower=1e-5)
    rv15 = r.rolling(15, min_periods=8).std()
    v = candles["volume"] if "volume" in candles else pd.Series(0.0, index=c.index)
    v5 = v.rolling(5, min_periods=3).sum()
    vbase = v.rolling(120, min_periods=30).mean() * 5
    return pd.DataFrame({
        "sigma": sig,
        "zmom1": r / sig,
        "zmom5": np.log(c / c.shift(5)) / (sig * math.sqrt(5)),
        "zmom15": np.log(c / c.shift(15)) / (sig * math.sqrt(15)),
        "lvolr": np.log((v5 + 1e-9) / (vbase + 1e-9)).clip(-3, 3),
        "lvreg": np.log(rv15 / sig).clip(-2, 2),
        **candle_patterns(candles, sig),
    })


CANDLE_COLS = ["body", "uwick", "lwick", "streak", "pos15", "rng5"]
LATE = (7, 10)          # the "specialist" models are trained for (and used in) minutes 7-10


def candle_patterns(candles, sig):
    """Candle-shape features: body, wicks, up/down streak, where price sits in its 15-min range."""
    o = candles["open"] if "open" in candles else candles["close"]
    h = candles["high"] if "high" in candles else candles["close"]
    l = candles["low"] if "low" in candles else candles["close"]
    c = candles["close"]
    scale = (sig * c).replace(0, np.nan)
    up = np.sign(c.diff()).fillna(0)
    streak = up.groupby((up != up.shift()).cumsum()).cumsum().clip(-6, 6)
    hi15, lo15 = h.rolling(15, min_periods=5).max(), l.rolling(15, min_periods=5).min()
    return {
        "body": ((c - o) / scale).clip(-5, 5),
        "uwick": ((h - np.maximum(o, c)) / scale).clip(0, 5),
        "lwick": ((np.minimum(o, c) - l) / scale).clip(0, 5),
        "streak": streak,
        "pos15": ((c - lo15) / (hi15 - lo15).replace(0, np.nan) - 0.5).clip(-0.5, 0.5),
        "rng5": ((h.rolling(5, min_periods=3).max() - l.rolling(5, min_periods=3).min()) / (scale * math.sqrt(5))).clip(0, 10),
    }


def feat_matrix(df, candles=False):
    f = lambda col, d=0.0: pd.to_numeric(df[col], errors="coerce").fillna(d).to_numpy() if col in df else np.full(len(df), d)
    hour = f("hour")
    return np.column_stack([
        logit(f("p_stat", 0.5)), logit(f("mid", 0.5)), f("zmom1"), f("zmom5"), f("zmom15"),
        f("dmid1"), f("dmid3"), f("lvolr"), f("lvreg"), f("minute", 7) / 15,
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        logit(f("p_iv", 0.5)) if "p_iv" in df else logit(f("p_stat", 0.5)),
        f("pprem"), f("pmom1"), f("pmom3"), f("xex"), f("ivr"),
        *([f(cn) for cn in CANDLE_COLS] if candles else [])])


def build_dataset(markets, candles, kc, extras=None):
    """One row per contract per minute (minutes 1..14). Uses only information available then."""
    markets = markets.copy().sort_values("close").reset_index(drop=True)
    markets["offset"] = basis_offsets(markets, candles)
    # offset known when this window opens = EWMA of previous windows' offsets
    markets["offset_prev"] = markets["offset"].ewm(halflife=BASIS_HALFLIFE).mean().shift(1).fillna(0.0)
    cf = candle_feats(candles).join(extra_feats(candles, extras or {}))
    close = candles["close"]
    kc = kc.copy()
    okm = (kc["bid"] > 0) & (kc["ask"] < 1) & (kc["ask"] > kc["bid"]) & ((kc["ask"] - kc["bid"]) <= 0.10)
    kc["mid"] = np.where(okm, (kc["bid"] + kc["ask"]) / 2, np.nan)
    kc_idx = kc.set_index(["ticker", "end_ts"])
    mid_of = kc_idx["mid"].to_dict()

    def dlogit(tk, d, back):
        a, b = mid_of.get((tk, d)), mid_of.get((tk, d - back))
        if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
            return 0.0
        return float(logit(a) - logit(b))

    rows = []
    for w, mk in markets.iterrows():
        for m in range(1, 15):
            d = mk["open"] + 60 * m
            tau = mk["close"] - d
            if d not in close.index or (d - 300) not in close.index:
                continue
            S = close[d] + mk["offset_prev"]
            if d not in cf.index:
                continue
            fr = cf.loc[d]
            sig = fr["sigma"]
            if not np.isfinite(sig) or not np.isfinite(fr["zmom5"]):
                continue
            zmom = fr["zmom5"]
            bid = ask = np.nan
            if (mk["ticker"], d) in kc_idx.index:
                rec = kc_idx.loc[(mk["ticker"], d)]
                bid, ask = fnum(rec["bid"]), fnum(rec["ask"])
            rows.append({"w": w, "ticker": mk["ticker"], "minute": m, "tau": tau, "S": S,
                         "K": mk["strike"], "sigma": sig, "zmom": zmom, "bid": bid, "ask": ask,
                         "zmom1": fr["zmom1"], "zmom5": fr["zmom5"], "zmom15": fr["zmom15"],
                         "lvolr": fr["lvolr"], "lvreg": fr["lvreg"],
                         "pprem": fr["pprem"], "pmom1": fr["pmom1"], "pmom3": fr["pmom3"],
                         "xex": fr["xex"], "ivr": fr["ivr"], "iv_sigma": fr["iv_sigma"],
                         **{cn: fr[cn] for cn in CANDLE_COLS},
                         "dmid1": dlogit(mk["ticker"], d, 60), "dmid3": dlogit(mk["ticker"], d, 180),
                         "hour": datetime.fromtimestamp(d, timezone.utc).hour, "y": mk["y"]})
    df = pd.DataFrame(rows)
    ok = (df["bid"] > 0) & (df["ask"] < 1) & (df["ask"] > df["bid"]) & ((df["ask"] - df["bid"]) <= 0.10)
    df["mid"] = np.where(ok, (df["bid"] + df["ask"]) / 2, np.nan)
    return df


# ----------------------------------------------------------------------------------------------
# Backtest
# ----------------------------------------------------------------------------------------------
def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y):
    p = np.clip(np.asarray(p), 1e-4, 1 - 1e-4)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def simulate_trades(df, p_col, threshold, contracts=10):
    """At most one trade per contract: first minute where edge after fee >= threshold."""
    trades = []
    for w, g in df.sort_values(["w", "minute"]).groupby("w"):
        for _, r in g.iterrows():
            if not np.isfinite(r["mid"]):
                continue
            p = r[p_col]
            ya, na = r["ask"], 1 - r["bid"]
            e_yes = p - ya - fee_per_contract(ya, contracts)
            e_no = (1 - p) - na - fee_per_contract(na, contracts)
            if max(e_yes, e_no) >= threshold:
                if e_yes >= e_no:
                    pnl = r["y"] - ya - fee_per_contract(ya, contracts)
                    trades.append({"w": w, "minute": r["minute"], "side": "YES", "price": ya, "edge": e_yes, "pnl": pnl})
                else:
                    pnl = (1 - r["y"]) - na - fee_per_contract(na, contracts)
                    trades.append({"w": w, "minute": r["minute"], "side": "NO", "price": na, "edge": e_no, "pnl": pnl})
                break
    return pd.DataFrame(trades)


def bootstrap_mean_ci(values, groups=None, n=2000, seed=7):
    v = np.asarray(values, dtype=float)
    if len(v) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    if groups is not None:
        s = pd.Series(v).groupby(np.asarray(groups)).mean().values
    else:
        s = v
    means = rng.choice(s, size=(n, len(s)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_backtest(df, train_frac=0.7, threshold=0.03, contracts=10):
    from sklearn.linear_model import LogisticRegression

    windows = np.sort(df["w"].unique())
    cut = windows[int(len(windows) * train_frac)]
    train, test = df[df["w"] < cut].copy(), df[df["w"] >= cut].copy()

    # 1) Fit the volatility multiplier for the statistical model (training data only)
    grid = np.round(np.arange(0.6, 2.01, 0.05), 2)
    losses = [logloss(settle_prob_vec(train["S"], train["K"], train["tau"], train["sigma"], k), train["y"]) for k in grid]
    k_best = float(grid[int(np.argmin(losses))])
    for part in (train, test):
        part["p_stat"] = settle_prob_vec(part["S"], part["K"], part["tau"], part["sigma"], k_best)
    # same model but driven by options-implied volatility (DVOL) where available
    k_iv = None
    has_iv = train["iv_sigma"].notna() if "iv_sigma" in train else pd.Series(False, index=train.index)
    if has_iv.mean() > 0.5:
        tiv = train[has_iv]
        l_iv = [logloss(settle_prob_vec(tiv["S"], tiv["K"], tiv["tau"], tiv["iv_sigma"], k), tiv["y"]) for k in grid]
        k_iv = float(grid[int(np.argmin(l_iv))])
    for part in (train, test):
        if k_iv is not None:
            ivs = part["iv_sigma"].fillna(part["sigma"])
            part["p_iv"] = settle_prob_vec(part["S"], part["K"], part["tau"], ivs, k_iv)
        else:
            part["p_iv"] = part["p_stat"]

    # 2) Candidate models. Choose on a validation slice of the TRAINING period only.
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tr = train[train["mid"].notna()]
    te = test[test["mid"].notna()].copy()

    def fit_blend(d):
        X = np.column_stack([logit(d["p_stat"]), logit(d["mid"]), d["zmom"]])
        return LogisticRegression(C=1.0, max_iter=1000).fit(X, d["y"])

    def make(kind):
        if kind in ("logit_all", "logit_candle", "late_logit"):
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=15,
                                              min_samples_leaf=60, l2_regularization=1.0, random_state=0)

    def islate(d):
        return ((d["minute"] >= LATE[0]) & (d["minute"] <= LATE[1])).to_numpy()

    def fit(kind, d):
        if kind.startswith("late_"):
            d = d[islate(d)]
        if kind in ("blend", "late_blend"):
            return fit_blend(d)
        return make(kind).fit(feat_matrix(d, kind in ("logit_candle", "late_logit")), d["y"])

    def pred(kind, fitted, d):
        if kind in ("blend", "late_blend"):
            X = np.column_stack([logit(d["p_stat"]), logit(d["mid"]), d["zmom"]])
            p = fitted.predict_proba(X)[:, 1]
        else:
            p = fitted.predict_proba(feat_matrix(d, kind in ("logit_candle", "late_logit")))[:, 1]
        if kind.startswith("late_"):                     # specialists only speak for minutes 7-10
            p = np.where(islate(d), p, d["mid"].to_numpy())
        return p

    KINDS = ("blend", "logit_all", "gbm", "logit_candle", "late_blend", "late_logit")

    wtr = np.sort(tr["w"].unique())
    icut = wtr[int(len(wtr) * 0.8)]
    itr, iva = tr[tr["w"] < icut], tr[tr["w"] >= icut]
    # Models are judged on minutes 7-10 of the validation slice: that is where the final call is made.
    vl = islate(iva)
    val = {"kalshi": logloss(iva["mid"][vl], iva["y"][vl])}
    inner = {}
    for kind in KINDS:
        f = fit(kind, itr)
        inner[kind] = f
        val[kind] = logloss(pred(kind, f, iva)[vl], iva["y"][vl])
    chosen = min(("kalshi",) + KINDS, key=lambda k: val[k])
    if chosen != "kalshi" and val[chosen] > val["kalshi"] - 0.015:   # live test 2026-11-30: small wins didn't hold up
        chosen = "kalshi"          # must beat Kalshi's own price by a clear margin, not by luck
    p_val = iva["mid"].to_numpy() if chosen == "kalshi" else pred(chosen, inner[chosen], iva)

    lr = fit_blend(tr)
    model = {"k": k_best, "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
             "kind": chosen, "val_logloss": {k: float(v) for k, v in val.items()}, "v": 6, "k_iv": k_iv, "train_days": TRAIN_DAYS}
    fitted = {"blend": lr}
    for kind in KINDS[1:]:
        fitted[kind] = fit(kind, tr)
    COL = {"kalshi": "mid", "blend": "p_blend", "logit_all": "p_all", "gbm": "p_gbm",
           "logit_candle": "p_candle", "late_blend": "p_lblend", "late_logit": "p_llogit"}
    for kind in KINDS:
        te[COL[kind]] = pred(kind, fitted[kind], te)
    te["p_best"] = te[COL[chosen]]
    lb = fitted["late_blend"]
    model["late_coef"], model["late_intercept"] = lb.coef_[0].tolist(), float(lb.intercept_[0])
    model["_pipe"] = fitted.get(chosen) if chosen in PIPE_KINDS else None

    # 3) Score on unseen later data
    names = {"mid": "Kalshi price", "p_stat": "Statistical model", "p_blend": "Blend (3 inputs)",
             "p_all": "All features (logistic)", "p_gbm": "All features (gradient boosting)",
             "p_candle": "All features + candle patterns", "p_lblend": "Minute 7–10 specialist (blend)",
             "p_llogit": "Minute 7–10 specialist (all + candles)"}
    chosen_col = COL[chosen]
    t89 = te[(te["minute"] >= 8) & (te["minute"] <= 9)]
    scores = pd.DataFrame([{
        "Model": names[c] + ("  ← IN USE" if c == chosen_col else ""),
        "Brier (lower=better)": brier(te[c], te["y"]),
        "Log loss (lower=better)": logloss(te[c], te["y"]),
        "Accuracy": float(np.mean((te[c] > .5) == te["y"])),
        "Accuracy at min 8–9": float(np.mean((t89[c] > .5) == t89["y"])) if len(t89) else np.nan,
        "Log loss at min 8–9": logloss(t89[c], t89["y"]) if len(t89) else np.nan} for c in names])
    diff = (te["mid"] - te["y"]) ** 2 - (te["p_best"] - te["y"]) ** 2   # >0 means chosen model better
    d_lo, d_hi = bootstrap_mean_ci(diff, te["w"])

    by_min = te.groupby("minute").apply(lambda g: pd.Series({
        "Kalshi Brier": brier(g["mid"], g["y"]), "Blend Brier": brier(g["p_best"], g["y"]),
        "Stat Brier": brier(g["p_stat"], g["y"]), "Blend accuracy": float(np.mean((g["p_best"] > .5) == g["y"])),
        "Kalshi accuracy": float(np.mean((g["mid"] > .5) == g["y"])), "rows": len(g)}), include_groups=False)

    trades = simulate_trades(te, "p_best", threshold, contracts)
    t_lo, t_hi = bootstrap_mean_ci(trades["pnl"]) if len(trades) else (np.nan, np.nan)
    thr_table = []
    for t in (0.01, 0.02, 0.03, 0.05, 0.08):
        tt = simulate_trades(te, "p_best", t, contracts)
        thr_table.append({"Edge threshold": f"{t*100:.0f}¢", "Trades": len(tt),
                          "Win rate": (tt["pnl"] > 0).mean() if len(tt) else np.nan,
                          "Avg P&L per contract": tt["pnl"].mean() if len(tt) else np.nan,
                          "Total P&L per contract": tt["pnl"].sum() if len(tt) else 0.0})

    # 4) "Only call when confident": thresholds picked on the validation slice (training period),
    #    then scored on the unseen test period.
    vdf = pd.DataFrame({"minute": iva["minute"].to_numpy(), "p": np.asarray(p_val), "y": iva["y"].to_numpy()})
    conf_thr, conf_rows = {}, []
    for m in range(1, 15):
        v = vdf[(vdf["minute"] >= m - 1) & (vdf["minute"] <= m)]      # this minute + the (harder) one before
        vc = np.maximum(v["p"], 1 - v["p"]).to_numpy()
        vr = ((v["p"] > .5) == (v["y"] == 1)).to_numpy()
        g = te[te["minute"] == m]
        gc = np.maximum(g["p_best"], 1 - g["p_best"]).to_numpy()
        gr = ((g["p_best"] > .5) == (g["y"] == 1)).to_numpy()
        conf_thr[str(m)] = {}
        for T in CONF_TARGETS:
            thr = None
            for c in np.arange(0.50, 0.97, 0.01):
                sel = vc >= c
                if sel.sum() < 40:
                    break
                n_s, acc_s = sel.sum(), vr[sel].mean()
                z = 1.28                                   # require the 80%-confidence lower bound to hit target
                lb = (acc_s + z*z/(2*n_s) - z*math.sqrt(acc_s*(1-acc_s)/n_s + z*z/(4*n_s*n_s))) / (1 + z*z/n_s)
                if lb >= T and c >= T - 0.12:
                    thr = float(round(c, 2))
                    break
            conf_thr[str(m)][f"{T:.2f}"] = thr
            if thr is not None and len(g):
                sel = gc >= thr
                conf_rows.append({"Minute": m, "Target": f"{T:.0%}", "Calls if odds ≥": thr,
                                  "Accuracy on unseen data": float(gr[sel].mean()) if sel.sum() else np.nan,
                                  "Share of windows called": float(sel.mean()), "Calls tested": int(sel.sum())})
    validated = bool(np.isfinite(d_lo) and d_lo > 0 and len(trades) >= 30 and np.isfinite(t_lo) and t_lo > 0)
    model.update({
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_windows": int((train["w"].nunique())), "test_windows": int(test["w"].nunique()),
        "brier_gain": float(diff.mean()), "brier_gain_ci": [d_lo, d_hi],
        "threshold": threshold, "validated": validated,
        "acc_by_minute": {str(int(m)): float(a) for m, a in by_min["Blend accuracy"].items()},
        "kalshi_acc_by_minute": {str(int(m)): float(a) for m, a in by_min["Kalshi accuracy"].items()},
        "scores": scores.to_dict("records"), "test_rows": int(len(te)),
        "conf_thr": conf_thr, "conf_table": conf_rows,
    })
    return {"model": model, "scores": scores, "by_minute": by_min, "trades": trades,
            "trade_ci": (t_lo, t_hi), "thr_table": pd.DataFrame(thr_table), "k_losses": (grid, losses)}


def model_path(asset):
    return os.path.join(HERE, f"v7_model_{asset}.json")


def save_model(asset, model):
    import pickle
    meta = {k: v for k, v in model.items() if k != "_pipe"}
    if model.get("_pipe") is not None:
        with open(model_path(asset) + ".pkl", "wb") as f:
            pickle.dump(model["_pipe"], f)
    with open(model_path(asset), "w") as f:
        json.dump(meta, f, indent=2)


def load_model(asset, with_pipe=False):
    try:
        with open(model_path(asset)) as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None
    if with_pipe and m.get("kind", "blend") in PIPE_KINDS:
        try:
            import pickle
            with open(model_path(asset) + ".pkl", "rb") as f:
                m["_pipe"] = pickle.load(f)
        except Exception:  # noqa: BLE001
            m["kind"] = "blend"
    return m


PRACTICE_MINUTES = (3, 6)


def predict_final(model, p_stat, p_mkt, feats):
    """Probability of UP from the model the backtest picked (falls back to the 3-input blend)."""
    if not model or p_mkt is None or not np.isfinite(p_mkt):
        return None
    kind = model.get("kind", "blend")
    if kind == "kalshi":
        return float(p_mkt)
    if kind.startswith("late_") and not (LATE[0] <= feats.get("minute", 0) < LATE[1] + 1):
        return float(p_mkt)                       # specialist only covers minutes 7-10
    if kind == "late_blend" and model.get("late_coef"):
        return blend_prob({"coef": model["late_coef"], "intercept": model["late_intercept"]},
                          p_stat, p_mkt, feats.get("zmom5", 0.0))
    if kind in PIPE_KINDS and model.get("_pipe") is not None:
        row = pd.DataFrame([{**feats, "p_stat": p_stat, "mid": p_mkt}])
        row["minute"] = row["minute"].astype(float).apply(math.floor)
        return float(model["_pipe"].predict_proba(feat_matrix(row, kind in ("logit_candle", "late_logit")))[0, 1])
    return blend_prob(model, p_stat, p_mkt, feats.get("zmom5", 0.0))


# ----------------------------------------------------------------------------------------------
# Live helpers
# ----------------------------------------------------------------------------------------------
def current_market(series):
    try:
        j = get_json(f"{KALSHI}/markets", {"series_ticker": series, "status": "open", "limit": 20}, tries=2, timeout=6)
        note("Kalshi", True)
    except Exception as e:  # noqa: BLE001
        note("Kalshi", False, e)
        raise
    now = time.time()
    for m in j.get("markets", []):
        o, c = to_ts(m["open_time"]), to_ts(m["close_time"])
        if o <= now < c and np.isfinite(fnum(m.get("floor_strike"))):
            return {"ticker": m["ticker"], "open": o, "close": c, "strike": fnum(m["floor_strike"]),
                    "yes_bid": fnum(m.get("yes_bid_dollars")), "yes_ask": fnum(m.get("yes_ask_dollars"))}
    return None



def recent_settled(series, n=12):
    j = get_json(f"{KALSHI}/markets", {"series_ticker": series, "status": "settled", "limit": n})
    rows = [{"ticker": m["ticker"], "close": to_ts(m["close_time"]), "exp_value": fnum(m.get("expiration_value")),
             "y": 1 if (m.get("result") or "").lower() == "yes" else 0}
            for m in j.get("markets", []) if (m.get("result") or "").lower() in ("yes", "no")]
    return pd.DataFrame(rows).sort_values("close") if rows else pd.DataFrame()


def backfill_results(series):
    con = db()
    pending = [r[0] for r in con.execute(
        "SELECT DISTINCT s.ticker FROM snapshots s LEFT JOIN results r ON s.ticker=r.ticker "
        "WHERE r.ticker IS NULL AND s.ticker LIKE ? LIMIT 40", (series + "%",))]
    now = time.time()
    for tk in pending:
        try:
            m = get_json(f"{KALSHI}/markets/{tk}").get("market", {})
        except RuntimeError:
            continue
        res = (m.get("result") or "").lower()
        if res in ("yes", "no"):
            con.execute("INSERT OR REPLACE INTO results VALUES (?,?)", (tk, 1 if res == "yes" else 0))
        elif m.get("close_time") and to_ts(m["close_time"]) < now - 3 * 86400:
            con.execute("INSERT OR REPLACE INTO results VALUES (?,?)", (tk, -1))
    con.commit()
    con.close()



# ----------------------------------------------------------------------------------------------
# Background poller: fetches and logs continuously so the page only has to draw
# ----------------------------------------------------------------------------------------------
GEMINI = "https://api.gemini.com/v1"


def exchange_mids(asset):
    """Bid/ask midpoints from the exchanges behind CF Benchmarks' settlement index (the ones with free
    public APIs). Logged every 5s to build a copy of the index Kalshi settles on."""
    a = ASSETS[asset]

    def cb():
        j = get_json(f"{COINBASE}/products/{a['product']}/ticker", tries=1, timeout=3)
        return (fnum(j["bid"]) + fnum(j["ask"])) / 2

    def kr():
        j = next(iter(get_json(f"{KRAKEN}/Ticker", {"pair": a["kraken"]}, tries=1, timeout=3)["result"].values()))
        return (fnum(j["a"][0]) + fnum(j["b"][0])) / 2

    def bs():
        j = get_json(f"{BITSTAMP}/ticker/{a['bitstamp']}/", tries=1, timeout=3)
        return (fnum(j["bid"]) + fnum(j["ask"])) / 2

    def gm():
        j = get_json(f"{GEMINI}/pubticker/{a['gemini']}", tries=1, timeout=3)
        return (fnum(j["bid"]) + fnum(j["ask"])) / 2

    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(f) for f in (cb, kr, bs, gm)]
        for f in futs:
            try:
                v = f.result(timeout=4)
                out.append(v if np.isfinite(v) and v > 0 else np.nan)
            except Exception:  # noqa: BLE001
                out.append(np.nan)
    good = [v for v in out if np.isfinite(v)]
    return out + [float(np.median(good)) if good else np.nan]


def report_card(asset, stake=10.0):
    """Every graded final call with the real order-book price at lock time and $-per-bet P&L after fees."""
    con = db()
    f = pd.read_sql_query(
        "SELECT f.ticker, f.ts, f.p, f.called, r.y FROM finals2 f JOIN results r ON f.ticker=r.ticker "
        "WHERE f.asset=? AND r.y>=0 ORDER BY f.ts", con, params=(asset,))
    b = pd.read_sql_query(
        "SELECT b.ticker, b.ts AS bts, b.yb, b.nb FROM books b JOIN finals2 f ON b.ticker=f.ticker "
        "AND b.ts BETWEEN f.ts-15 AND f.ts+15 WHERE f.asset=?", con, params=(asset,))
    con.close()
    if f.empty:
        return f
    f["up"] = f["p"] >= 0.5
    f["conf"] = np.maximum(f["p"], 1 - f["p"])
    f["right"] = f["up"] == (f["y"] == 1)
    cost = []
    for _, r in f.iterrows():
        g = b[(b["ticker"] == r["ticker"])].dropna(subset=["yb", "nb"])
        if len(g):
            x = g.iloc[(g["bts"] - r["ts"]).abs().argmin()]
            cost.append(1 - x["nb"] if r["up"] else 1 - x["yb"])
        else:
            cost.append(np.nan)
    f["price"] = cost
    f["fee"] = [math.ceil(7 * p * (1 - p) - 1e-9) / 100 if np.isfinite(p) else np.nan for p in f["price"]]
    f["pnl"] = np.where(f["right"], 1 - f["price"] - f["fee"], -f["price"] - f["fee"]) / f["price"] * stake
    return f


def money(x):
    """Dollar text that Streamlit won't read as math: +$4.10 / −$36.04."""
    return ("−" if x < 0 else "+") + "\\$" + f"{abs(x):,.2f}"


def report_card_cached(asset, ttl=60):
    c = _SHARED.__dict__.setdefault("rc_cache", {})
    hit = c.get(asset)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    rc = report_card(asset)
    c[asset] = (time.time(), rc)
    return rc


def _card_rows(g, stake=10.0):
    g2 = g[g["price"].notna()]
    return {"Calls": len(g), "Right": f"{g['right'].mean():.0%}" if len(g) else "–",
            "Avg confidence": f"{g['conf'].mean():.0%}" if len(g) else "–",
            "Avg price": f"{g2['price'].mean():.2f}" if len(g2) else "–",
            f"P&L at ${stake:.0f}/call": f"{g2['pnl'].sum():+.2f}" if len(g2) else "–"}


class Poller:
    def __init__(self, asset):
        import threading
        self.asset = asset
        self.series = ASSETS[asset]["series"]
        self.lock = threading.Lock()
        self.state = {"ready": False, "msg": "Starting up…"}
        self.settings = {"threshold": 0.03, "contracts": 10, "final_minute": 9, "target": 0.80}
        self.training = False
        self.buf, self.aux = [], {}
        threading.Thread(target=self._loop, daemon=True).start()
        threading.Thread(target=self._xloop, daemon=True).start()

    def _xloop(self):
        """Separate thread so slow exchanges never delay the live call."""
        while True:
            t0 = time.time()
            try:
                vals = exchange_mids(self.asset)
                con = db()
                con.execute("INSERT INTO xprices VALUES (?,?,?,?,?,?,?)", (int(t0), self.asset, *vals))
                con.commit()
                con.close()
                n = sum(np.isfinite(v) for v in vals[:4])
                note("Index-copy prices", n >= 2, f"{n}/4 exchanges (Coinbase, Kraken, Bitstamp, Gemini)")
            except Exception as e:  # noqa: BLE001
                note("Index-copy prices", False, e)
            time.sleep(max(1.0, 5 - (time.time() - t0)))

    def snapshot(self):
        with self.lock:
            out = dict(self.state)
            out["buf"] = list(self.buf)
        return out

    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def _loop(self):
        while True:
            t0 = time.time()
            try:
                self._step()
                self._set(error=None)
            except Exception as e:  # noqa: BLE001
                self._set(error=str(e)[:300])
            time.sleep(max(0.5, 2 - (time.time() - t0)))

    def _train(self):
        """Train automatically when no model exists (e.g. after the app restarts)."""
        try:
            note("Auto-training", True, f"downloading {TRAIN_DAYS} days of Kalshi results…")
            mk = kalshi_settled(self.series, TRAIN_DAYS)
            kc = kalshi_candles(self.series, mk)
            t0, t1 = mk["open"].min() - 8 * 3600, mk["close"].max()
            candles = price_candles(self.asset, t0, t1)
            note("Auto-training", True, "downloading futures, implied vol and Bitstamp history…")
            extras = extra_sources(self.asset, t0, t1)
            res = run_backtest(build_dataset(mk, candles, kc, extras))
            save_model(self.asset, res["model"])
            self.aux["t"] = 0          # reload model on next step
            backup_all(self.asset, force=True)
            note("Auto-training", True, "done")
        except Exception as e:  # noqa: BLE001
            note("Auto-training", False, e)
        finally:
            self.training = False

    def _step(self):
        asset, series, aux = self.asset, self.series, self.aux
        now = time.time()
        meta = load_model(asset)
        stale = False
        if meta and meta.get("trained_at"):
            try:
                age = now - pd.Timestamp(meta["trained_at"]).timestamp()
                stale = (age > RETRAIN_HOURS * 3600 or "acc_by_minute" not in meta
                         or "kalshi" not in meta.get("val_logloss", {}) or meta.get("v", 0) < 6)
            except Exception:  # noqa: BLE001
                stale = True
        if (meta is None or stale) and not self.training and now - aux.get("train_try", 0) > 600:
            import threading
            self.training, aux["train_try"] = True, now
            threading.Thread(target=self._train, daemon=True).start()
        if now - aux.get("t", 0) > 30 or "sigma" not in aux:
            self._set(msg="Loading price history and volatility…")
            c = price_candles(asset, now - 6 * 3600, now)
            cf = candle_feats(c).ffill()
            aux["sigma"] = float(cf["sigma"].iloc[-1])
            aux["lvolr"] = float(np.nan_to_num(cf["lvolr"].iloc[-1]))
            aux["lvreg"] = float(np.nan_to_num(cf["lvreg"].iloc[-1]))
            aux["c"] = c
            try:
                cp = candle_feats(c).iloc[-1]
                aux["cpat"] = {k: float(np.nan_to_num(cp.get(k, 0.0))) for k in CANDLE_COLS}
            except Exception:  # noqa: BLE001
                aux["cpat"] = {}
            ex = extra_sources(asset, now - 3 * 3600, now + 60)
            ef = extra_feats(c, ex)
            last = ef.ffill().iloc[-1] if len(ef) else pd.Series(dtype=float)
            aux["xf"] = {k: float(np.nan_to_num(last.get(k, 0.0))) for k in ("pprem", "pmom1", "pmom3", "xex", "ivr")}
            ivs = last.get("iv_sigma", np.nan)
            aux["iv_sigma"] = float(ivs) if ivs is not None and np.isfinite(ivs) else None
            try:
                rs = recent_settled(series, 12)
                off = basis_offsets(rs, c).dropna() if len(rs) else pd.Series(dtype=float)
                aux["offset"] = float(off.ewm(halflife=BASIS_HALFLIFE).mean().iloc[-1]) if len(off) else 0.0
                note("Kalshi settlements", True)
            except Exception as e:  # noqa: BLE001
                note("Kalshi settlements", False, e)
            aux["model"] = load_model(asset, with_pipe=True)
            aux["t"] = now
        # first backup ~2 min after start (ETH ~9 min) so the two apps never commit to the data branch together
        aux.setdefault("bk", now - BACKUP_EVERY + (120 if asset == "BTC" else 540))
        if gh_token() and now - aux["bk"] > BACKUP_EVERY:
            import threading
            aux["bk"] = now
            threading.Thread(target=backup_all, args=(asset,), daemon=True).start()
        if now - aux.get("bf", 0) > 60:
            try:
                backfill_results(series)
            except Exception:  # noqa: BLE001
                pass
            aux["bf"] = now

        mk = current_market(series)
        price, src = spot_price(asset)
        now = time.time()
        with self.lock:
            self.buf.append((now, price))
            del self.buf[:-1500]
            buf = list(self.buf)
        if mk is None:
            self._set(ready=True, no_market=True, t=now)
            return

        model, sigma = aux.get("model"), aux["sigma"]
        offset = aux.get("offset", 0.0)
        S = price + offset
        K, tau = mk["strike"], mk["close"] - now
        obs = [p + offset for t, p in buf if t >= mk["close"] - AVG]
        obs_avg = float(np.mean(obs)) if tau <= AVG and obs else None
        p_stat = settle_prob(S, K, tau, sigma, model["k"] if model else 1.0, obs_avg)
        c = aux.get("c")
        cl = c["close"] if c is not None else pd.Series(dtype=float)

        def zm(n):
            if len(cl) > n:
                return math.log(price / cl.iloc[-n]) / (sigma * math.sqrt(n))
            return 0.0
        bid, ask = mk["yes_bid"], mk["yes_ask"]
        # Kalshi's market-list price runs ~30s stale (tested 11-30: its next move is ~90% explained by
        # the order book). Read the live order book every step and use its best bid/ask instead.
        bk = None
        try:
            bk = kalshi_book(mk["ticker"])
            yb_, nb_ = bk[0], bk[2]
            if np.isfinite(yb_) and np.isfinite(nb_) and 0 < yb_ < 1 - nb_ < 1:
                bid, ask = float(yb_), float(1 - nb_)
                aux["px_src"] = "live order book"
            else:
                aux["px_src"] = "market list (order book empty)"
        except Exception as e:  # noqa: BLE001
            aux["px_src"] = "market list (order book failed)"
            note("Kalshi order book", False, e)
        p_mkt = (bid + ask) / 2 if (0 < bid < ask < 1 and ask - bid <= 0.10) else None
        mids = aux.setdefault("mids", [])
        if p_mkt is not None:
            mids.append((now, mk["ticker"], p_mkt))
            del mids[:-600]

        def dmid(back):
            if p_mkt is None:
                return 0.0
            old = [m for t, tk, m in mids if tk == mk["ticker"] and abs((now - back) - t) <= 20]
            return float(logit(p_mkt) - logit(old[0])) if old else 0.0
        feats = {"zmom1": zm(1), "zmom5": zm(5), "zmom15": zm(15), "dmid1": dmid(60), "dmid3": dmid(180),
                 "lvolr": aux.get("lvolr", 0.0), "lvreg": aux.get("lvreg", 0.0),
                 "minute": (now - mk["open"]) / 60, "hour": datetime.fromtimestamp(now, timezone.utc).hour,
                 **aux.get("xf", {}), **aux.get("cpat", {})}
        if model and model.get("k_iv") and aux.get("iv_sigma"):
            feats["p_iv"] = settle_prob(S, K, tau, aux["iv_sigma"], model["k_iv"], obs_avg)
        else:
            feats["p_iv"] = p_stat
        try:
            p_blend = predict_final(model, p_stat, p_mkt, feats) if tau > AVG else None
        except Exception as e:  # noqa: BLE001
            note("Model", False, e)
            p_blend = blend_prob(model, p_stat, p_mkt, feats["zmom5"]) if tau > AVG else None
        p_final = p_blend if p_blend is not None else p_stat

        # logging, openings, paper trades
        thr, n = self.settings["threshold"], int(self.settings["contracts"])
        con = db()
        if now - aux.get("last_log", 0) >= 5:
            con.execute("INSERT INTO snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (int(now), asset, mk["ticker"], tau, S, K, sigma, p_stat, p_mkt, p_blend, bid, ask))
            aux["last_log"] = now
            try:   # order book (buyers vs sellers): logged for training future versions
                con.execute("INSERT INTO books VALUES (?,?,?,?,?,?,?,?,?)", (int(now), mk["ticker"], *(bk or kalshi_book(mk["ticker"]))))
                note("Kalshi order book", True, "logging every 5s")
            except Exception as e:  # noqa: BLE001
                note("Kalshi order book", False, e)
        fm = int(self.settings.get("final_minute", 9))
        if fm * 60 <= now - mk["open"] <= fm * 60 + 90:
            tgt = self.settings.get("target")
            thr = None
            if tgt and model:
                thr = (model.get("conf_thr", {}).get(str(fm), {}) or {}).get(f"{tgt:.2f}")
            conf = max(p_final, 1 - p_final)
            called = 1 if (not tgt) or (thr is not None and conf >= thr) else 0
            con.execute("INSERT OR IGNORE INTO finals2 VALUES (?,?,?,?,?,?,?)",
                        (mk["ticker"], asset, int(now), fm, p_final, called, thr))
        for pm in PRACTICE_MINUTES:   # practice calls: display/grading only, never used for the real call
            if pm * 60 <= now - mk["open"] <= pm * 60 + 90:
                con.execute("INSERT OR IGNORE INTO practice VALUES (?,?,?,?,?)",
                            (mk["ticker"], asset, pm, int(now), p_final))
        if 60 <= now - mk["open"] <= 120:
            con.execute("INSERT OR IGNORE INTO openings VALUES (?,?,?,?,?,?)",
                        (mk["ticker"], asset, int(now), p_stat, p_mkt, p_blend))
        if p_mkt is not None and tau > AVG:
            ya, na = ask, 1 - bid
            e_yes = p_final - ya - fee_per_contract(ya, n)
            e_no = (1 - p_final) - na - fee_per_contract(na, n)
            if max(e_yes, e_no) >= thr:
                side = "YES" if e_yes >= e_no else "NO"
                pr = ya if side == "YES" else na
                prob = p_final if side == "YES" else 1 - p_final
                con.execute("INSERT OR IGNORE INTO paper VALUES (?,?,?,?,?,?,?,?)",
                            (mk["ticker"], asset, int(now), side, pr, fee_per_contract(pr, n), prob,
                             prob - pr - fee_per_contract(pr, n)))
        con.commit()
        op = con.execute("SELECT p_stat, p_mkt, p_blend FROM openings WHERE ticker=?", (mk["ticker"],)).fetchone()
        fin = con.execute("SELECT p, minute, called, thr FROM finals2 WHERE ticker=?", (mk["ticker"],)).fetchone()
        prac = con.execute("SELECT minute, p FROM practice WHERE ticker=? ORDER BY minute", (mk["ticker"],)).fetchall()
        con.close()
        self._set(ready=True, no_market=False, t=now, price=price, src=src, offset=offset, sigma=sigma,
                  strike=K, close=mk["close"], open=mk["open"], ticker=mk["ticker"], S=S,
                  p_stat=p_stat, p_mkt=p_mkt, p_blend=p_blend, p_final=p_final,
                  yes_bid=bid, yes_ask=ask, opening=op, final=fin, practice=prac, kpx=aux.get("px_src"), training=self.training,
                  kind=(model or {}).get("kind", "blend"))


# ----------------------------------------------------------------------------------------------
# Free persistence: back up the database and model to a "data" branch of the GitHub repo, and
# restore them after Streamlit wipes the disk. Needs a GITHUB_TOKEN secret (Contents: read/write).
# Uses a separate branch so backups never trigger a redeploy of the app.
# ----------------------------------------------------------------------------------------------
GH_REPO = "danielecastro1705-png/kalshi-predictor"
GH_BRANCH = "data"
BACKUP_EVERY = 900          # seconds
KEEP_SNAPSHOT_DAYS = 21
BACKUP_DIR = "backup" if APP_ASSET == "BTC" else f"backup/{APP_ASSET.lower()}"   # BTC path unchanged


def gh_token():
    return getattr(_SHARED, "token", None) or os.environ.get("GITHUB_TOKEN")


def _gh(method, path, headers=None, **kw):
    h = {"Authorization": f"Bearer {gh_token()}", "Accept": "application/vnd.github+json",
         "X-GitHub-Api-Version": "2022-11-28"}
    h.update(headers or {})
    return requests.request(method, f"https://api.github.com/repos/{GH_REPO}/{path}", headers=h, timeout=60, **kw)


def gh_ensure_branch():
    if _gh("GET", f"git/ref/heads/{GH_BRANCH}").status_code == 200:
        return
    m = _gh("GET", "git/ref/heads/main")
    m.raise_for_status()
    r = _gh("POST", "git/refs", json={"ref": f"refs/heads/{GH_BRANCH}", "sha": m.json()["object"]["sha"]})
    if r.status_code not in (200, 201, 422):
        r.raise_for_status()


def gh_put(name, data):
    """Create/update one file on the data branch. BTC and ETH share the branch, so a commit can race the
    other app's (HTTP 409/422): re-read the file's sha and retry."""
    import base64
    import random
    path = f"contents/{BACKUP_DIR}/{name}"
    content = base64.b64encode(data).decode()
    for attempt in range(6):
        r = _gh("GET", path, params={"ref": GH_BRANCH})
        body = {"message": f"backup {name}", "content": content, "branch": GH_BRANCH}
        if r.status_code == 200:
            body["sha"] = r.json()["sha"]
        r = _gh("PUT", path, json=body)
        if r.status_code in (409, 422) and attempt < 5:
            time.sleep(2 + random.random() * 4 * (attempt + 1))
            continue
        r.raise_for_status()
        return


def gh_get(name):
    r = _gh("GET", f"contents/{BACKUP_DIR}/{name}", params={"ref": GH_BRANCH},
            headers={"Accept": "application/vnd.github.raw"})
    return r.content if r.status_code == 200 else None


CORE_TABLES = ("finals2", "results", "openings", "practice", "paper", "finals", "meta")   # small, precious
LOG_TABLES = ("snapshots", "books", "xprices")                                          # big, by day
CACHE_TABLES = ("kcandles", "kfetched")                                                 # re-downloadable
LOG_EVERY = 7200            # upload today's log chunk every 2 h
CACHE_EVERY = 86400         # candle cache at most daily


def gh_list(sub):
    """File names in BACKUP_DIR/sub on the data branch ([] if none)."""
    r = _gh("GET", f"contents/{BACKUP_DIR}/{sub}", params={"ref": GH_BRANCH})
    if r.status_code != 200:
        return []
    return [x["name"] for x in r.json() if x.get("type") == "file"]


def _count(path, tbl="finals2"):
    try:
        c = sqlite3.connect(path)
        n = c.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        c.close()
        return n
    except Exception:  # noqa: BLE001
        return 0


def _export(tables, where=None, params=()):
    """Copy the given tables (optionally filtered by ts) into a new sqlite file; return gzipped bytes."""
    import gzip
    tmp = DB_PATH + ".exp"
    if os.path.exists(tmp):
        os.remove(tmp)
    con = db()
    con.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
    con.commit()
    con.execute("ATTACH DATABASE ? AS x", (tmp,))
    for t in tables:
        sql = con.execute("SELECT sql FROM main.sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
        if not sql:
            continue
        con.execute(sql[0].replace(f"CREATE TABLE {t}", f"CREATE TABLE x.{t}", 1)
                    .replace(f"CREATE TABLE IF NOT EXISTS {t}", f"CREATE TABLE x.{t}", 1))
        con.execute(f"INSERT INTO x.{t} SELECT * FROM main.{t}" + (f" WHERE {where}" if where else ""), params)
    con.commit()
    con.execute("DETACH DATABASE x")
    con.close()
    with open(tmp, "rb") as f:
        data = gzip.compress(f.read(), 6, mtime=0)
    os.remove(tmp)
    return data


def _day(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")


def _put_if_changed(name, data):
    import hashlib
    h = hashlib.sha256(data).hexdigest()
    sent = _SHARED.__dict__.setdefault("sent_hash", {})
    if sent.get(name) == h:
        return False
    gh_put(name, data)
    sent[name] = h
    return True


def backup_all(asset="BTC", force=False):
    """Small results tables every call (~15 min); today's price logs every 2 h; candle cache daily;
    model only when it changed. Git keeps every version, so whole-DB uploads would bloat the repo."""
    import threading
    if not gh_token():
        return
    lock = _SHARED.__dict__.setdefault("bk_lock", threading.Lock())
    if not lock.acquire(blocking=False):
        return
    try:
        if not getattr(_SHARED, "restore_ok", False):
            restore_all(asset)                    # never overwrite a backup we haven't restored from
            if not getattr(_SHARED, "restore_ok", False):
                note("GitHub backup", False, "skipped: restore hasn't succeeded yet")
                return
        n_local = _count(DB_PATH)
        n_saved = getattr(_SHARED, "saved_n", 0)
        if _db_is_thin(DB_PATH) or n_local < n_saved:
            note("GitHub backup", False, f"skipped: local has {n_local} final calls but the backup has "
                                         f"{n_saved}; refusing to overwrite it")
            return
        gh_ensure_branch()
        now = time.time()
        con = db()
        cutoff = int(now - KEEP_SNAPSHOT_DAYS * 86400)
        for tbl in LOG_TABLES:
            con.execute(f"DELETE FROM {tbl} WHERE ts < ?", (cutoff,))
        con.commit()
        con.close()
        done = []
        if _put_if_changed("v7_core.db.gz", _export(CORE_TABLES)):
            done.append("results")
        _SHARED.saved_n = n_local
        st_ = _SHARED.__dict__.setdefault("bk_times", {})
        if force or now - st_.get("logs", 0) > LOG_EVERY:
            today = _day(now)
            days = [today]
            if st_.get("logs_day") and st_["logs_day"] != today:
                days.insert(0, st_["logs_day"])        # finish yesterday's file once after midnight
            if "logs" not in st_:                      # first run: upload any past day GitHub doesn't have yet
                have = set(gh_list("logs"))
                con = db()
                lo = con.execute("SELECT MIN(ts) FROM snapshots").fetchone()[0]
                con.close()
                if lo:
                    t = int(lo)
                    while _day(t) < today:
                        if f"{_day(t)}.db.gz" not in have and _day(t) not in days:
                            days.insert(0, _day(t))
                        t += 86400
            for d in days:
                t0 = int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
                _put_if_changed(f"logs/{d}.db.gz", _export(LOG_TABLES, "ts >= ? AND ts < ?", (t0, t0 + 86400)))
            st_["logs"], st_["logs_day"] = now, today
            done.append("price logs")
        if force or now - st_.get("cache", 0) > CACHE_EVERY:
            if _put_if_changed("v7_cache.db.gz", _export(CACHE_TABLES)):
                done.append("candle cache")
            st_["cache"] = now
        for path in (model_path(asset), model_path(asset) + ".pkl"):
            if os.path.exists(path):
                with open(path, "rb") as f:
                    if _put_if_changed(os.path.basename(path), f.read()):
                        done.append("model")
        note("GitHub backup", True, "saved " + (", ".join(done) if done else "(no changes)"))
    except Exception as e:  # noqa: BLE001
        note("GitHub backup", False, e)
    finally:
        lock.release()


# Last good backups before the 12-01 wipe (git commits on the data branch). Merged back in once.
RECOVER_REFS = {"BTC": "a16a2ed9ee44f3dad1ee938329f3e600f9312e4c",
                "ETH": "8d305bd37c830e282c01aa339dd8682b31a39de8"}


def _db_is_thin(path):
    """True if a database has no graded history (a fresh file, not real data)."""
    if not os.path.exists(path):
        return True
    try:
        c = sqlite3.connect(path)
        n = sum(c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("finals2", "results"))
        c.close()
        return n < 3
    except Exception:  # noqa: BLE001
        return True


def merge_db(src_path, dst_path):
    """Copy rows from src into dst without duplicating: keyed tables use INSERT OR IGNORE; log tables
    (snapshots, books, xprices) only take src rows older than dst's first row."""
    dst = sqlite3.connect(dst_path, timeout=60)
    dst.execute("ATTACH DATABASE ? AS old", (src_path,))
    added = 0
    for (tbl,) in dst.execute("SELECT name FROM old.sqlite_master WHERE type='table'").fetchall():
        if not dst.execute("SELECT 1 FROM main.sqlite_master WHERE type='table' AND name=?", (tbl,)).fetchone():
            continue
        cols = [r[1] for r in dst.execute(f"PRAGMA main.table_info({tbl})")]
        ocols = [r[1] for r in dst.execute(f"PRAGMA old.table_info({tbl})")]
        common = [c for c in cols if c in ocols]
        if not common:
            continue
        cl = ",".join(common)
        keyed = any(r[5] for r in dst.execute(f"PRAGMA main.table_info({tbl})"))
        before = dst.total_changes
        if keyed:
            dst.execute(f"INSERT OR IGNORE INTO main.{tbl} ({cl}) SELECT {cl} FROM old.{tbl}")
        elif "ts" in common:
            dst.execute(f"INSERT INTO main.{tbl} ({cl}) SELECT {cl} FROM old.{tbl} WHERE ts < "
                        f"COALESCE((SELECT MIN(ts) FROM main.{tbl}), 9e18)")
        added += dst.total_changes - before
    dst.commit()
    dst.execute("DETACH DATABASE old")
    dst.close()
    return added


def recover_once(asset):
    import gzip
    ref = RECOVER_REFS.get(asset)
    if not ref or not gh_token():
        return
    con = db()
    con.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
    done = con.execute("SELECT v FROM meta WHERE k=?", ("recovered_" + ref,)).fetchone()
    con.close()
    if done:
        return
    r = _gh("GET", f"contents/{BACKUP_DIR}/v7_data.db.gz", params={"ref": ref},
            headers={"Accept": "application/vnd.github.raw"})
    if r.status_code != 200:
        note("History recovery", False, f"HTTP {r.status_code}")
        return
    tmp = DB_PATH + ".old"
    with open(tmp, "wb") as f:
        f.write(gzip.decompress(r.content))
    n = merge_db(tmp, DB_PATH)
    os.remove(tmp)
    con = db()
    con.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
    con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", ("recovered_" + ref, str(n)))
    con.commit()
    con.close()
    _SHARED.__dict__.get("rc_cache", {}).clear()
    note("History recovery", True, f"merged {n} rows from the backup before the 12-01 wipe")


def restore_all(asset="BTC"):
    """After a wipe: rebuild the database from the backup pieces (newest first) and bring back the model.
    Order matters for merge_db: keyed tables keep the first copy, log tables only take older rows."""
    import gzip
    if not gh_token():
        note("GitHub backup", False, "off: add GITHUB_TOKEN in the app's Secrets to keep data after restarts")
        return
    try:
        got = []
        if _db_is_thin(DB_PATH):
            tmp = DB_PATH + ".restore"
            if os.path.exists(tmp):
                os.remove(tmp)
            con = sqlite3.connect(tmp)
            con.close()
            if os.path.exists(DB_PATH):           # keep anything the fresh file already logged
                _ensure_tables(tmp, DB_PATH)
                merge_db(DB_PATH, tmp)
            piece = DB_PATH + ".piece"

            def take(name):
                d = gh_get(name)
                if not d:
                    return False
                with open(piece, "wb") as f:
                    f.write(gzip.decompress(d))
                _ensure_tables(tmp, piece)
                merge_db(piece, tmp)
                os.remove(piece)
                return True

            if take("v7_core.db.gz"):
                got.append("results")
            days = sorted((n for n in gh_list("logs") if n.endswith(".db.gz")), reverse=True)
            days = days[:KEEP_SNAPSHOT_DAYS + 1]
            n_logs = sum(take(f"logs/{n}") for n in days)
            if n_logs:
                got.append(f"{n_logs} days of price logs")
            if take("v7_cache.db.gz"):
                got.append("candle cache")
            if take("v7_data.db.gz"):             # old whole-DB backup (pre-12-02): fills anything older
                got.append("older full backup")
            os.replace(tmp, DB_PATH)
            db().close()                          # recreate indexes / any missing tables
        _SHARED.saved_n = _count(DB_PATH)
        for path in (model_path(asset), model_path(asset) + ".pkl"):
            if not os.path.exists(path):
                d = gh_get(os.path.basename(path))
                if d:
                    with open(path, "wb") as f:
                        f.write(d)
                    got.append(os.path.basename(path))
        try:
            recover_once(asset)
        except Exception as e:  # noqa: BLE001
            note("History recovery", False, e)
        _SHARED.restore_ok = True
        note("GitHub restore", True, ("restored " + ", ".join(got)) if got else "nothing to restore")
    except Exception as e:  # noqa: BLE001
        note("GitHub restore", False, e)


def _ensure_tables(dst_path, src_path):
    """Create in dst any table that exists in src (merge_db skips tables dst doesn't have)."""
    dst = sqlite3.connect(dst_path)
    dst.execute("ATTACH DATABASE ? AS s", (src_path,))
    for name, sql in dst.execute("SELECT name, sql FROM s.sqlite_master WHERE type='table'").fetchall():
        if not dst.execute("SELECT 1 FROM main.sqlite_master WHERE type='table' AND name=?", (name,)).fetchone():
            dst.execute(sql)
    dst.commit()
    dst.execute("DETACH DATABASE s")
    dst.close()


def get_poller(asset):
    import threading
    lock = _SHARED.__dict__.setdefault("lock", threading.Lock())
    with lock:
        if asset not in _SHARED.pollers:
            restore_all(asset)
            _SHARED.pollers[asset] = Poller(asset)
        return _SHARED.pollers[asset]

# ----------------------------------------------------------------------------------------------
# Streamlit app
# ----------------------------------------------------------------------------------------------
def app():
    import plotly.graph_objects as go
    import streamlit as st

    asset = APP_ASSET
    st.set_page_config(page_title=f"Kalshi {asset} Predictor", layout="wide")
    st.title(f"Kalshi 15-Minute Predictor — {asset}")
    try:
        _SHARED.token = st.secrets.get("GITHUB_TOKEN") or _SHARED.__dict__.get("token")
    except Exception:  # noqa: BLE001
        pass
    get_poller(asset)   # restores the GitHub backup BEFORE anything else opens the database (12-01 bug)
    model = load_model(asset)
    series, product = ASSETS[asset]["series"], ASSETS[asset]["product"]
    acc = (model or {}).get("acc_by_minute", {})
    final_minute = st.sidebar.slider("Lock the FINAL CALL at minute", 1, 13, 9,
                                     help="Later = more accurate, but Kalshi's price will already reflect it.")
    tgt_label = st.sidebar.selectbox(
        "Only make the final call when it's at least…", ["80% likely right", "85% likely right",
                                                          "90% likely right", "Always call (no filter)"], index=0,
        help="Close windows are coin flips. Skipping them is how the calls you DO get reach 80%+.")
    target = None if tgt_label.startswith("Always") else float(tgt_label[:2]) / 100
    ct = [r for r in (model or {}).get("conf_table", [])
          if r["Minute"] == final_minute and target and r["Target"] == f"{target:.0%}"]
    if ct:
        r0 = ct[0]
        st.sidebar.markdown(f"**At minute {final_minute} with this filter (unseen data):** right "
                            f"**{r0['Accuracy on unseen data']:.0%}** of the time, makes a call in "
                            f"**{r0['Share of windows called']:.0%}** of windows (needs odds ≥ {r0['Calls if odds ≥']:.0%}).")
    elif target and model and model.get("conf_thr"):
        st.sidebar.caption("Not enough past data to reach that accuracy at this minute. Try a later minute or a lower target.")
    st.sidebar.caption(f"= {15 - final_minute}:00 left in the window. " + (
        f"Past accuracy at this point: **{acc[str(final_minute)]:.0%}**" if str(final_minute) in acc
        else "Accuracy appears once the model has trained."))
    if acc:
        st.sidebar.caption("Past accuracy by lock minute: " +
                           ", ".join(f"m{m} {acc[str(m)]:.0%}" for m in (1, 3, 5, 7, 9, 10, 11, 12, 13) if str(m) in acc))
    if model:
        st.sidebar.caption(f"Model in use: **{KIND_NAMES.get(model.get('kind', 'blend'))}** "
                           f"(retrains every {RETRAIN_HOURS}h on {TRAIN_DAYS} days)")
    with st.sidebar.expander("Advanced (betting-value settings)"):
        threshold = st.slider("Value needed to log a practice trade (¢)", 1, 10, 3) / 100
        contracts = st.number_input("Typical order size (contracts)", 1, 500, 10)
    st.sidebar.caption("Saving data across restarts: " + ("**on** (GitHub backup every 15 min)" if gh_token()
                       else "**off**. Add a GITHUB_TOKEN in Manage app → Settings → Secrets."))
    st.sidebar.caption("V7 only predicts. It never places orders.")
    # ---- past final calls, always visible ----
    try:
        sb = report_card_cached(asset)
    except Exception:  # noqa: BLE001
        sb = pd.DataFrame()
    st.sidebar.markdown(f"### Past {asset} final calls")
    if len(sb):
        mc = sb[sb["called"] == 1]
        st.sidebar.markdown(
            f"**{int(mc['right'].sum())}/{len(mc)} right ({mc['right'].mean() if len(mc) else 0:.0%})** · "
            f"\\$10/call: **{money(mc['pnl'].sum())}** · {int((sb['called'] == 0).sum())} skipped")
        lines = []
        for _, r in sb.iloc[::-1].head(30).iterrows():
            t = pd.Timestamp(r["ts"], unit="s", tz="UTC").tz_convert("America/Denver").strftime("%a %-I:%M %p")
            side = "UP" if r["up"] else "DOWN"
            if r["called"] == 1:
                pnl = f" · {money(r['pnl'])}" if np.isfinite(r["pnl"]) else ""
                lines.append(f"{'✅' if r['right'] else '❌'} {t} · **{side} {r['conf']:.0%}**{pnl}")
            else:
                lines.append(f"<span style='opacity:.55'>⏭️ {t} · skipped ({side} {r['conf']:.0%}, "
                             f"{'would have been right' if r['right'] else 'would have missed'})</span>")
        st.sidebar.markdown("  \n".join(lines), unsafe_allow_html=True)
        st.sidebar.caption("Last 30 windows. Updates a few minutes after each window closes.")
    else:
        st.sidebar.caption("No graded calls yet. Each window's result appears a few minutes after it closes "
                           "(about 4 per hour). New apps also skip calls until their first training finishes.")


    def show_status():
        with st.expander("Connection status"):
            if not STATUS:
                st.write("No requests yet.")
            for k, (ok, msg, t) in sorted(STATUS.items()):
                st.write(f"{'✅' if ok else '❌'} **{k}** ({t} UTC) {msg}")

    tab_live, tab_bt, tab_perf = st.tabs(["Live", "Backtest (train here first)", "Live track record"])

    # ---------------- Live ----------------
    with tab_live:
        if model is None:
            st.info("No trained blend yet. Go to the **Backtest** tab and train first. "
                    "Until then, only the statistical model and the Kalshi price are shown.")
        elif not model.get("validated"):
            st.caption("Backtest: no model clearly beats Kalshi's own price, so the app uses whichever "
                       "scored most accurate on recent unseen data (see Backtest tab).")
        else:
            st.success("The blend beat Kalshi's price in the backtest (95% CI above zero). "
                       "Keep paper trading to confirm it live.")

        poller = get_poller(asset)
        poller.settings.update(threshold=threshold, contracts=contracts, final_minute=final_minute, target=target)

        @st.fragment(run_every=2)
        def live():
            # Drawing only: all fetching happens in the background poller thread.
            stt = poller.snapshot()
            if stt.get("error") and not stt.get("ready"):
                st.warning(f"Waiting for data: {stt['error']}")
            if not stt.get("ready"):
                if not stt.get("error"):
                    st.info(stt.get("msg", "Starting up… first data in a few seconds."))
                show_status()
                return
            if stt.get("no_market"):
                st.info("No open contract right now (Kalshi maintenance is 3–5 AM ET). Waiting…")
                show_status()
                return
            price, src, offset, sigma = stt["price"], stt["src"], stt["offset"], stt["sigma"]
            K, tau, S = stt["strike"], max(stt["close"] - time.time(), 0), stt["S"]
            p_stat, p_mkt, p_blend, p_final = stt["p_stat"], stt["p_mkt"], stt["p_blend"], stt["p_final"]
            bid, ask = stt["yes_bid"], stt["yes_ask"]

            def call_of(p):
                side = "UP" if p >= 0.5 else "DOWN"
                conf = abs(p - 0.5)
                level = "Toss-up" if conf < 0.05 else ("Lean" if conf < 0.15 else "Strong")
                return side, (p if side == "UP" else 1 - p), level

            # ---- the answer, big and plain ----
            side_now, pct_now, level_now = call_of(p_final)
            color = "#16a34a" if side_now == "UP" else "#dc2626"
            arrow = "▲" if side_now == "UP" else "▼"
            st.markdown(
                f"<div style='border-radius:14px;padding:18px 20px;background:{color};color:white;"
                f"text-align:center;margin:4px 0 10px'>"
                f"<div style='font-size:15px;opacity:.9'>Prediction for this 15-minute window (updates live)</div>"
                f"<div style='font-size:44px;font-weight:800;line-height:1.1'>{arrow} {side_now} · {pct_now:.0%}</div>"
                f"<div style='font-size:16px;opacity:.95'>{level_now} · {int(tau // 60)}:{int(tau % 60):02d} left · "
                f"target ${K:,.2f}</div></div>", unsafe_allow_html=True)

            fin = stt.get("final")
            elapsed = time.time() - stt["open"]
            if fin and len(fin) < 4:
                fin = (fin[0], fin[1], 1, None)
            if fin and fin[2] == 0:
                need = f" (needed {fin[3]:.0%})" if fin[3] else " (not enough past data to reach your target here)"
                s_f, pct_f, _ = call_of(fin[0])
                st.markdown(
                    "<div style='border:3px solid #9ca3af;border-radius:14px;padding:12px 18px;text-align:center'>"
                    f"<div style='font-size:14px'>FINAL CALL · minute {int(fin[1])}</div>"
                    "<div style='font-size:30px;font-weight:800;color:#9ca3af'>NO CALL — too close</div>"
                    f"<div style='font-size:14px'>Best guess was {s_f} {pct_f:.0%}{need}. "
                    "Skipping keeps your called windows above target.</div></div>", unsafe_allow_html=True)
            elif fin:
                s_f, pct_f, lvl_f = call_of(fin[0])
                fcol = "#16a34a" if s_f == "UP" else "#dc2626"
                hist_acc = acc.get(str(int(fin[1])))
                st.markdown(
                    f"<div style='border:3px solid {fcol};border-radius:14px;padding:12px 18px;text-align:center'>"
                    f"<div style='font-size:14px'>FINAL CALL · locked at minute {int(fin[1])}</div>"
                    f"<div style='font-size:34px;font-weight:800;color:{fcol}'>{s_f} · {pct_f:.0%}</div>"
                    f"<div style='font-size:14px'>{lvl_f}" +
                    (f" · past accuracy at this point {hist_acc:.0%}" if hist_acc else "") +
                    "</div></div>", unsafe_allow_html=True)
            else:
                lock_at = final_minute * 60
                if elapsed < lock_at:
                    wait = lock_at - elapsed
                    st.info(f"**FINAL CALL locks in {int(wait // 60)}:{int(wait % 60):02d}** (at minute {final_minute}). "
                            "The live box above is the early read and can still flip.")
                else:
                    st.caption("Final call for this window was missed (app wasn't open at the lock time). "
                               "The next window will have one.")
            prac = stt.get("practice") or []
            if prac:
                bits = [f"min {int(m)}: {'UP' if p >= 0.5 else 'DOWN'} {max(p, 1 - p):.0%}" for m, p in prac]
                sides = [p >= 0.5 for _, p in prac]
                if fin:
                    sides.append(fin[0] >= 0.5)
                flip = len(set(sides)) > 1
                st.caption("Practice calls (not used for the final call): " + " · ".join(bits) +
                           ("  ·  ⚠️ flipped — choppy window" if flip else "  ·  steady"))
            if stt.get("training"):
                st.caption(f"Training on the last {TRAIN_DAYS} days of Kalshi results in the background (≈20–30 min the first time, then a few minutes)…")

            a, b, cc = st.columns(3)
            a.metric(f"{asset} now", f"${price:,.2f}")
            b.metric("Kalshi target", f"${K:,.2f}", f"{S - K:+.2f} vs target")
            cc.metric("Time left", f"{int(tau // 60)}:{int(tau % 60):02d}")

            # ---- recent calls scorecard ----
            try:
                con = db()
                hist = pd.read_sql_query(
                    "SELECT f.ticker, f.p AS p_blend, f.p AS p_stat, f.minute, f.called, r.y FROM finals2 f JOIN results r "
                    "ON f.ticker=r.ticker WHERE f.asset=? AND r.y>=0 ORDER BY f.ts DESC LIMIT 30", con, params=(asset,))
                con.close()
            except Exception:  # noqa: BLE001
                hist = pd.DataFrame()
            skipped = int((hist["called"] == 0).sum()) if len(hist) else 0
            hist = hist[hist["called"] == 1].head(10) if len(hist) else hist
            if len(hist):
                marks, right = [], 0
                for _, r in hist.iterrows():
                    pp = r["p_blend"] if pd.notna(r["p_blend"]) else r["p_stat"]
                    sd = "UP" if pp >= 0.5 else "DOWN"
                    ok = (sd == "UP") == (r["y"] == 1)
                    right += ok
                    marks.append(f"{'✅' if ok else '❌'} {sd}")
                st.markdown(f"**Last {len(hist)} final calls: {right}/{len(hist)} right** — " + " · ".join(marks) +
                            (f"  ·  {skipped} skipped as too close" if skipped else ""))
            else:
                st.caption("Scorecard: results show up here a few minutes after each window closes.")
            try:
                con = db()
                pr = pd.read_sql_query(
                    "SELECT p.ticker, p.minute, p.p, r.y FROM practice p JOIN results r ON p.ticker=r.ticker "
                    "WHERE p.asset=? AND r.y>=0 ORDER BY p.ts DESC LIMIT 200", con, params=(asset,))
                f9 = pd.read_sql_query(
                    "SELECT f.ticker, f.p, f.called, r.y FROM finals2 f JOIN results r ON f.ticker=r.ticker "
                    "WHERE f.asset=? AND r.y>=0 ORDER BY f.ts DESC LIMIT 100", con, params=(asset,))
                con.close()
            except Exception:  # noqa: BLE001
                pr, f9 = pd.DataFrame(), pd.DataFrame()
            if len(pr):
                pr["ok"] = (pr["p"] >= 0.5) == (pr["y"] == 1)
                parts = [f"min {int(m)}: {g['ok'].mean():.0%} ({len(g)})" for m, g in pr.groupby("minute")]
                if len(f9):
                    parts.append(f"final: {((f9['p'] >= 0.5) == (f9['y'] == 1)).mean():.0%} ({len(f9)})")
                    psets = pr.assign(up=pr["p"] >= 0.5).groupby("ticker")["up"].agg(set)
                    f9 = f9[f9["ticker"].isin(psets.index)].copy()
                    f9["flip"] = [len(psets[t] | {p >= 0.5}) > 1 for t, p in zip(f9["ticker"], f9["p"])]
                    f9["ok"] = (f9["p"] >= 0.5) == (f9["y"] == 1)
                    fl, st_ = f9[f9["flip"]], f9[~f9["flip"]]
                    if len(fl) and len(st_):
                        parts.append(f"final when steady {st_['ok'].mean():.0%} ({len(st_)}) vs flipped "
                                     f"{fl['ok'].mean():.0%} ({len(fl)})")
                st.caption("Practice-call accuracy (windows graded): " + " · ".join(parts))

            with st.expander("Details: model vs Kalshi, and betting value (optional)"):
                x, y_, z = st.columns(3)
                x.metric("Statistical model — UP", f"{p_stat:.1%}")
                y_.metric("Kalshi price — UP", f"{p_mkt:.1%}" if p_mkt is not None else "n/a")
                z.metric("V7 final — UP", f"{p_final:.1%}")
                st.caption(f"Volatility {sigma:.4%}/min · price source {src} · index adjustment {offset:+.2f} · "
                           f"Kalshi price from {stt.get('kpx', '?')}")
                if p_mkt is not None:
                    ya, na = ask, 1 - bid
                    e_yes = p_final - ya - fee_per_contract(ya, contracts)
                    e_no = (1 - p_final) - na - fee_per_contract(na, contracts)
                    e1, e2 = st.columns(2)
                    e1.metric(f"YES costs {ya*100:.1f}¢ → value", f"{e_yes*100:+.1f}¢")
                    e2.metric(f"NO costs {na*100:.1f}¢ → value", f"{e_no*100:+.1f}¢")
                    st.caption("Value = what the contract is worth by V7's odds, minus its price and Kalshi's fee. "
                               "Positive means the price is cheap relative to the prediction.")

            pts = [(datetime.fromtimestamp(t, timezone.utc), p + offset) for t, p in stt["buf"] if t >= stt["open"]]
            if len(pts) > 1:
                xs, ys = zip(*pts)
                fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", name="Index-adjusted price",
                                           line=dict(color="orange", width=2)))
                fig.add_hline(y=K, line_dash="dash", line_color="red", annotation_text="Target")
                lo, hi = min(min(ys), K), max(max(ys), K)
                pad = max((hi - lo) * 0.25, K * 0.0002)
                fig.update_layout(template="plotly_dark", height=320, margin=dict(l=10, r=10, t=30, b=10),
                                  yaxis=dict(range=[lo - pad, hi + pad]), title="This contract")
                st.plotly_chart(fig, use_container_width=True)
            age = time.time() - stt["t"]
            st.caption(f"{stt['ticker']} · data {age:.0f}s old · "
                       "exchange price adjusted toward Kalshi's index using recent settlements.")
            if stt.get("error"):
                st.caption(f"Last background error: {stt['error']}")
            show_status()

        live()

    # ---------------- Backtest ----------------
    with tab_bt:
        st.subheader("Train and test on real Kalshi results")
        st.write("Downloads every settled contract (official result + minute-by-minute Kalshi prices) and "
                 "Coinbase minute data, trains on the older 70%, and scores on the newest 30%. The question it "
                 "answers: **does V7 beat Kalshi's own price, and would trading on it have made money after fees?**")
        days = st.slider("Days of history", 2, 30, 7)
        st.caption("About 96 contracts per day. 7 days takes ~2–4 minutes the first time; downloads are cached.")
        if st.button("Download history, train and test"):
            try:
                with st.status("Working…", expanded=True) as status:
                    st.write("Getting settled Kalshi contracts…")
                    mk = kalshi_settled(series, days)
                    if len(mk) < 100:
                        raise RuntimeError(f"only {len(mk)} settled contracts found; need at least 100")
                    st.write(f"{len(mk):,} contracts. Getting Kalshi minute prices…")
                    bar = st.progress(0.0)
                    kc = kalshi_candles(series, mk, progress=lambda f: bar.progress(min(f, 1.0)))
                    st.write("Getting Coinbase minute data…")
                    bar2 = st.progress(0.0)
                    candles = price_candles(asset, mk["open"].min() - 8 * 3600, mk["close"].max(),
                                               progress=lambda f: bar2.progress(min(f, 1.0)))
                    st.write("Getting Bitcoin futures, implied volatility and Bitstamp data…")
                    extras = extra_sources(asset, mk["open"].min() - 8 * 3600, mk["close"].max())
                    st.write("Building features and training…")
                    df = build_dataset(mk, candles, kc, extras)
                    res = run_backtest(df, threshold=threshold, contracts=contracts)
                    save_model(asset, res["model"])
                    get_poller(asset).aux["t"] = 0
                    st.session_state["bt"] = res
                    status.update(label="Done", state="complete")
            except Exception as e:  # noqa: BLE001
                st.error(f"Backtest failed: {e}")

        res = st.session_state.get("bt")
        if res:
            m = res["model"]
            st.markdown(f"**Trained on {m['train_windows']:,} contracts, tested on {m['test_windows']:,} newer contracts.**")
            st.dataframe(res["scores"].style.format({"Brier (lower=better)": "{:.4f}",
                         "Log loss (lower=better)": "{:.4f}", "Accuracy": "{:.1%}",
                             "Accuracy at min 8–9": "{:.1%}", "Log loss at min 8–9": "{:.4f}"}), hide_index=True)
            lo, hi = m["brier_gain_ci"]
            if m["validated"]:
                st.success("Verdict: the V7 blend beat Kalshi's price, and paper trades were profitable after fees "
                           "(both 95% confidence intervals above zero).")
            else:
                st.warning("Verdict: **no proven edge over Kalshi's price.** Brier gain vs Kalshi = "
                           f"{m['brier_gain']:+.5f} (95% CI {lo:+.5f} to {hi:+.5f}). If the interval includes 0, "
                           "the difference could be luck. Don't trade real money on it.")
            st.markdown("**Paper trading on the test period** (one trade max per contract, buys at the ask, taker fees)")
            st.dataframe(res["thr_table"].style.format({"Win rate": "{:.1%}", "Avg P&L per contract": "{:+.3f}",
                         "Total P&L per contract": "{:+.2f}"}, na_rep="–"), hide_index=True)
            tr = res["trades"]
            if len(tr):
                tlo, thi = res["trade_ci"]
                st.caption(f"At your {threshold*100:.0f}¢ threshold: {len(tr)} trades, average P&L "
                           f"{tr['pnl'].mean()*100:+.2f}¢ per contract (95% CI {tlo*100:+.2f}¢ to {thi*100:+.2f}¢).")
                st.line_chart(tr["pnl"].cumsum().reset_index(drop=True), y_label="Cumulative P&L per contract ($)")
            st.markdown("**Accuracy by minute into the contract** (Brier, lower is better)")
            st.dataframe(res["by_minute"].style.format("{:.4f}", subset=["Kalshi Brier", "Blend Brier", "Stat Brier"]))
            st.caption(f"Model picked on validation data: {KIND_NAMES.get(m.get('kind'))}. Fitted volatility "
                       f"multiplier k = {m['k']:.2f}. Fills at the minute-close ask are optimistic: "
                       "real fills, size, and latency will be worse.")
        elif model:
            st.markdown(f"**Model in use: {KIND_NAMES.get(model.get('kind', 'blend'))}** · trained "
                        f"{model['trained_at']} on {model.get('train_windows', '?')} contracts, tested on "
                        f"{model.get('test_windows', '?')} newer ones. Retrains automatically every {RETRAIN_HOURS}h.")
            if model.get("scores"):
                st.dataframe(pd.DataFrame(model["scores"]).style.format({"Brier (lower=better)": "{:.4f}",
                             "Log loss (lower=better)": "{:.4f}", "Accuracy": "{:.1%}",
                             "Accuracy at min 8–9": "{:.1%}", "Log loss at min 8–9": "{:.4f}"}), hide_index=True)
            if model.get("conf_table"):
                st.markdown("**Only calling when confident** (threshold picked on older data, scored on unseen newer data)")
                st.dataframe(pd.DataFrame(model["conf_table"]).query("Minute >= 6 and Minute <= 11").style.format(
                    {"Calls if odds ≥": "{:.0%}", "Accuracy on unseen data": "{:.1%}",
                     "Share of windows called": "{:.0%}"}, na_rep="–"), hide_index=True)
            if model.get("acc_by_minute"):
                am, ak = model["acc_by_minute"], model.get("kalshi_acc_by_minute", {})
                st.dataframe(pd.DataFrame([{"Minute": int(k), "Time left": f"{15 - int(k)}:00",
                                            "Model accuracy": v, "Kalshi accuracy": ak.get(k)}
                                           for k, v in sorted(am.items(), key=lambda x: int(x[0]))]
                                          ).style.format({"Model accuracy": "{:.1%}", "Kalshi accuracy": "{:.1%}"},
                                                         na_rep="–"), hide_index=True)

    # ---------------- Live track record ----------------
    with tab_perf:
        st.subheader("Final-call report card")
        try:
            rc = report_card_cached(asset)
        except Exception as e:  # noqa: BLE001
            rc = pd.DataFrame()
            st.caption(f"Report card unavailable: {e}")
        if len(rc):
            cd, sk = rc[rc["called"] == 1], rc[rc["called"] == 0]
            st.markdown(
                f"**Calls made: {int(cd['right'].sum())}/{len(cd)} right "
                f"({cd['right'].mean() if len(cd) else 0:.0%})** · skipped {len(sk)} "
                f"(those were right {sk['right'].mean() if len(sk) else 0:.0%}) · if you'd bet \\$10 on every call, "
                f"after fees: **{money(cd['pnl'].sum())}** on \\${10 * cd['price'].notna().sum():.0f}")
            st.caption("Price = what the contract cost on Kalshi's live order book at lock time. To profit, calls "
                       "must be right MORE often than the price (a 90¢ call must win over 90% of the time).")
            buckets = pd.cut(cd["conf"], [0.5, 0.7, 0.8, 0.9, 0.95, 1.0001],
                             labels=["50–70%", "70–80%", "80–90%", "90–95%", "95%+"])
            st.markdown("**Is the stated confidence honest?** (calls made, by confidence)")
            st.dataframe(pd.DataFrame([{"Confidence": str(k), **_card_rows(g)}
                                       for k, g in cd.groupby(buckets, observed=True)]), hide_index=True)
            st.markdown("**UP vs DOWN calls**")
            st.dataframe(pd.DataFrame([{"Side": nm, **_card_rows(g)} for nm, g in
                                       (("UP", cd[cd["up"]]), ("DOWN", cd[~cd["up"]]))]), hide_index=True)
            show = rc.assign(time=pd.to_datetime(rc["ts"], unit="s", utc=True).dt.tz_convert("America/Denver")
                             .dt.strftime("%a %-I:%M %p"),
                             call=np.where(rc["up"], "UP", "DOWN") + " " + (rc["conf"] * 100).round().astype(int).astype(str)
                             + "%" + np.where(rc["called"] == 1, "", " (skipped)"),
                             result=np.where(rc["right"], "✅", "❌"))
            with st.expander("Every final call"):
                st.dataframe(show[["time", "call", "price", "result", "pnl"]].iloc[::-1]
                             .rename(columns={"pnl": "$10 bet P&L"}), hide_index=True)
        else:
            st.caption("The report card fills in after the first graded final call.")
        st.markdown("**Edge bets** (logged only when the model's odds beat the price by more than fees + your "
                    "threshold; none will appear while the model in use is Kalshi's own price)")
        st.subheader("How V7 is doing on contracts it watched live")
        con = db()
        snaps = pd.read_sql_query(
            "SELECT s.*, r.y FROM snapshots s JOIN results r ON s.ticker=r.ticker WHERE r.y>=0 AND s.asset=?",
            con, params=(asset,))
        opens = pd.read_sql_query(
            "SELECT o.*, r.y FROM openings o JOIN results r ON o.ticker=r.ticker WHERE r.y>=0 AND o.asset=?",
            con, params=(asset,))
        paper = pd.read_sql_query(
            "SELECT p.*, r.y FROM paper p LEFT JOIN results r ON p.ticker=r.ticker WHERE p.asset=?",
            con, params=(asset,))
        con.close()
        if snaps.empty:
            st.info("No settled contracts logged yet. Leave the Live tab running; results fill in automatically "
                    "a few minutes after each contract closes.")
        else:
            st.write(f"{snaps['ticker'].nunique()} settled contracts, {len(snaps):,} snapshots.")
            rows = []
            for name, col in (("Kalshi price", "p_mkt"), ("Statistical model", "p_stat"), ("V7 blend", "p_blend")):
                g = snaps[snaps[col].notna() & snaps["p_mkt"].notna()]
                if len(g):
                    rows.append({"Model": name, "Brier": brier(g[col], g["y"]),
                                 "Accuracy": np.mean((g[col] > .5) == g["y"]), "Snapshots": len(g)})
            st.dataframe(pd.DataFrame(rows).style.format({"Brier": "{:.4f}", "Accuracy": "{:.1%}"}), hide_index=True)
        if not opens.empty:
            st.markdown("**Locked opening forecasts (minute 1)**")
            o = {"Contracts": len(opens), "Stat accuracy": np.mean((opens["p_stat"] > .5) == opens["y"])}
            ob = opens[opens["p_blend"].notna()]
            if len(ob):
                o["Blend accuracy"] = np.mean((ob["p_blend"] > .5) == ob["y"])
            st.write(o)
        if not paper.empty:
            settled = paper[paper["y"].notna() & (paper["y"] >= 0)].copy()
            st.markdown("**Paper trades**")
            if len(settled):
                won = np.where(settled["side"] == "YES", settled["y"], 1 - settled["y"])
                settled["pnl"] = won - settled["price"] - settled["fee"]
                st.write(f"{len(settled)} settled · win rate {np.mean(won):.1%} · "
                         f"total P&L {settled['pnl'].sum():+.2f} per contract "
                         f"(× {contracts} contracts = ${settled['pnl'].sum()*contracts:+.2f})")
                st.line_chart(settled["pnl"].cumsum().reset_index(drop=True))
            st.dataframe(paper.tail(30), hide_index=True)
            st.download_button("Download paper trades (CSV)", paper.to_csv(index=False), "v7_paper_trades.csv")


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        in_streamlit = get_script_run_ctx() is not None
    except Exception:  # noqa: BLE001
        in_streamlit = False
    if in_streamlit:
        app()
    else:
        print("Start it with:  streamlit run kalshi_v7.py")
