"""Shared config + helpers for the Kalshi daily-high weather paper trader.

PAPER TRADING ONLY. Nothing in this package places orders; it only reads public data.
"""
import math
import threading
import time
from datetime import datetime, timedelta, timezone

import requests

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
UA = {"User-Agent": "kalshi-weather-paper-trader (github.com/danielecastro1705-png/kalshi-predictor)"}

# Settlement: market rules say "maximum temperature recorded at <city> (CLIxxx) ... according to
# The Weather Company" (weather.com/kalshi), i.e. the NWS climate-report station below.
# The climate day is midnight-to-midnight LOCAL STANDARD TIME (no DST shift), so std_off is fixed.
CITIES = {
    "NYC": dict(series="KXHIGHNY", icao="KNYC", iem="NYC", lat=40.7789, lon=-73.9692, std_off=-5,
                name="New York (Central Park)"),
    "CHI": dict(series="KXHIGHCHI", icao="KMDW", iem="MDW", lat=41.7868, lon=-87.7522, std_off=-6,
                name="Chicago (Midway)"),
    "MIA": dict(series="KXHIGHMIA", icao="KMIA", iem="MIA", lat=25.7881, lon=-80.3169, std_off=-5,
                name="Miami (MIA airport)"),
    "AUS": dict(series="KXHIGHAUS", icao="KAUS", iem="AUS", lat=30.1831, lon=-97.6799, std_off=-6,
                name="Austin (Bergstrom)"),
    "DEN": dict(series="KXHIGHDEN", icao="KDEN", iem="DEN", lat=39.8466, lon=-104.6562, std_off=-7,
                name="Denver (DEN airport)"),
    "LAX": dict(series="KXHIGHLAX", icao="KLAX", iem="LAX", lat=33.9382, lon=-118.3866, std_off=-8,
                name="Los Angeles (LAX)"),
    "PHL": dict(series="KXHIGHPHIL", icao="KPHL", iem="PHL", lat=39.8733, lon=-75.2268, std_off=-5,
                name="Philadelphia (PHL airport)"),
}

MODELS = ["gfs_seamless", "ecmwf_ifs025", "ncep_nbm_conus", "gem_seamless", "icon_seamless"]
STAKE = 10.0          # paper dollars per bet
DEFAULT_MARGIN = 0.05  # required edge (prob points) on top of fees
FIRST_HOUR, LAST_HOUR = 7, 20  # LST hours when bets may be logged


_RL = {"lock": threading.Lock(), "next": 0.0}
KALSHI_RPS = 8.0  # stay well under Kalshi's public read limit


def _throttle(url):
    if "kalshi.com" not in url:
        return
    with _RL["lock"]:
        now = time.time()
        wait = _RL["next"] - now
        _RL["next"] = max(now, _RL["next"]) + 1.0 / KALSHI_RPS
    if wait > 0:
        time.sleep(wait)


def get_json(url, params=None, tries=5, timeout=30, pause=0.0):
    last = None
    for i in range(tries):
        _throttle(url)
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(1.5 * (i + 1))
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            if pause:
                time.sleep(pause)
            return r.json()
        except Exception as e:  # network hiccup
            last = repr(e)
            time.sleep(1.0 * (i + 1))
    raise RuntimeError(f"GET failed {url} {params}: {last}")


def get_text(url, params=None, tries=4, timeout=60):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
            if r.ok:
                return r.text
            last = f"HTTP {r.status_code}"
        except Exception as e:
            last = repr(e)
        time.sleep(2 * (i + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def fee(price, contracts):
    """Kalshi taker fee in dollars: ceil(0.07 * C * P * (1-P)) rounded UP to the cent."""
    raw = 0.07 * contracts * price * (1 - price)
    return math.ceil(round(raw * 100, 6)) / 100.0


def contracts_for(price, stake=STAKE):
    return max(int(stake // price), 0) if price > 0 else 0


def bet_pnl(price, won, stake=STAKE):
    c = contracts_for(price, stake)
    return c * ((1.0 if won else 0.0) - price) - fee(price, c), c


def edge_after_fee(p_win, price, stake=STAKE):
    """Expected profit per contract after fees, in probability points."""
    c = contracts_for(price, stake)
    if c <= 0:
        return -1.0
    return p_win - price - fee(price, c) / c


def bracket_of(m):
    """Return (lo, hi) inclusive integer bounds for a Kalshi market dict; None = open-ended."""
    st = m.get("strike_type")
    fl, cp = m.get("floor_strike"), m.get("cap_strike")
    if st == "greater":
        return (int(math.floor(float(fl))) + 1, None)
    if st == "less":
        return (None, int(math.ceil(float(cp))) - 1)
    if st == "between":
        return (int(round(float(fl))), int(round(float(cp))))
    return None


def in_bracket(x, lo, hi):
    return (lo is None or x >= lo) and (hi is None or x <= hi)


def lst_day_bounds(day, std_off):
    """UTC start/end of the climate day (midnight-midnight local standard time)."""
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) - timedelta(hours=std_off)
    return start, start + timedelta(days=1)


def lst_now(std_off, now=None):
    now = now or datetime.now(timezone.utc)
    return now + timedelta(hours=std_off)


def event_ticker(series, day):
    return f"{series}-{day.strftime('%y%b%d').upper()}"


def fnum(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def candle_px(c, side):
    """Close of yes_bid/yes_ask from a candle in either the live (_dollars) or historical format."""
    d = c.get(side) or {}
    return fnum(d.get("close_dollars", d.get("close")))
