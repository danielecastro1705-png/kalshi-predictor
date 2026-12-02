"""Kalshi daily-high weather PAPER trader - dashboard (read-only viewer).
All data is produced by the GitHub Action (.github/workflows/weather.yml) and stored on the
`weather-data` branch, so nothing is lost when this app sleeps or restarts. Never places orders."""
import io
import json

import numpy as np
import pandas as pd
import requests
import streamlit as st

RAW = "https://raw.githubusercontent.com/danielecastro1705-png/kalshi-predictor/weather-data/"
API = "https://api.github.com/repos/danielecastro1705-png/kalshi-predictor/contents/"

st.set_page_config(page_title="Kalshi Weather (paper)", layout="wide")


@st.cache_data(ttl=120)
def fetch(path):
    # contents API (fresh) first; raw CDN as fallback (can lag ~5 min)
    try:
        r = requests.get(API + path, params={"ref": "weather-data"},
                         headers={"Accept": "application/vnd.github.raw"}, timeout=20)
        if r.ok:
            return r.content
    except Exception:
        pass
    try:
        r = requests.get(RAW + path, timeout=20)
        return r.content if r.ok else None
    except Exception:
        return None


def jload(path):
    b = fetch(path)
    return json.loads(b) if b else None


def cload(path):
    b = fetch(path)
    if not b:
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(b), compression="gzip" if path.endswith(".gz") else None)


def usd(x):
    return ("-" if x < 0 else "") + "\\$" + f"{abs(x):,.2f}"


def pct(x):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.0f}%"


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


st.title("Kalshi daily-high weather - paper trader")
st.caption("Paper money only - never places orders. Data refreshes every ~20 min via GitHub Actions.")
if st.button("Refresh"):
    st.cache_data.clear()

latest = jload("live/latest.json")
tab_today, tab_card, tab_bt, tab_how = st.tabs(["Today's picks", "Report card", "Backtest", "How it works"])

with tab_today:
    if not latest:
        st.info("No live data yet. The GitHub Action writes it every ~20 minutes.")
    else:
        upd = pd.Timestamp(latest["updated_utc"])
        age = (pd.Timestamp.now(tz="UTC") - upd).total_seconds() / 60
        st.write(f"Updated {upd.tz_convert('America/Denver'):%b %d %I:%M %p} MT ({age:.0f} min ago). "
                 f"Bet rule: edge after fees > **{pct(latest['margin'])}**, "
                 f"{usd(latest['stake'])} per bet, once per bracket & side.")
        if latest.get("errors"):
            st.warning(" | ".join(latest["errors"]))
        bt = jload("backtest/results.json") or {}
        ci = (bt.get("test") or {}).get("pnl_per_bet_ci90")
        if ci and ci[1] < 0:
            st.error("Backtest verdict: no edge yet - model loses after fees on unseen days (see Backtest tab).")
        bets = cload("live/bets.csv")
        for v in latest["cities"]:
            with st.expander(f"{v['name']} - {v['date']} ({v['lst']} local std time)", expanded=True):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Observed max so far", f"{v.get('obs_max') or '-'}°F")
                c2.metric("Temp now", f"{v.get('temp_now') or '-'}°F")
                c3.metric("Models' high (24h-old runs)", f"{v.get('fc_day_max') or '-'}°F")
                c4.metric("NWS forecast high", f"{v.get('nws_high') or '-'}°F")
                rows = []
                for m in v.get("markets", []):
                    rows.append({"bracket": m["label"], "model": pct(m.get("p")),
                                 "YES ask": m.get("yes_ask"), "YES bid": m.get("yes_bid"),
                                 "edge YES": m.get("edge_yes"), "edge NO": m.get("edge_no"),
                                 "paper bet": m.get("bet", "")})
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                if v.get("models"):
                    st.caption("Model highs: " + ", ".join(f"{k.split('_')[0]} {x}" for k, x in v["models"].items())
                               + (f" | tomorrow NWS {v.get('nws_high_tomorrow')}°F" if v.get("nws_high_tomorrow") else ""))
        if len(bets):
            today = bets[bets.status == "open"]
            st.subheader(f"Open paper bets ({len(today)})")
            st.dataframe(today[["logged_utc", "city", "ticker", "side", "p_model", "price", "contracts", "fee", "edge"]],
                         hide_index=True, use_container_width=True)

with tab_card:
    bets = cload("live/bets.csv")
    s = bets[bets.status == "settled"] if len(bets) else bets
    st.subheader("Live paper bets (after fees)")
    if not len(s):
        st.info("No settled paper bets yet.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Settled bets", len(s))
        c2.metric("Won", pct(s.won.mean()))
        c3.metric("Total P&L", usd(s.pnl.sum()))
        c4.metric("P&L per $10 bet", usd(s.pnl.mean()))
        st.caption(f"Avg price paid {s.price.mean():.2f}, avg model win prob {s.p_model.mean():.2f}. "
                   "Break-even win rate = price + fee, so judge on P&L, not win %.")
        st.dataframe(s.groupby("city").agg(bets=("pnl", "size"), won=("won", "mean"), pnl=("pnl", "sum"))
                     .round(3), use_container_width=True)
        st.dataframe(s.sort_values("logged_utc", ascending=False), hide_index=True, use_container_width=True)
    cal = cload("live/calib.csv")
    cs = cal.dropna(subset=["y", "p"]) if len(cal) else cal
    st.subheader("Calibration (hourly snapshots of every bracket)")
    if not len(cs):
        st.info("Fills in after the first markets settle.")
    else:
        cs = cs.copy()
        cs["mkt"] = (cs.bid + cs.ask) / 2
        ok = cs.dropna(subset=["mkt"])
        st.write(f"Log loss (lower = better): model **{logloss(ok.p, ok.y):.4f}** vs Kalshi mid "
                 f"**{logloss(ok.mkt, ok.y):.4f}** on {len(ok)} snapshots.")
        b = pd.cut(cs.p, [0, .05, .15, .3, .5, .7, .85, .95, 1], include_lowest=True)
        t = cs.groupby(b, observed=True).agg(n=("y", "size"), model=("p", "mean"), happened=("y", "mean"),
                                             market=("mkt", "mean")).round(3)
        st.dataframe(t, use_container_width=True)

with tab_bt:
    res = jload("backtest/results.json")
    if not res:
        st.info("Backtest not run yet.")
    else:
        t = res["test"]
        st.write(f"Fit on {res['train_days'][0]} to {res['train_days'][1]}; **tested on unseen days** "
                 f"{res['test_days'][0]} to {res['test_days'][1]} ({t.get('days')} city-days). "
                 f"Margin chosen on training data: {pct(res['chosen_margin'])}.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test bets", t.get("bets", 0))
        c2.metric("Won", pct(t.get("win_rate")))
        c3.metric("Total P&L", usd(t.get("pnl", 0)))
        c4.metric("P&L per $10 bet", usd(t.get("pnl_per_bet", 0) or 0))
        if t.get("pnl_per_bet_ci90"):
            lo, hi = t["pnl_per_bet_ci90"]
            st.caption(f"90% range for P&L per bet (resampling days): {usd(lo)} to {usd(hi)}. "
                       "If it straddles zero, the edge isn't proven.")
            if hi < 0:
                st.error("Verdict: NO EDGE. The model loses money after fees on days it never saw, and the market's "
                         "own price predicts better at every hour. Treat live paper bets as a test, not a signal.")
            elif lo > 0:
                st.success("Verdict: positive after fees on unseen days (still confirm with live paper results).")
            else:
                st.warning("Verdict: not proven - results are within noise of zero.")
        if "logloss_model" in t:
            st.write(f"Log loss on test: model **{t['logloss_model']:.4f}** vs market **{t['logloss_market']:.4f}**")
        st.dataframe(pd.DataFrame(res["test_by_margin"]).T, use_container_width=True)
        for k in ("by_city", "by_hour", "by_price", "by_side"):
            if k in t:
                st.write(k.replace("_", " "))
                st.dataframe(pd.DataFrame(t[k]).T, use_container_width=True)
        cb = cload("backtest/calib.csv")
        if len(cb):
            st.write("Test calibration")
            st.dataframe(cb, hide_index=True, use_container_width=True)

with tab_how:
    st.markdown("""
**Settlement.** Each market settles on the day's max temperature at one climate station (Central Park,
Midway, MIA, AUS, DEN, LAX, PHL) as reported by The Weather Company (weather.com/kalshi), mirroring the NWS
daily climate report. The day runs midnight to midnight **local standard time**.

**Model.** Final high = max(observed max so far, max of the rest of the day) + a small "sensor" bump
(the official max often beats the hourly readings by ~1°F). The rest-of-day max comes from 5 weather models
(GFS, ECMWF, NBM, GEM, ICON, as forecast 24 hours earlier), corrected for how wrong they are right now.
Errors come from real past misses at that hour of day. By mid-afternoon most of the answer is already observed.

**Betting.** A paper bet is logged when model probability - price - fee per contract > margin, at the
price you'd actually pay for \\$10 off the live order book. Fee = ceil(0.07 × C × P × (1−P)).

**Honesty.** The backtest fits on early days and tests on later days it never saw, using Kalshi's
historical hourly bid/ask. Hourly snapshots can't show depth, so real fills could be worse.
""")
