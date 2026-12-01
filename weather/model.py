"""Probability model for the daily high.

Idea: final high X = max(observed max so far, max of the rest of the day) + small "sensor uplift"
(the official max often runs ~1F above the hourly obs because it catches between-hour peaks).

  rest-of-day max R  ~  a_h + b_h * (forecast max for the rest of the day)
                         + c_h * (current obs - forecast now) + city bias  +  residual
The residual distribution is empirical (quantiles from training days), per LST hour h, scaled per city.
As the day goes on the forecast part shrinks and the observed max dominates, so by mid/late afternoon the
distribution collapses onto what's already been recorded.
"""
import json
import math

import numpy as np
import pandas as pd

from .common import CITIES

HOURS = list(range(5, 23))          # LST hours we fit a model for
QS = np.linspace(0.005, 0.995, 100)  # residual quantiles stored


# ---------------- features ----------------
def fc_mean(fc):
    """Multi-model mean hourly forecast (valid -> f), plus per-hour model spread."""
    if fc is None or fc.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    g = fc.groupby("valid")["f"]
    return g.mean(), g.std().fillna(0.0)


def day_features(day_start, obs, fmean, fspread, hours=HOURS):
    """Rows of features for each LST hour of one climate day.
    obs: df valid/tmpf/max6 (UTC) covering the day; fmean/fspread: series indexed by valid UTC."""
    day_end = day_start + pd.Timedelta(days=1)
    o = obs[(obs.valid > day_start) & (obs.valid <= day_end)].sort_values("valid")
    fm = fmean[(fmean.index >= day_start) & (fmean.index < day_end)]
    if len(fm) < 18:
        return []
    fs = fspread.reindex(fm.index).fillna(0.0)
    tm = o.dropna(subset=["tmpf"])
    # 6-hour max groups count only if their whole window lies inside the climate day.
    m6 = o.dropna(subset=["max6"])
    m6 = m6[m6.valid - pd.Timedelta(hours=6) >= day_start - pd.Timedelta(minutes=10)]
    full = max(tm.tmpf.max() if len(tm) else -999, m6.max6.max() if len(m6) else -999)
    rows = []
    for h in hours:
        t = day_start + pd.Timedelta(hours=h)
        before = tm[tm.valid <= t]
        after = tm[tm.valid > t]
        m6b = m6[m6.valid <= t]
        m6a = m6[m6.valid - pd.Timedelta(hours=6) >= t - pd.Timedelta(minutes=10)]
        M = max(before.tmpf.max() if len(before) else -999, m6b.max6.max() if len(m6b) else -999)
        T = before.tmpf.iloc[-1] if len(before) else np.nan
        tlast = before.valid.iloc[-1] if len(before) else None
        rest = fm[fm.index > t]
        if len(rest) == 0:
            Rf, sp = np.nan, 0.0
        else:
            Rf, sp = float(rest.max()), float(fs[rest.idxmax()])
        if tlast is not None and (t - tlast) <= pd.Timedelta(hours=2):
            fnow = float(np.interp(tlast.value, fm.index.astype("int64"), fm.values))
            e = float(T - fnow)
        else:
            e = 0.0
        Robs = max(after.tmpf.max() if len(after) else -999, m6a.max6.max() if len(m6a) else -999)
        rows.append(dict(h=int(round(h)), t=t, M=M if M > -900 else np.nan, T=T, e=e, Rf=Rf, spread=sp,
                         Fday=float(fm.max()), Robs=Robs if Robs > -900 else np.nan,
                         Hfull=full if full > -900 else np.nan))
    return rows


# ---------------- fitting ----------------
def _design(df, cities):
    X = np.column_stack([np.ones(len(df)), df.Rf.values, df.e.values] +
                        [(df.city == c).astype(float).values for c in cities[1:]])
    return X


def fit(feat, ridge=1.0):
    """feat: rows with city, h, Rf, e, Robs, M, Hfull, X (settled). Returns params dict."""
    cities = sorted(feat.city.unique())
    params = {"cities": cities, "hours": {}, "uplift": {}}
    # sensor uplift: settled minus rounded max of all obs that day
    d = feat.drop_duplicates(["city", "date"]).dropna(subset=["Hfull", "X"])
    du = (d.X - np.round(d.Hfull)).clip(-2, 3).astype(int)
    pooled = du.value_counts(normalize=True)
    for c in cities:
        v = du[d.city == c].value_counts()
        tot = v.sum() + 10
        params["uplift"][c] = {int(k): float((v.get(k, 0) + 10 * pooled.get(k, 0)) / tot) for k in range(-2, 4)}
    for h in HOURS:
        s = feat[(feat.h == h)].dropna(subset=["Rf", "Robs", "e"])
        if len(s) < 30:
            continue
        X = _design(s, cities)
        y = s.Robs.values
        A = X.T @ X + ridge * np.diag([0] + [1] * (X.shape[1] - 1))
        beta = np.linalg.solve(A, X.T @ y)
        res = y - X @ beta
        sd = res.std() or 1.0
        scale = {c: float(np.clip((res[s.city.values == c].std() or sd) / sd, 0.6, 1.6))
                 if (s.city.values == c).sum() >= 15 else 1.0 for c in cities}
        params["hours"][str(h)] = {"beta": beta.tolist(), "q": np.quantile(res / np.array(
            [scale[c] for c in s.city.values]), QS).tolist(), "sd": float(sd), "n": int(len(s)),
            "scale": scale}
    return params


def _hour_params(params, h):
    hs = sorted(int(k) for k in params["hours"])
    if not hs:
        return None
    k = min(hs, key=lambda x: abs(x - h))
    return params["hours"][str(k)]


def temp_dist(params, city, h, M, e, Rf):
    """P(X = k) for integer k (dict). M may be NaN early in the day."""
    hp = _hour_params(params, h)
    cities = params["cities"]
    if hp is None or np.isnan(Rf):
        return {}
    x = [1.0, Rf, 0.0 if np.isnan(e) else e] + [1.0 if city == c else 0.0 for c in cities[1:]]
    mu = float(np.dot(hp["beta"], x))
    q = np.array(hp["q"]) * hp.get("scale", {}).get(city, 1.0)
    R = mu + q
    Mv = -999.0 if (M is None or np.isnan(M)) else float(M)
    base = {}
    w = 1.0 / len(R)
    for r in R:
        if r <= Mv:
            k = int(round(Mv))
            base[k] = base.get(k, 0) + w
        else:  # spread each sample over the two nearest integers (smooths the quantile grid)
            k0 = int(round(r))
            f0 = 1 - abs(r - k0)
            k1 = k0 + (1 if r > k0 else -1)
            base[k0] = base.get(k0, 0) + w * f0
            if k1 >= round(Mv):
                base[k1] = base.get(k1, 0) + w * (1 - f0)
            else:
                base[k0] += w * (1 - f0)
    up = params["uplift"].get(city) or {0: 1.0}
    out = {}
    for k, p in base.items():
        for d, pd_ in up.items():
            out[k + int(d)] = out.get(k + int(d), 0) + p * pd_
    return out


def bracket_prob(dist, lo, hi):
    return float(sum(p for k, p in dist.items() if (lo is None or k >= lo) and (hi is None or k <= hi)))


def save(params, path):
    with open(path, "w") as f:
        json.dump(params, f)


def load(path):
    with open(path) as f:
        return json.load(f)
