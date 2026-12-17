"""Market data (yfinance) plus a synthetic demo mode that works offline."""
import zlib
from datetime import date, timedelta

import numpy as np
import pandas as pd

from pricing import bs_price


def _rng(tkr, extra=0):
    return np.random.default_rng(zlib.crc32(tkr.encode()) + extra)


# ---------- demo data ----------
def demo_history(tkr):
    rng = _rng(tkr)
    s0 = 50 + zlib.crc32(tkr.encode()) % 150
    vol = 0.22 + (zlib.crc32(tkr.encode()) % 20) / 100
    rets = rng.normal(0.08 / 252, vol / np.sqrt(252), 252)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=252)
    return pd.Series(s0 * np.exp(np.cumsum(rets)), index=idx)


def demo_expirations():
    return [(date.today() + timedelta(days=d)).isoformat() for d in (14, 35, 63, 98, 154)]


def demo_chain(tkr, exp, spot, hv, r=0.04, q=0.0):
    rng = _rng(tkr, int(exp.replace("-", "")))
    T = max((date.fromisoformat(exp) - date.today()).days, 1) / 365
    strikes = np.round(spot * np.arange(0.8, 1.2001, 0.025), 0)
    out = {}
    for kind in ("call", "put"):
        rows = []
        for K in strikes:
            iv = hv * (1 + 0.5 * (1 - K / spot)) * np.exp(rng.normal(0, 0.06))
            px = bs_price(spot, K, T, r, q, iv, kind)
            spread = max(0.05, 0.03 * px)
            rows.append({"strike": K, "bid": max(px - spread / 2, 0.0), "ask": px + spread / 2,
                         "volume": int(rng.integers(0, 800)),
                         "openInterest": int(rng.integers(0, 3000))})
        out[kind] = pd.DataFrame(rows)
    return out["call"], out["put"]


# ---------- live data ----------
def live_history(tkr):
    import yfinance as yf
    h = yf.Ticker(tkr).history(period="1y")["Close"].dropna()
    if h.empty:
        raise ValueError(f"No price history for {tkr}")
    return h


def live_expirations(tkr):
    import yfinance as yf
    exps = list(yf.Ticker(tkr).options)
    if not exps:
        raise ValueError(f"No listed options found for {tkr}")
    return exps


def live_chain(tkr, exp):
    import yfinance as yf
    oc = yf.Ticker(tkr).option_chain(exp)
    return oc.calls, oc.puts


def live_earnings_date(tkr):
    """Next earnings date if available (best effort)."""
    try:
        import yfinance as yf
        cal = yf.Ticker(tkr).calendar
        d = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if d:
            return pd.Timestamp(d[0]).date()
    except Exception:
        pass
    return None
