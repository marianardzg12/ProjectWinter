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


# ---------- portfolio / futures data ----------
_DEMO_LEVEL = {"ES=F": 6000.0, "NQ=F": 21000.0, "RTY=F": 2300.0, "YM=F": 43000.0}
_DEMO_ETF_BETA = {"SPY": 1.0, "QQQ": 1.2, "IWM": 1.1, "DIA": 0.9}


def _demo_market(n=504):
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    m = np.random.default_rng(12345).normal(0.0004, 0.16 / np.sqrt(252), n)
    return idx, m


def demo_prices(tickers, n=504):
    idx, m = _demo_market(n)
    out = {}
    for t in tickers:
        rng = _rng(t, 7)
        beta = 0.7 + (zlib.crc32(t.encode()) % 80) / 100
        ret = beta * m + rng.normal(0, 0.012, n)
        out[t] = 100 * np.cumprod(1 + ret)
    return pd.DataFrame(out, index=idx)


def demo_series(sym, n=504):
    """Demo ETF or futures price series driven by the same market factor."""
    idx, m = _demo_market(n)
    k = _DEMO_ETF_BETA.get(sym, 1.0)
    noise = _rng(sym, 3).normal(0, 0.0012 if sym.endswith("=F") else 0.0, n)
    level = _DEMO_LEVEL.get(sym, 100.0)
    return pd.Series(level * np.cumprod(1 + k * m + noise), index=idx)


def live_prices(tickers, period="2y"):
    import yfinance as yf
    raw = yf.download(list(tickers), period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(list(tickers)[0])
    return raw.dropna(axis=1, how="all")


def live_series(sym, period="2y"):
    import yfinance as yf
    h = yf.Ticker(sym).history(period=period)["Close"].dropna()
    if h.empty:
        raise ValueError(f"No data for {sym}")
    h.index = h.index.tz_localize(None) if h.index.tz is not None else h.index
    return h
