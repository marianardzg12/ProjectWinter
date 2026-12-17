"""Hedging a stock portfolio's market risk with index futures."""
import numpy as np
import pandas as pd

# Contract specs: multiplier = dollars per index point. Micros track the same index as the full-size contract.
CONTRACTS = {
    "MES": {"name": "Micro E-mini S&P 500", "fut": "ES=F", "mult": 5, "etf": "SPY", "index": "S&P 500"},
    "ES": {"name": "E-mini S&P 500", "fut": "ES=F", "mult": 50, "etf": "SPY", "index": "S&P 500"},
    "MNQ": {"name": "Micro E-mini Nasdaq-100", "fut": "NQ=F", "mult": 2, "etf": "QQQ", "index": "Nasdaq-100"},
    "NQ": {"name": "E-mini Nasdaq-100", "fut": "NQ=F", "mult": 20, "etf": "QQQ", "index": "Nasdaq-100"},
    "M2K": {"name": "Micro E-mini Russell 2000", "fut": "RTY=F", "mult": 5, "etf": "IWM", "index": "Russell 2000"},
    "RTY": {"name": "E-mini Russell 2000", "fut": "RTY=F", "mult": 50, "etf": "IWM", "index": "Russell 2000"},
    "MYM": {"name": "Micro E-mini Dow", "fut": "YM=F", "mult": 0.5, "etf": "DIA", "index": "Dow Jones"},
    "YM": {"name": "E-mini Dow", "fut": "YM=F", "mult": 5, "etf": "DIA", "index": "Dow Jones"},
}
ANN = np.sqrt(252)


def portfolio_returns(prices, values):
    """Daily returns of a portfolio held at constant weights (rebalanced daily)."""
    rets = prices.pct_change().dropna(how="any")
    w = values.reindex(rets.columns)
    w = w / w.sum()
    return rets @ w


def max_drawdown(ret):
    cum = (1 + ret).cumprod()
    return float((cum / cum.cummax() - 1).min())


def analyze(rp, r_idx, r_fut, value, fut_price, mult, hedge_pct=1.0):
    """Beta-hedge a portfolio with futures.

    rp: portfolio daily returns; r_idx: index-proxy (ETF) returns used to measure beta;
    r_fut: futures returns used to simulate the hedge (None = use the index proxy).
    """
    cols = [rp.rename("p"), r_idx.rename("i")] + ([r_fut.rename("f")] if r_fut is not None else [])
    df = pd.concat(cols, axis=1).dropna()
    p, i = df["p"], df["i"]
    f = df["f"] if "f" in df else i

    beta = float(np.cov(p, i)[0, 1] / np.var(i, ddof=1))
    r2 = float(np.corrcoef(p, i)[0, 1] ** 2)
    notional = fut_price * mult
    n_exact = beta * value * hedge_pct / notional
    n_used = int(round(n_exact))
    h = n_used * notional / value            # hedge ratio actually in place (return terms)
    hedged = p - h * f

    stats = {
        "beta": beta, "r2": r2, "notional": notional, "n_exact": n_exact, "n_used": n_used,
        "hedged_notional": n_used * notional, "obs": len(df),
        "vol": (float(p.std() * ANN), float(hedged.std() * ANN)),
        "mdd": (max_drawdown(p), max_drawdown(hedged)),
        "total": (float((1 + p).prod() - 1), float((1 + hedged).prod() - 1)),
        "worst": (float(p.min()), float(hedged.min())),
        "resid_vol": float((p - beta * i).std() * ANN),
        "basis_te": float((f - i).std() * ANN) if r_fut is not None else float("nan"),
        "cum": ((1 + p).cumprod() - 1, (1 + hedged).cumprod() - 1),
    }
    stats["vol_cut"] = 1 - stats["vol"][1] / stats["vol"][0] if stats["vol"][0] > 0 else 0.0
    return stats


def stress(beta, value, n_used, notional, moves=(-0.20, -0.10, -0.05, 0.05, 0.10)):
    rows = []
    for m in moves:
        port = beta * m * value
        fut = -n_used * notional * m
        rows.append({"Market move": m, "Portfolio P&L": port, "Futures P&L": fut, "Net P&L": port + fut})
    return pd.DataFrame(rows)
