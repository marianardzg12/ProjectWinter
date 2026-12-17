"""Black-Scholes-Merton pricing, implied volatility and replicating portfolio."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1_d2(S, K, T, r, q, sigma):
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def intrinsic(S, K, kind):
    return max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)


def bs_price(S, K, T, r, q, sigma, kind="call"):
    """European option value with continuous dividend yield q."""
    if T <= 0 or sigma <= 0:
        return intrinsic(S, K, kind)
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    if kind == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def replication(S, K, T, r, q, sigma, kind="call"):
    """Shares and bond (cash) that replicate the option.

    shares * S + bond == option price.  Positive bond = lending, negative = borrowing.
    """
    if T <= 0 or sigma <= 0:
        itm = intrinsic(S, K, kind) > 0
        if kind == "call":
            return {"price": intrinsic(S, K, kind), "shares": 1.0 if itm else 0.0,
                    "bond": -K if itm else 0.0}
        return {"price": intrinsic(S, K, kind), "shares": -1.0 if itm else 0.0,
                "bond": K if itm else 0.0}
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    if kind == "call":
        shares = np.exp(-q * T) * norm.cdf(d1)
        bond = -K * np.exp(-r * T) * norm.cdf(d2)
    else:
        shares = -np.exp(-q * T) * norm.cdf(-d1)
        bond = K * np.exp(-r * T) * norm.cdf(-d2)
    return {"price": shares * S + bond, "shares": shares, "bond": bond}


def implied_vol(price, S, K, T, r, q, kind="call"):
    """Implied volatility by root-finding; NaN if the price is outside no-arbitrage bounds."""
    if T <= 0 or price <= 0:
        return np.nan
    f = lambda s: bs_price(S, K, T, r, q, s, kind) - price
    try:
        return brentq(f, 1e-4, 5.0, xtol=1e-6)
    except ValueError:
        return np.nan


def simulate_hedge(S0, K, T, r, q, sigma, kind, n_steps, n_reb, seed=0):
    """Simulate one price path and track a self-financing replicating portfolio.

    The portfolio is re-set to the model's shares at n_reb evenly spaced dates.
    Returns a dict of arrays: time, spot, option value, portfolio value.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal(n_steps)
    S = np.empty(n_steps + 1)
    S[0] = S0
    S[1:] = S0 * np.exp(np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z))

    reb_steps = set(np.linspace(0, n_steps, n_reb + 1).round().astype(int)) - {n_steps}

    rep0 = replication(S0, K, T, r, q, sigma, kind)
    shares, cash = rep0["shares"], rep0["bond"]
    opt = np.empty(n_steps + 1)
    port = np.empty(n_steps + 1)
    opt[0], port[0] = rep0["price"], rep0["price"]

    for i in range(1, n_steps + 1):
        cash = cash * np.exp(r * dt) + shares * S[i] * q * dt  # interest + dividends
        tau = T - i * dt
        opt[i] = bs_price(S[i], K, tau, r, q, sigma, kind)
        port[i] = shares * S[i] + cash
        if i in reb_steps:
            new = replication(S[i], K, tau, r, q, sigma, kind)["shares"]
            cash -= (new - shares) * S[i]
            shares = new
    opt[-1] = intrinsic(S[-1], K, kind)
    return {"t": np.linspace(0, T, n_steps + 1), "spot": S, "option": opt, "portfolio": port}
