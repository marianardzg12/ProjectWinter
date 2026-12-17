"""Option Lab: screen options vs Black-Scholes values and see the replicating portfolio."""
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import pricing

st.set_page_config(page_title="Option Lab", page_icon="📈", layout="wide")

POPULAR = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "XOM", "LNG", "DELL", "SPY"]


# ---------- cached data layer ----------
@st.cache_data(ttl=900, show_spinner=False)
def get_history(tkr, demo):
    return data.demo_history(tkr) if demo else data.live_history(tkr)


@st.cache_data(ttl=900, show_spinner=False)
def get_expirations(tkr, demo):
    return data.demo_expirations() if demo else data.live_expirations(tkr)


@st.cache_data(ttl=900, show_spinner=False)
def get_chain(tkr, exp, demo, spot, hv):
    return data.demo_chain(tkr, exp, spot, hv) if demo else data.live_chain(tkr, exp)


@st.cache_data(ttl=3600, show_spinner=False)
def get_earnings(tkr, demo):
    return None if demo else data.live_earnings_date(tkr)


# ---------- screener ----------
def run_screen(p):
    rows, hvs, spots, errors = [], {}, {}, []
    today = date.today()
    for tkr in p["tickers"]:
        try:
            hist = get_history(tkr, p["demo"])
            spot = float(hist.iloc[-1])
            log_ret = np.log(hist / hist.shift()).dropna()
            hv = float(log_ret.tail(p["vol_window"]).std() * np.sqrt(252))
            hvs[tkr], spots[tkr] = hv, spot
            earn = get_earnings(tkr, p["demo"])

            exps = []
            for e in get_expirations(tkr, p["demo"]):
                days = (date.fromisoformat(e) - today).days
                if p["days"][0] <= days <= p["days"][1]:
                    exps.append((e, days))
            for exp, days in exps[: p["max_exp"]]:
                T = days / 365
                calls, puts = get_chain(tkr, exp, p["demo"], spot, hv)
                for kind, df in (("call", calls), ("put", puts)):
                    if kind not in p["kinds"]:
                        continue
                    for o in df.itertuples():
                        bid, ask = float(o.bid or 0), float(o.ask or 0)
                        if bid <= 0 or ask <= 0 or ask < bid:
                            continue
                        mid = (bid + ask) / 2
                        spread = (ask - bid) / mid * 100
                        moneyness = o.strike / spot
                        oi = int(o.openInterest) if pd.notna(o.openInterest) else 0
                        if not (p["money"][0] <= moneyness <= p["money"][1]):
                            continue
                        if oi < p["min_oi"] or spread > p["max_spread"]:
                            continue
                        model = pricing.bs_price(spot, o.strike, T, p["r"], p["q"], hv, kind)
                        iv = pricing.implied_vol(mid, spot, o.strike, T, p["r"], p["q"], kind)
                        gap = model - mid
                        gap_pct = gap / mid * 100
                        if gap_pct > p["thr"]:
                            sig = "Underpriced"
                        elif gap_pct < -p["thr"]:
                            sig = "Overpriced"
                        else:
                            sig = "Fair"
                        rep = pricing.replication(spot, o.strike, T, p["r"], p["q"], hv, kind)
                        rows.append({
                            "Ticker": tkr, "Type": kind, "Expiry": exp, "Days": days,
                            "Strike": float(o.strike), "Spot": spot, "Moneyness": moneyness,
                            "Bid": bid, "Ask": ask, "Mid": mid, "Spread %": spread,
                            "Model": model, "Gap $": gap, "Gap %": gap_pct,
                            "IV": iv * 100, "HV": hv * 100, "IV-HV": (iv - hv) * 100,
                            "Delta": rep["shares"],
                            "Volume": int(o.volume) if pd.notna(o.volume) else 0,
                            "OI": oi, "Signal": sig,
                            "Earnings in life": bool(earn and today <= earn <= date.fromisoformat(exp)),
                        })
        except Exception as ex:  # keep going if one ticker fails
            errors.append(f"{tkr}: {ex}")
    return pd.DataFrame(rows), hvs, spots, errors


# ---------- sidebar ----------
st.title("📈 Option Lab")
st.caption("Compare market option prices with Black-Scholes values, then see the shares-plus-bond "
           "portfolio that replicates each option. Educational tool, not investment advice.")

with st.sidebar:
    with st.form("screen_form"):
        st.subheader("Stocks")
        picked = st.multiselect("Choose stocks", POPULAR, default=["AAPL", "MSFT", "LNG"])
        extra = st.text_input("Add other tickers (comma-separated)", "")
        demo = st.checkbox("Use demo data (offline, synthetic)", value=False,
                           help="Use this if Yahoo Finance is slow or rate-limited.")

        st.subheader("Options filter")
        kinds = st.multiselect("Type", ["call", "put"], default=["call", "put"])
        days = st.slider("Days to expiry", 5, 365, (20, 90))
        max_exp = st.slider("Expirations per stock", 1, 4, 2)
        money = st.slider("Strike / spot", 0.7, 1.3, (0.9, 1.1), 0.01)
        min_oi = st.number_input("Min open interest", 0, 100000, 50, 10)
        max_spread = st.slider("Max bid-ask spread (% of mid)", 1, 50, 15)

        st.subheader("Model")
        vol_window = st.select_slider("Historical vol window (trading days)", [20, 30, 60, 90, 180], 30)
        r = st.number_input("Risk-free rate (%)", 0.0, 15.0, 4.0, 0.1) / 100
        q = st.number_input("Dividend yield (%)", 0.0, 15.0, 0.0, 0.1) / 100
        thr = st.slider("Flag if model differs from market by (%)", 1, 30, 5)
        submitted = st.form_submit_button("Run screen", type="primary", width="stretch")

tickers = list(dict.fromkeys(picked + [t.strip().upper() for t in extra.split(",") if t.strip()]))
params = dict(tickers=tickers, demo=demo, kinds=kinds, days=days, max_exp=max_exp, money=money,
              min_oi=min_oi, max_spread=max_spread, vol_window=vol_window, r=r, q=q, thr=thr)

if submitted or "results" not in st.session_state:
    if not tickers or not kinds:
        st.warning("Pick at least one stock and one option type.")
        st.stop()
    with st.spinner("Pricing options..."):
        st.session_state["results"] = run_screen(params)
        st.session_state["params"] = params

df, hvs, spots, errors = st.session_state["results"]
P = st.session_state["params"]
for e in errors:
    st.warning(e)

tab1, tab2, tab3 = st.tabs(["Screener", "Replicating portfolio", "How it works"])

# ---------- tab 1: screener ----------
with tab1:
    if df.empty:
        st.info("No options passed the filters. Loosen the liquidity filters or widen the strike range.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Options scanned", len(df))
        c2.metric("Underpriced vs model", int((df["Signal"] == "Underpriced").sum()))
        c3.metric("Overpriced vs model", int((df["Signal"] == "Overpriced").sum()))
        c4.metric("Stocks", df["Ticker"].nunique())

        view = st.radio("Show", ["All", "Underpriced", "Overpriced", "Fair"], horizontal=True)
        show = df if view == "All" else df[df["Signal"] == view]
        show = show.reindex(show["Gap %"].abs().sort_values(ascending=False).index)
        st.dataframe(
            show, width="stretch", hide_index=True, height=420,
            column_config={
                "Strike": st.column_config.NumberColumn(format="%.2f"),
                "Spot": st.column_config.NumberColumn(format="%.2f"),
                "Moneyness": st.column_config.NumberColumn(format="%.3f"),
                "Bid": st.column_config.NumberColumn(format="%.2f"),
                "Ask": st.column_config.NumberColumn(format="%.2f"),
                "Mid": st.column_config.NumberColumn(format="%.2f"),
                "Spread %": st.column_config.NumberColumn(format="%.1f"),
                "Model": st.column_config.NumberColumn(format="%.2f"),
                "Gap $": st.column_config.NumberColumn(format="%.2f"),
                "Gap %": st.column_config.NumberColumn(format="%.1f"),
                "IV": st.column_config.NumberColumn(format="%.1f"),
                "HV": st.column_config.NumberColumn(format="%.1f"),
                "IV-HV": st.column_config.NumberColumn(format="%.1f"),
                "Delta": st.column_config.NumberColumn(format="%.3f"),
            })
        st.download_button("Download results (CSV)", show.to_csv(index=False), "option_screen.csv", "text/csv")
        st.caption("Gap = model value minus market mid. Positive gap: market is cheaper than the model "
                   "(underpriced). Model uses historical volatility, so a gap mostly means IV differs from "
                   "recent realized vol. 'Earnings in life' = an earnings date falls before expiry, "
                   "which can justify high IV.")

        st.subheader("Volatility smile")
        s1, s2 = st.columns(2)
        tk = s1.selectbox("Stock", sorted(df["Ticker"].unique()))
        sub = df[(df["Ticker"] == tk)]
        ex = s2.selectbox("Expiry", sorted(sub["Expiry"].unique()))
        sub = sub[sub["Expiry"] == ex].sort_values("Strike")
        fig = go.Figure()
        for kind, color in (("call", "#1f77b4"), ("put", "#d62728")):
            s = sub[sub["Type"] == kind]
            if len(s):
                fig.add_trace(go.Scatter(x=s["Strike"], y=s["IV"], mode="lines+markers", name=f"{kind} IV",
                                         line=dict(color=color)))
        fig.add_hline(y=hvs[tk] * 100, line_dash="dash", line_color="gray",
                      annotation_text=f"{P['vol_window']}d historical vol")
        fig.add_vline(x=spots[tk], line_dash="dot", line_color="gray", annotation_text="spot")
        fig.update_layout(height=360, xaxis_title="Strike", yaxis_title="Implied vol (%)",
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")

# ---------- tab 2: replication ----------
with tab2:
    mode = st.radio("Option", ["From screener results", "Manual"], horizontal=True)
    if mode == "From screener results" and not df.empty:
        labels = (df["Ticker"] + " " + df["Type"] + " " + df["Expiry"] + " K=" +
                  df["Strike"].map("{:.2f}".format)).tolist()
        pick = st.selectbox("Pick an option", labels)
        row = df.iloc[labels.index(pick)]
        S0, K, kind, T = float(row["Spot"]), float(row["Strike"]), row["Type"], int(row["Days"]) / 365
        vol_src = st.radio("Volatility for the model", ["Historical", "Implied (market)"], horizontal=True)
        sigma = row["HV"] / 100 if vol_src == "Historical" else (row["IV"] / 100 if pd.notna(row["IV"]) else row["HV"] / 100)
        market = float(row["Mid"])
    else:
        m1, m2, m3, m4, m5 = st.columns(5)
        S0 = m1.number_input("Spot", 0.01, 100000.0, 100.0)
        K = m2.number_input("Strike", 0.01, 100000.0, 100.0)
        kind = m3.selectbox("Type", ["call", "put"])
        T = m4.number_input("Days to expiry", 1, 1000, 90) / 365
        sigma = m5.number_input("Volatility (%)", 1.0, 300.0, 25.0) / 100
        market = None

    rep = pricing.replication(S0, K, T, P["r"], P["q"], sigma, kind)
    a, b, c, d = st.columns(4)
    a.metric("Model value", f"${rep['price']:.2f}")
    a.caption(f"Market mid: ${market:.2f}" if market else "")
    b.metric("Shares to hold", f"{rep['shares']:+.3f}")
    c.metric("Bond / cash", f"{rep['bond']:+.2f}", help="Positive = lend, negative = borrow at the risk-free rate")
    d.metric("Replication cost", f"${rep['shares'] * S0 + rep['bond']:.2f}")
    if market:
        gap = rep["price"] - market
        if abs(gap) / market * 100 > P["thr"]:
            action = "buy the option and short the replicating portfolio" if gap > 0 \
                else "sell the option and hold the replicating portfolio"
            st.info(f"Model says the option is worth ${gap:+.2f} vs the market. In theory: {action}. "
                    "Check spread, volatility input and earnings before reading anything into this.")

    xs = np.linspace(0.6 * S0, 1.4 * S0, 120)
    now = [pricing.bs_price(x, K, T, P["r"], P["q"], sigma, kind) for x in xs]
    payoff = [pricing.intrinsic(x, K, kind) for x in xs]
    line = rep["shares"] * xs + rep["bond"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=now, name="Option value today", line=dict(color="#1f77b4", width=3)))
    fig.add_trace(go.Scatter(x=xs, y=line, name="Replicating portfolio (shares + bond)",
                             line=dict(color="#ff7f0e", dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=payoff, name="Payoff at expiry", line=dict(color="gray", dash="dot")))
    fig.add_vline(x=S0, line_dash="dot", line_color="lightgray")
    fig.update_layout(height=380, xaxis_title="Stock price", yaxis_title="Value ($)",
                      yaxis_range=[min(0, min(line)), max(now) * 1.1],
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    st.caption("The portfolio line touches the option curve at today's price. Away from it they diverge "
               "(that's gamma), which is why the hedge has to be rebalanced.")

    st.subheader("Hedge simulation")
    sc1, sc2 = st.columns(2)
    n_reb = sc1.slider("Rebalances over option life", 1, 100, 10)
    seed = sc2.number_input("Random seed (new price path)", 0, 10000, 1)
    n_steps = max(int(round(T * 252)), 10)
    sim = pricing.simulate_hedge(S0, K, T, P["r"], P["q"], sigma, kind, n_steps, n_reb, int(seed))
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=sim["t"] * 365, y=sim["option"], name="Option value", line=dict(width=3)))
    fig2.add_trace(go.Scatter(x=sim["t"] * 365, y=sim["portfolio"], name="Replicating portfolio",
                              line=dict(dash="dash")))
    fig2.update_layout(height=320, xaxis_title="Days", yaxis_title="Value ($)",
                       margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig2, width="stretch")
    err = sim["portfolio"][-1] - sim["option"][-1]
    st.metric("Tracking error at expiry", f"${err:+.2f}",
              f"{err / max(rep['price'], 1e-9) * 100:+.1f}% of premium", delta_color="off")
    st.caption("More rebalances give a tighter match. This ignores transaction costs and assumes constant "
               "volatility and continuous trading.")

# ---------- tab 3: explanation ----------
with tab3:
    st.markdown("""
**What the screener does**
1. Pulls each stock's price history and computes historical volatility over your chosen window.
2. Pulls the option chain, drops illiquid contracts (low open interest, wide spreads).
3. Prices every option with Black-Scholes-Merton using that volatility, and compares it with the market mid.
4. Solves for implied volatility so you can compare market IV with realized vol.

**Replicating portfolio.** A call equals `N(d1)` shares (the delta) plus a loan of `K e^(-rT) N(d2)`.
A put equals a short position of `N(-d1)` shares plus a deposit of `K e^(-rT) N(-d2)`.
The cost of that portfolio is the option's model value. If the market price differs, there is a
(model-based) mispricing.

**Limits to keep in mind**
- Black-Scholes assumes constant volatility, European exercise and no transaction costs.
  US single-stock options are American, so deep ITM puts and calls on dividend payers can differ.
- Historical volatility is a backward-looking guess. A gap often reflects expected events (earnings), not mispricing.
- Free Yahoo data is delayed and can be incomplete. Use it for learning, not trading.
""")
