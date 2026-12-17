"""Option Lab: see what an option is made of, and whether the market is charging too much for it."""
import os
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import pricing

st.set_page_config(page_title="Option Lab", page_icon="📈", layout="wide")

BLUE, ORANGE, GREEN, RED, GRAY = "#2563eb", "#f97316", "#16a34a", "#dc2626", "#64748b"
POPULAR = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "XOM", "LNG", "DELL", "SPY"]
DEMO_DEFAULT = os.environ.get("OPTIONLAB_DEMO") == "1"

st.markdown("""
<style>
.hero{background:linear-gradient(100deg,#2563eb 0%,#7c3aed 55%,#db2777 100%);border-radius:18px;padding:22px 26px;margin-bottom:12px;}
.hero h1{color:#fff;margin:0;padding:0;font-size:2.1rem;}
.hero p{color:#e0e7ff;margin:6px 0 0 0;font-size:1.05rem;}
.card{border-radius:14px;padding:14px 16px;margin-bottom:10px;line-height:1.35;}
.card .t{font-size:.85rem;font-weight:600;opacity:.85;}
.card .b{font-size:1.45rem;font-weight:800;}
.card .s{font-size:.9rem;}
.green{background:#dcfce7;color:#14532d;border:1px solid #86efac;}
.red{background:#fee2e2;color:#7f1d1d;border:1px solid #fca5a5;}
.blue{background:#dbeafe;color:#1e3a8a;border:1px solid #93c5fd;}
.gray{background:#f1f5f9;color:#334155;border:1px solid #cbd5e1;}
.amber{background:#fef3c7;color:#78350f;border:1px solid #fcd34d;}
.purple{background:#ede9fe;color:#4c1d95;border:1px solid #c4b5fd;}
</style>
""", unsafe_allow_html=True)


def usd(x):
    return f"&#36;{x:,.2f}"  # HTML entity so Streamlit doesn't read $...$ as math


def card(color, title, big, sub=""):
    st.markdown(f'<div class="card {color}"><div class="t">{title}</div><div class="b">{big}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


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
                        sig = "Cheap" if gap_pct > p["thr"] else "Expensive" if gap_pct < -p["thr"] else "Fair"
                        rep = pricing.replication(spot, o.strike, T, p["r"], p["q"], hv, kind)
                        rows.append({
                            "Ticker": tkr, "Type": kind, "Expiry": exp, "Days": days,
                            "Strike": float(o.strike), "Spot": spot, "Moneyness": moneyness,
                            "Bid": bid, "Ask": ask, "Mid": mid, "Spread %": spread,
                            "Model": model, "Gap $": gap, "Gap %": gap_pct,
                            "Gap/Delta": gap / rep["shares"] if abs(rep["shares"]) >= 0.05 else np.nan,
                            "IV": iv * 100, "HV": hv * 100, "IV-HV": (iv - hv) * 100,
                            "Delta": rep["shares"],
                            "Volume": int(o.volume) if pd.notna(o.volume) else 0,
                            "OI": oi, "Signal": sig,
                            "Earnings before expiry": bool(earn and today <= earn <= date.fromisoformat(exp)),
                        })
        except Exception as ex:  # keep going if one ticker fails
            errors.append(f"{tkr}: {ex}")
    return pd.DataFrame(rows), hvs, spots, errors


def opt_label(r):
    d = date.fromisoformat(r["Expiry"]).strftime("%b %d, %Y")
    return f"{r['Ticker']} {r['Type']} · {r['Strike']:g} strike · {d}"


def opt_card(color, r):
    card(color, opt_label(r), f"{usd(r['Mid'])} market price",
         f"Model value {usd(r['Model'])} · model is {r['Gap %']:+.0f}% vs the market price")


# ---------- header + sidebar ----------
st.markdown('<div class="hero"><h1>📈 Option Lab</h1>'
            '<p>See what an option is really made of, and whether the market is charging too much for it.</p></div>',
            unsafe_allow_html=True)

with st.sidebar:
    with st.form("screen_form"):
        st.markdown("### 1 · Pick stocks")
        picked = st.multiselect("Choose stocks", POPULAR, default=["AAPL", "MSFT", "LNG"])
        extra = st.text_input("Or type tickers (comma-separated)", "")
        st.markdown("### 2 · Pick options")
        kinds = st.multiselect("Type", ["call", "put"], default=["call", "put"],
                               help="Call: gains if the stock goes up. Put: gains if it goes down.")
        days = st.slider("Days until expiry", 5, 365, (20, 90))
        with st.expander("Advanced settings"):
            max_exp = st.slider("Expiration dates per stock", 1, 4, 2)
            money = st.slider("Strike / stock price", 0.7, 1.3, (0.9, 1.1), 0.01,
                              help="1.00 = strike equals today's stock price.")
            min_oi = st.number_input("Skip thinly traded options (min open interest)", 0, 100000, 50, 10)
            max_spread = st.slider("Skip options with a wide buy/sell gap (% of price)", 1, 50, 15)
            vol_window = st.select_slider("Look-back for the stock's real volatility (trading days)",
                                          [20, 30, 60, 90, 180], 30)
            r = st.number_input("Risk-free interest rate (%)", 0.0, 15.0, 4.0, 0.1) / 100
            q = st.number_input("Dividend yield (%)", 0.0, 15.0, 0.0, 0.1) / 100
            thr = st.slider("Call it cheap/expensive if the gap is more than (%)", 1, 30, 5)
            demo = st.checkbox("Use demo data (synthetic, works offline)", value=DEMO_DEFAULT,
                               help="Use this if Yahoo Finance is slow or rate-limited.")
        submitted = st.form_submit_button("Run", type="primary", width="stretch")

tickers = list(dict.fromkeys(picked + [t.strip().upper() for t in extra.split(",") if t.strip()]))
params = dict(tickers=tickers, demo=demo, kinds=kinds, days=days, max_exp=max_exp, money=money,
              min_oi=min_oi, max_spread=max_spread, vol_window=vol_window, r=r, q=q, thr=thr)

APP_VERSION = "3"  # bump when result columns change, so open sessions re-run instead of using stale results
if submitted or "results" not in st.session_state or st.session_state.get("version") != APP_VERSION:
    if not tickers or not kinds:
        st.warning("Pick at least one stock and one option type.")
        st.stop()
    with st.spinner("Pricing options..."):
        st.session_state["results"] = run_screen(params)
        st.session_state["params"] = params
        st.session_state["version"] = APP_VERSION

df, hvs, spots, errors = st.session_state["results"]
P = st.session_state["params"]
for e in errors:
    st.warning(e)

tab1, tab2, tab3 = st.tabs(["🔍 Is it cheap?", "🧱 What it's made of", "💡 What's different"])

# ---------- tab 1 ----------
with tab1:
    if df.empty:
        st.info("No options passed the filters. Open Advanced settings and loosen the filters, or widen the dates.")
    else:
        n = len(df)
        n_c, n_e, n_f = (int((df["Signal"] == s).sum()) for s in ("Cheap", "Expensive", "Fair"))
        st.markdown(f"**Quick read:** we checked **{n}** options on **{df['Ticker'].nunique()}** stock(s). "
                    f"🟢 **{n_c}** look cheap, 🔴 **{n_e}** look expensive, ⚪ **{n_f}** look fairly priced.")
        st.caption("Cheap = the market charges less than our model says it's worth. Expensive = it charges more. "
                   "A gap is a question to investigate, not a trade signal.")

        # per-stock summary
        names = sorted(df["Ticker"].unique())
        cols = st.columns(min(len(names), 4))
        for i, tkr in enumerate(names):
            iv = df.loc[df["Ticker"] == tkr, "IV"].median()
            hv = hvs[tkr] * 100
            if pd.isna(iv):
                color, verdict, sub = "gray", "No data", "Could not compute implied volatility."
            else:
                diff = hv - iv
                color = "green" if diff > 1 else "red" if diff < -1 else "gray"
                verdict = "Options look CHEAP" if diff > 1 else "Options look EXPENSIVE" if diff < -1 else "Options look FAIR"
                sub = f"The market expects about <b>{iv:.0f}%</b> yearly swings. The stock actually moved <b>{hv:.0f}%</b>."
            with cols[i % len(cols)]:
                card(color, f"{tkr} · stock price {usd(spots[tkr])}", verdict, sub)

        # top picks
        left, right = st.columns(2)
        with left:
            st.markdown("##### 🟢 Cheapest vs the model")
            top = df[df["Signal"] == "Cheap"].nlargest(3, "Gap %")
            if top.empty:
                card("gray", "None right now", "-", "")
            for _, row in top.iterrows():
                opt_card("green", row)
        with right:
            st.markdown("##### 🔴 Most expensive vs the model")
            top = df[df["Signal"] == "Expensive"].nsmallest(3, "Gap %")
            if top.empty:
                card("gray", "None right now", "-", "")
            for _, row in top.iterrows():
                opt_card("red", row)

        # table
        st.markdown("##### All options")
        c1, c2 = st.columns([3, 1])
        view = c1.radio("Show", ["All", "Cheap", "Expensive", "Fair"], horizontal=True, label_visibility="collapsed")
        detail = c2.toggle("Show all columns", value=False)
        show = df if view == "All" else df[df["Signal"] == view]
        show = show.reindex(show["Gap %"].abs().sort_values(ascending=False).index)
        simple = {"Ticker": "Stock", "Type": "Type", "Expiry": "Expires", "Strike": "Strike", "Mid": "Market price",
                  "Model": "Model value", "Gap %": "Cheap (+) / Expensive (-) %",
                  "Gap/Delta": "(Model - market) / delta", "Signal": "Verdict"}
        full = dict(simple, **{c: c for c in ["Days", "Spot", "Moneyness", "Bid", "Ask", "Spread %", "Gap $", "IV",
                                              "HV", "IV-HV", "Delta", "Volume", "OI", "Earnings before expiry"]})
        out = show[list(full if detail else simple)].rename(columns=full if detail else simple)
        gcol = simple["Gap %"]
        thr_ = P["thr"]

        def gap_color(v):
            return ("background-color:#bbf7d0;color:#14532d" if v > thr_ else
                    "background-color:#fecaca;color:#7f1d1d" if v < -thr_ else "")

        def verdict_color(v):
            return {"Cheap": "background-color:#86efac;color:#14532d;font-weight:700",
                    "Expensive": "background-color:#fca5a5;color:#7f1d1d;font-weight:700"}.get(v, "")

        fmt = {"Strike": "{:.2f}", "Market price": "{:.2f}", "Model value": "{:.2f}", gcol: "{:+.1f}", "(Model - market) / delta": "{:+.2f}", "Spot": "{:.2f}",
               "Moneyness": "{:.3f}", "Bid": "{:.2f}", "Ask": "{:.2f}", "Spread %": "{:.1f}", "Gap $": "{:+.2f}",
               "IV": "{:.1f}", "HV": "{:.1f}", "IV-HV": "{:+.1f}", "Delta": "{:.3f}"}
        sty = out.style.format({k: v for k, v in fmt.items() if k in out.columns})
        mapper = sty.map if hasattr(sty, "map") else sty.applymap
        sty = mapper(gap_color, subset=[gcol])
        sty = (sty.map if hasattr(sty, "map") else sty.applymap)(verdict_color, subset=["Verdict"])
        st.dataframe(sty, width="stretch", hide_index=True, height=380)
        st.download_button("Download results (CSV)", show.to_csv(index=False), "option_screen.csv", "text/csv")

        with st.expander("📖 What do these words mean?"):
            st.markdown(
                "- **Market price**: what the option costs right now (midpoint of buy and sell quotes).\n"
                "- **Model value**: what the Black-Scholes formula says it should cost, using the stock's recent real volatility.\n"
                "- **Volatility**: how much the stock swings per year. Higher volatility makes options pricier.\n"
                "- **IV (implied volatility)**: the volatility the market is pricing in. **HV**: what the stock actually did.\n"
                "- **Delta**: how many shares the option behaves like. Delta 0.5 means it moves like 0.5 shares.\n"
                "- **(Model - market) / delta**: the pricing gap in dollars divided by delta. It says how many dollars the "
                "stock would have to move for the market price to match the model. Positive on a call = the market "
                "prices it as if the stock were that much lower.\n"
                "- **Open interest**: how many contracts exist. Low numbers mean thin trading and unreliable prices.")

        with st.expander("📉 Advanced: volatility smile"):
            s1, s2 = st.columns(2)
            tk = s1.selectbox("Stock", names)
            sub = df[df["Ticker"] == tk]
            ex = s2.selectbox("Expiry", sorted(sub["Expiry"].unique()))
            sub = sub[sub["Expiry"] == ex].sort_values("Strike")
            fig = go.Figure()
            for kind, color in (("call", BLUE), ("put", ORANGE)):
                s = sub[sub["Type"] == kind]
                if len(s):
                    fig.add_trace(go.Scatter(x=s["Strike"], y=s["IV"], mode="lines+markers", name=f"{kind}s",
                                             line=dict(color=color, width=3)))
            fig.add_hline(y=hvs[tk] * 100, line_dash="dash", line_color=GRAY,
                          annotation_text="stock's real volatility")
            fig.add_vline(x=spots[tk], line_dash="dot", line_color=GRAY, annotation_text="stock price")
            fig.update_layout(height=340, xaxis_title="Strike", yaxis_title="Market-implied volatility (%)",
                              margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, width="stretch")

# ---------- tab 2 ----------
with tab2:
    st.markdown("Any option can be copied with **some shares of the stock plus a loan or deposit**. "
                "What that mix costs is the option's fair value.")
    mode = st.radio("Option", ["From the results", "Type my own"], horizontal=True)
    market = None
    tkr_name = "the stock"
    if mode == "From the results" and not df.empty:
        ranked = df.reindex(df["Gap %"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        labels = [opt_label(r) for _, r in ranked.iterrows()]
        pick = st.selectbox("Pick an option (biggest gaps first)", labels)
        row = ranked.iloc[labels.index(pick)]
        S0, K, kind, T = float(row["Spot"]), float(row["Strike"]), row["Type"], int(row["Days"]) / 365
        vol_src = st.radio("Volatility used", ["Stock's real volatility", "Market-implied volatility"], horizontal=True)
        sigma = row["HV"] / 100 if vol_src.startswith("Stock") or pd.isna(row["IV"]) else row["IV"] / 100
        market, tkr_name = float(row["Mid"]), row["Ticker"]
    else:
        m1, m2, m3, m4, m5 = st.columns(5)
        S0 = m1.number_input("Stock price", 0.01, 100000.0, 100.0)
        K = m2.number_input("Strike", 0.01, 100000.0, 100.0)
        kind = m3.selectbox("Type", ["call", "put"])
        T = m4.number_input("Days to expiry", 1, 1000, 90) / 365
        sigma = m5.number_input("Volatility (%)", 1.0, 300.0, 25.0) / 100

    rep = pricing.replication(S0, K, T, P["r"], P["q"], sigma, kind)
    sh, bond = rep["shares"], rep["bond"]
    a, b, c = st.columns(3)
    with a:
        card("blue", "① The stock leg",
             f"{'Buy' if sh >= 0 else 'Short-sell'} {abs(sh):.3f} shares",
             f"of {tkr_name}: {usd(abs(sh * S0))} {'paid' if sh >= 0 else 'received'}")
    with b:
        card("amber", "② The cash leg",
             f"{'Borrow' if bond < 0 else 'Lend'} {usd(abs(bond))}",
             "at the risk-free rate")
    with c:
        card("purple", "③ Total = model value", usd(rep["price"]),
             f"{'Both legs together' if bond < 0 else 'Net of both legs'} copy the {kind}")
    if market:
        gap_pct = (rep["price"] - market) / market * 100
        if gap_pct > P["thr"]:
            card("green", "Market check", f"Market charges {usd(market)}: CHEAP",
                 f"The stock + cash copy costs {usd(rep['price'])}, which is {gap_pct:.0f}% more than the market charges for the option.")
        elif gap_pct < -P["thr"]:
            card("red", "Market check", f"Market charges {usd(market)}: EXPENSIVE",
                 f"The stock + cash copy costs only {usd(rep['price'])}, which is {abs(gap_pct):.0f}% less than the market charges for the option.")
        else:
            card("gray", "Market check", f"Market charges {usd(market)}: FAIR",
                 f"Within {P['thr']}% of the model value of {usd(rep['price'])}.")

    if market and abs(sh) >= 0.05:
        eq = (rep["price"] - market) / sh
        card("gray", "Gap ÷ delta: what the gap means in stock terms",
             f"{usd(abs(eq))} {'lower' if eq > 0 else 'higher'}",
             f"The market prices this option as if {tkr_name} were {usd(S0 - eq)} instead of {usd(S0)}.")

    xs = np.linspace(0.6 * S0, 1.4 * S0, 120)
    now = [pricing.bs_price(x, K, T, P["r"], P["q"], sigma, kind) for x in xs]
    payoff = [pricing.intrinsic(x, K, kind) for x in xs]
    line = sh * xs + bond
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=now, name="Option value today", line=dict(color=BLUE, width=4)))
    fig.add_trace(go.Scatter(x=xs, y=line, name="Stock + cash copy", line=dict(color=ORANGE, width=3, dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=payoff, name="Value at expiry", line=dict(color=GRAY, dash="dot")))
    fig.add_vline(x=S0, line_dash="dot", line_color=GRAY, annotation_text="today's price")
    fig.update_layout(height=360, xaxis_title="Stock price", yaxis_title="Value ($)",
                      yaxis_range=[min(0, min(line)), max(now) * 1.1],
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.22))
    st.plotly_chart(fig, width="stretch")
    st.caption("The copy matches the option at today's price. If the stock moves, the two drift apart, "
               "so the copy must be adjusted (rebalanced) as the stock moves.")

    st.markdown("##### Try it: keep the copy adjusted as the stock moves")
    sc1, sc2 = st.columns(2)
    n_reb = sc1.slider("How many times to adjust", 1, 100, 10)
    seed = sc2.number_input("New random price path", 0, 10000, 1)
    n_steps = max(int(round(T * 252)), 10)
    sim = pricing.simulate_hedge(S0, K, T, P["r"], P["q"], sigma, kind, n_steps, n_reb, int(seed))
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=sim["t"] * 365, y=sim["option"], name="Option value", line=dict(color=BLUE, width=4)))
    fig2.add_trace(go.Scatter(x=sim["t"] * 365, y=sim["portfolio"], name="Our copy",
                              line=dict(color=ORANGE, width=3, dash="dash")))
    fig2.update_layout(height=300, xaxis_title="Days from now", yaxis_title="Value ($)",
                       margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig2, width="stretch")
    err = sim["portfolio"][-1] - sim["option"][-1]
    pct = err / max(rep["price"], 1e-9) * 100
    good = abs(pct) < 15
    card("green" if good else "amber", "Copy vs real option at expiry",
         f"{'+' if err >= 0 else '-'}{usd(abs(err))} off ({pct:+.0f}% of the option's value)",
         "Adjust more often and the two lines get closer. Ignores trading costs and assumes steady volatility.")

# ---------- tab 3 ----------
with tab3:
    st.markdown("""
### Why Option Lab exists
Most option screeners rank contracts by implied vs. historical volatility, and data terminals such as
FactSet supply the prices and Greeks. **Option Lab sits on top of that kind of data and explains it.**

| | Typical screener or data terminal | Option Lab |
|---|---|---|
| Is it cheap or expensive? | Numbers and ranks to interpret | 🟢 / 🔴 verdicts in plain English |
| What is the option made of? | Usually not shown | Stock + cash recipe for any option |
| Does the copy really work? | Not shown | Simulation that re-adjusts the copy as the stock moves |
| Meant for | Traders | Learning and explaining (class projects, practicums) |

### Coming next
Futures hedging, basis risk, and a portable-alpha view: earn the option edge while holding market exposure through futures.

### How it works
1. Gets each stock's price history and measures its real volatility.
2. Gets the option chain and removes thinly traded options.
3. Prices every option with Black-Scholes-Merton and compares it with the market price.
4. Shows the shares-plus-cash portfolio that copies the option.

### Limits
- Black-Scholes assumes steady volatility, no trading costs, and European exercise. US stock options can be exercised early.
- A gap usually means the market expects something the stock's history doesn't show (earnings, news), not free money.
- Free Yahoo data is delayed and can be incomplete. Educational use only, not investment advice.
""")
