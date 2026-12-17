"""Option Lab: option pricing, replication, and futures hedging of a stock portfolio."""
import os
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import hedge
import pricing

st.set_page_config(page_title="Option Lab", page_icon="📈", layout="wide")

NAVY, TEAL, SLATE, GREEN, RED, AMBER = "#1e3a8a", "#0f766e", "#94a3b8", "#15803d", "#b91c1c", "#b45309"
POPULAR = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "XOM", "LNG", "DELL", "SPY"]
DEMO_DEFAULT = os.environ.get("OPTIONLAB_DEMO") == "1"
CHART = dict(margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", font=dict(color="#0f172a"))

st.markdown("""
<style>
.block-container{padding-top:4rem;max-width:1250px;}
.hero{background:#0f172a;border-radius:10px;padding:18px 24px;margin-bottom:14px;}
.hero h1{color:#f8fafc;font-size:1.6rem;font-weight:700;margin:0;padding:0;letter-spacing:-.01em;}
.hero p{color:#94a3b8;margin:4px 0 0 0;font-size:.95rem;}
.card{background:#fff;border:1px solid #e2e8f0;border-left:4px solid var(--c);border-radius:8px;
      padding:11px 14px;margin-bottom:10px;color:#0f172a;line-height:1.35;}
.card .t{font-size:.72rem;text-transform:uppercase;letter-spacing:.05em;color:#64748b;font-weight:600;}
.card .b{font-size:1.25rem;font-weight:700;margin:2px 0;}
.card .s{font-size:.85rem;color:#475569;}
.green{--c:#15803d}.red{--c:#b91c1c}.blue{--c:#1e3a8a}.gray{--c:#94a3b8}.amber{--c:#b45309}.teal{--c:#0f766e}
h3, h5{letter-spacing:-.01em;}
</style>
""", unsafe_allow_html=True)


def usd(x):
    return f"&#36;{x:,.2f}"  # HTML entity so Streamlit doesn't read $...$ as math


def usd0(x):
    return f"&#36;{x:,.0f}"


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


@st.cache_data(ttl=900, show_spinner=False)
def get_prices(tickers, period, demo):
    if demo:
        n = {"1y": 252, "2y": 504, "5y": 1260}[period]
        return data.demo_prices(list(tickers), n)
    return data.live_prices(tickers, period)


@st.cache_data(ttl=900, show_spinner=False)
def get_series(sym, period, demo):
    if demo:
        return data.demo_series(sym, {"1y": 252, "2y": 504, "5y": 1260}[period])
    return data.live_series(sym, period)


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
         f"Model value {usd(r['Model'])} ({r['Gap %']:+.0f}% vs market)")


# ---------- header + sidebar ----------
st.markdown('<div class="hero"><h1>Option Lab</h1>'
            '<p>Option pricing, replication, and futures hedging, explained in plain terms.</p></div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.markdown("#### Option screener settings")
    with st.form("screen_form"):
        picked = st.multiselect("Stocks", POPULAR, default=["AAPL", "MSFT", "LNG"])
        extra = st.text_input("Other tickers (comma-separated)", "")
        kinds = st.multiselect("Option type", ["call", "put"], default=["call", "put"],
                               help="Call: gains if the stock rises. Put: gains if it falls.")
        days = st.slider("Days until expiry", 5, 365, (20, 90))
        with st.expander("Advanced settings"):
            max_exp = st.slider("Expiration dates per stock", 1, 4, 2)
            money = st.slider("Strike / stock price", 0.7, 1.3, (0.9, 1.1), 0.01,
                              help="1.00 = strike equals today's stock price.")
            min_oi = st.number_input("Minimum open interest", 0, 100000, 50, 10,
                                     help="Skips thinly traded options.")
            max_spread = st.slider("Maximum bid-ask spread (% of price)", 1, 50, 15)
            vol_window = st.select_slider("Volatility look-back (trading days)", [20, 30, 60, 90, 180], 30)
            r = st.number_input("Risk-free rate (%)", 0.0, 15.0, 4.0, 0.1) / 100
            q = st.number_input("Dividend yield (%)", 0.0, 15.0, 0.0, 0.1) / 100
            thr = st.slider("Flag gaps larger than (%)", 1, 30, 5)
            demo = st.checkbox("Use demo data (synthetic, works offline)", value=DEMO_DEFAULT,
                               help="Use this if Yahoo Finance is slow or rate-limited. Also applies to the Portfolio hedge tab.")
        submitted = st.form_submit_button("Run", type="primary", width="stretch")

tickers = list(dict.fromkeys(picked + [t.strip().upper() for t in extra.split(",") if t.strip()]))
params = dict(tickers=tickers, demo=demo, kinds=kinds, days=days, max_exp=max_exp, money=money,
              min_oi=min_oi, max_spread=max_spread, vol_window=vol_window, r=r, q=q, thr=thr)

APP_VERSION = "4"  # bump when result columns change, so open sessions re-run instead of using stale results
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

tab1, tab2, tab3, tab4 = st.tabs(["Option screener", "Replication", "Portfolio hedge", "About"])

# ---------- tab 1: screener ----------
with tab1:
    if df.empty:
        st.info("No options passed the filters. Open Advanced settings and loosen the filters, or widen the dates.")
    else:
        n_c, n_e, n_f = (int((df["Signal"] == s).sum()) for s in ("Cheap", "Expensive", "Fair"))
        st.markdown(f"**{len(df)}** options on **{df['Ticker'].nunique()}** stock(s): "
                    f":green[**{n_c}** cheap], :red[**{n_e}** expensive], **{n_f}** fair.")
        st.caption("Cheap: the market charges less than the model value. Expensive: it charges more. "
                   "A gap is a question to investigate, not a trade signal.")

        names = sorted(df["Ticker"].unique())
        cols = st.columns(min(len(names), 4))
        for i, tkr in enumerate(names):
            iv = df.loc[df["Ticker"] == tkr, "IV"].median()
            hv = hvs[tkr] * 100
            if pd.isna(iv):
                color, verdict, sub = "gray", "No data", "Implied volatility could not be computed."
            else:
                diff = hv - iv
                color = "green" if diff > 1 else "red" if diff < -1 else "gray"
                verdict = "Options look cheap" if diff > 1 else "Options look expensive" if diff < -1 else "Options look fair"
                sub = f"Market implies {iv:.0f}% volatility; the stock realized {hv:.0f}%."
            with cols[i % len(cols)]:
                card(color, f"{tkr} · {usd(spots[tkr])}", verdict, sub)

        left, right = st.columns(2)
        with left:
            st.markdown("##### Cheapest vs model")
            top = df[df["Signal"] == "Cheap"].nlargest(3, "Gap %")
            if top.empty:
                card("gray", "None", "-", "")
            for _, row in top.iterrows():
                opt_card("green", row)
        with right:
            st.markdown("##### Most expensive vs model")
            top = df[df["Signal"] == "Expensive"].nsmallest(3, "Gap %")
            if top.empty:
                card("gray", "None", "-", "")
            for _, row in top.iterrows():
                opt_card("red", row)

        st.markdown("##### All options")
        c1, c2 = st.columns([3, 1])
        view = c1.radio("Show", ["All", "Cheap", "Expensive", "Fair"], horizontal=True, label_visibility="collapsed")
        detail = c2.toggle("Show all columns", value=False)
        show = df if view == "All" else df[df["Signal"] == view]
        show = show.reindex(show["Gap %"].abs().sort_values(ascending=False).index)
        simple = {"Ticker": "Stock", "Type": "Type", "Expiry": "Expires", "Strike": "Strike", "Mid": "Market price",
                  "Model": "Model value", "Gap %": "Gap vs market (%)",
                  "Gap/Delta": "(Model - market) / delta", "Signal": "Verdict"}
        full = dict(simple, **{c: c for c in ["Days", "Spot", "Moneyness", "Bid", "Ask", "Spread %", "Gap $", "IV",
                                              "HV", "IV-HV", "Delta", "Volume", "OI", "Earnings before expiry"]})
        cmap = full if detail else simple
        out = show[[c for c in cmap if c in show.columns]].rename(columns=cmap)
        gcol, thr_ = simple["Gap %"], P["thr"]

        def gap_color(v):
            return ("background-color:#dcfce7;color:#14532d" if v > thr_ else
                    "background-color:#fee2e2;color:#7f1d1d" if v < -thr_ else "")

        def verdict_color(v):
            return {"Cheap": "color:#15803d;font-weight:700", "Expensive": "color:#b91c1c;font-weight:700"}.get(v, "")

        fmt = {"Strike": "{:.2f}", "Market price": "{:.2f}", "Model value": "{:.2f}", gcol: "{:+.1f}",
               "(Model - market) / delta": "{:+.2f}", "Spot": "{:.2f}", "Moneyness": "{:.3f}", "Bid": "{:.2f}",
               "Ask": "{:.2f}", "Spread %": "{:.1f}", "Gap $": "{:+.2f}", "IV": "{:.1f}", "HV": "{:.1f}",
               "IV-HV": "{:+.1f}", "Delta": "{:.3f}"}
        sty = out.style.format({k: v for k, v in fmt.items() if k in out.columns})
        sty = (sty.map if hasattr(sty, "map") else sty.applymap)(gap_color, subset=[gcol])
        sty = (sty.map if hasattr(sty, "map") else sty.applymap)(verdict_color, subset=["Verdict"])
        st.dataframe(sty, width="stretch", hide_index=True, height=380)
        st.download_button("Download results (CSV)", show.to_csv(index=False), "option_screen.csv", "text/csv")

        with st.expander("Glossary"):
            st.markdown(
                "- **Market price**: midpoint of the bid and ask quotes.\n"
                "- **Model value**: Black-Scholes value using the stock's recent realized volatility.\n"
                "- **Gap vs market**: (model - market) / market. Positive means the market is cheaper than the model.\n"
                "- **IV / HV**: implied volatility priced by the market / historical volatility the stock delivered.\n"
                "- **Delta**: how many shares the option behaves like.\n"
                "- **(Model - market) / delta**: the gap in dollars divided by delta, i.e. the stock move that would "
                "close the gap. Positive on a call means the market prices it as if the stock were that much lower.\n"
                "- **Open interest**: number of outstanding contracts. Low numbers mean unreliable prices.")

        with st.expander("Volatility smile"):
            s1, s2 = st.columns(2)
            tk = s1.selectbox("Stock", names)
            sub = df[df["Ticker"] == tk]
            ex = s2.selectbox("Expiry", sorted(sub["Expiry"].unique()))
            sub = sub[sub["Expiry"] == ex].sort_values("Strike")
            fig = go.Figure()
            for kind, color in (("call", NAVY), ("put", TEAL)):
                s = sub[sub["Type"] == kind]
                if len(s):
                    fig.add_trace(go.Scatter(x=s["Strike"], y=s["IV"], mode="lines+markers", name=f"{kind}s",
                                             line=dict(color=color, width=2.5)))
            fig.add_hline(y=hvs[tk] * 100, line_dash="dash", line_color=SLATE, annotation_text="realized volatility")
            fig.add_vline(x=spots[tk], line_dash="dot", line_color=SLATE, annotation_text="stock price")
            fig.update_layout(height=320, xaxis_title="Strike", yaxis_title="Implied volatility (%)", **CHART)
            st.plotly_chart(fig, width="stretch")

# ---------- tab 2: replication ----------
with tab2:
    st.markdown("Any option can be copied with **a number of shares plus a loan or deposit**. "
                "The cost of that mix is the option's model value.")
    mode = st.radio("Option", ["From the screener", "Enter manually"], horizontal=True)
    market, tkr_name = None, "the stock"
    if mode == "From the screener" and not df.empty:
        ranked = df.reindex(df["Gap %"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        labels = [opt_label(r) for _, r in ranked.iterrows()]
        pick = st.selectbox("Option (largest gaps first)", labels)
        row = ranked.iloc[labels.index(pick)]
        S0, K, kind, T = float(row["Spot"]), float(row["Strike"]), row["Type"], int(row["Days"]) / 365
        vol_src = st.radio("Volatility used", ["Realized volatility", "Market-implied volatility"], horizontal=True)
        sigma = row["HV"] / 100 if vol_src.startswith("Realized") or pd.isna(row["IV"]) else row["IV"] / 100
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
        card("blue", "1. Stock leg", f"{'Buy' if sh >= 0 else 'Short'} {abs(sh):.3f} shares",
             f"{tkr_name}: {usd(abs(sh * S0))} {'paid' if sh >= 0 else 'received'}")
    with b:
        card("amber", "2. Cash leg", f"{'Borrow' if bond < 0 else 'Lend'} {usd(abs(bond))}", "at the risk-free rate")
    with c:
        card("teal", "3. Total = model value", usd(rep["price"]), f"Cost of copying the {kind}")
    if market:
        gap_pct = (rep["price"] - market) / market * 100
        if gap_pct > P["thr"]:
            card("green", "Market check", f"Market charges {usd(market)}: cheap",
                 f"The copy costs {usd(rep['price'])}, {gap_pct:.0f}% more than the market charges for the option.")
        elif gap_pct < -P["thr"]:
            card("red", "Market check", f"Market charges {usd(market)}: expensive",
                 f"The copy costs {usd(rep['price'])}, {abs(gap_pct):.0f}% less than the market charges for the option.")
        else:
            card("gray", "Market check", f"Market charges {usd(market)}: fair",
                 f"Within {P['thr']}% of the model value of {usd(rep['price'])}.")
        if abs(sh) >= 0.05:
            eq = (rep["price"] - market) / sh
            card("gray", "Gap / delta", f"{usd(abs(eq))} {'lower' if eq > 0 else 'higher'}",
                 f"The market prices this option as if {tkr_name} were {usd(S0 - eq)} instead of {usd(S0)}.")

    xs = np.linspace(0.6 * S0, 1.4 * S0, 120)
    now = [pricing.bs_price(x, K, T, P["r"], P["q"], sigma, kind) for x in xs]
    payoff = [pricing.intrinsic(x, K, kind) for x in xs]
    line = sh * xs + bond
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=now, name="Option value today", line=dict(color=NAVY, width=3.5)))
    fig.add_trace(go.Scatter(x=xs, y=line, name="Stock + cash copy", line=dict(color=TEAL, width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=xs, y=payoff, name="Value at expiry", line=dict(color=SLATE, dash="dot")))
    fig.add_vline(x=S0, line_dash="dot", line_color=SLATE, annotation_text="today's price")
    fig.update_layout(height=340, xaxis_title="Stock price", yaxis_title="Value ($)",
                      yaxis_range=[min(0, min(line)), max(now) * 1.1], legend=dict(orientation="h", y=-0.22), **CHART)
    st.plotly_chart(fig, width="stretch")
    st.caption("The copy matches the option at today's price. As the stock moves the two drift apart, "
               "so the copy has to be adjusted (rebalanced).")

    st.markdown("##### Rebalancing simulation")
    sc1, sc2 = st.columns(2)
    n_reb = sc1.slider("Adjustments over the option's life", 1, 100, 10)
    seed = sc2.number_input("Random price path", 0, 10000, 1)
    n_steps = max(int(round(T * 252)), 10)
    sim = pricing.simulate_hedge(S0, K, T, P["r"], P["q"], sigma, kind, n_steps, n_reb, int(seed))
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=sim["t"] * 365, y=sim["option"], name="Option value", line=dict(color=NAVY, width=3.5)))
    fig2.add_trace(go.Scatter(x=sim["t"] * 365, y=sim["portfolio"], name="Replicating portfolio",
                              line=dict(color=TEAL, width=2.5, dash="dash")))
    fig2.update_layout(height=290, xaxis_title="Days from now", yaxis_title="Value ($)",
                       legend=dict(orientation="h", y=-0.25), **CHART)
    st.plotly_chart(fig2, width="stretch")
    err = sim["portfolio"][-1] - sim["option"][-1]
    pct = err / max(rep["price"], 1e-9) * 100
    card("green" if abs(pct) < 15 else "amber", "Tracking error at expiry",
         f"{'+' if err >= 0 else '-'}{usd(abs(err))} ({pct:+.0f}% of option value)",
         "More frequent adjustments shrink the error. Ignores trading costs and assumes constant volatility.")

# ---------- tab 3: portfolio hedge ----------
with tab3:
    st.markdown("Index futures can remove the **market** part of a stock portfolio's risk. "
                "Enter your holdings to see how many contracts that takes and what remains.")
    demo_mode = P["demo"]
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("##### Holdings")
        hold = st.data_editor(
            pd.DataFrame({"Ticker": ["AAPL", "MSFT", "LNG"], "Value ($)": [40000.0, 30000.0, 30000.0]}),
            num_rows="dynamic", hide_index=True, width="stretch", key="holdings",
            column_config={"Value ($)": st.column_config.NumberColumn(min_value=0.0, format="%.0f")})
    with right:
        st.markdown("##### Hedge")
        ckey = st.selectbox("Futures contract", list(hedge.CONTRACTS),
                            format_func=lambda k: f"{k} · {hedge.CONTRACTS[k]['name']} (multiplier {hedge.CONTRACTS[k]['mult']:g})")
        hedge_pct = st.slider("Share of market risk to hedge", 0, 100, 100, 5, format="%d%%") / 100
        period = st.selectbox("History used", ["1y", "2y", "5y"], index=1)

    hold = hold.dropna()
    hold["Ticker"] = hold["Ticker"].astype(str).str.strip().str.upper()
    hold = hold[(hold["Ticker"] != "") & (hold["Value ($)"] > 0)].groupby("Ticker", as_index=False).sum()
    spec = hedge.CONTRACTS[ckey]

    if hold.empty:
        st.info("Add at least one holding with a positive value.")
    else:
        try:
            with st.spinner("Loading prices..."):
                px = get_prices(tuple(hold["Ticker"]), period, demo_mode)
                etf = get_series(spec["etf"], period, demo_mode)
                try:
                    fut = get_series(spec["fut"], period, demo_mode)
                except Exception:
                    fut = None
            missing = [t for t in hold["Ticker"] if t not in px.columns]
            if missing:
                st.warning(f"No price data for: {', '.join(missing)}. They were left out.")
            values = hold.set_index("Ticker")["Value ($)"].reindex(px.columns).dropna()
            px = px[values.index]
            V = float(values.sum())
            rp = hedge.portfolio_returns(px, values)
            res = hedge.analyze(rp, etf.pct_change().dropna(),
                                fut.pct_change().dropna() if fut is not None else None,
                                V, float(fut.iloc[-1]) if fut is not None else float(etf.iloc[-1]) * 10,
                                spec["mult"], hedge_pct)
        except Exception as ex:
            st.error(f"Could not run the hedge analysis: {ex}")
            st.stop()

        if fut is None:
            st.warning("Futures prices were unavailable, so the index ETF stands in for the futures in the simulation.")

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            card("blue", "Portfolio value", usd0(V), f"{len(values)} holdings")
        with k2:
            card("blue", f"Beta to {spec['index']}", f"{res['beta']:.2f}",
                 f"A 1% market move shifts the portfolio about {res['beta']:.2f}%")
        with k3:
            card("teal", "Futures to short", f"{res['n_used']} {ckey}",
                 f"Exact {res['n_exact']:.2f} · notional {usd0(res['hedged_notional'])}")
        with k4:
            card("green", "Volatility reduction", f"{res['vol_cut'] * 100:.0f}%",
                 f"{res['vol'][0] * 100:.1f}% to {res['vol'][1] * 100:.1f}% annualized")
        if res["n_used"] == 0 and hedge_pct > 0:
            card("amber", "Portfolio too small for this contract",
                 f"One {ckey} covers {usd0(res['notional'])} of index exposure",
                 "Try a micro contract (MES, MNQ, M2K, MYM), or increase the portfolio value.")

        c1, c2 = st.columns([1, 1.6])
        with c1:
            st.markdown("##### Where the risk comes from")
            fig = go.Figure()
            fig.add_trace(go.Bar(y=[""], x=[res["r2"] * 100], orientation="h", name="Market (hedgeable)",
                                 marker_color=NAVY, text=[f"{res['r2'] * 100:.0f}%"], textposition="inside"))
            fig.add_trace(go.Bar(y=[""], x=[(1 - res["r2"]) * 100], orientation="h", name="Stock-specific (remains)",
                                 marker_color=SLATE, text=[f"{(1 - res['r2']) * 100:.0f}%"], textposition="inside"))
            fig.update_layout(barmode="stack", height=170, xaxis=dict(range=[0, 100], ticksuffix="%"),
                              legend=dict(orientation="h", y=1.5, x=0), **CHART)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Share of portfolio variance. Futures remove the market share. The stock-specific share "
                       f"(about {res['resid_vol'] * 100:.1f}% annual volatility) stays.")
        with c2:
            st.markdown("##### Cumulative return")
            unh, hed = res["cum"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=unh.index, y=unh * 100, name="Unhedged", line=dict(color=NAVY, width=2.5)))
            fig.add_trace(go.Scatter(x=hed.index, y=hed * 100, name="Hedged", line=dict(color=TEAL, width=2.5)))
            fig.update_layout(height=250, yaxis_title="Return (%)", legend=dict(orientation="h", y=-0.2), **CHART)
            st.plotly_chart(fig, width="stretch")

        s1, s2 = st.columns(2)
        with s1:
            st.markdown("##### Risk statistics")
            tbl = pd.DataFrame({
                "Unhedged": [f"{res['vol'][0] * 100:.1f}%", f"{res['mdd'][0] * 100:.1f}%",
                             f"{res['worst'][0] * 100:.1f}%", f"{res['total'][0] * 100:+.1f}%"],
                "Hedged": [f"{res['vol'][1] * 100:.1f}%", f"{res['mdd'][1] * 100:.1f}%",
                           f"{res['worst'][1] * 100:.1f}%", f"{res['total'][1] * 100:+.1f}%"],
            }, index=["Annualized volatility", "Max drawdown", "Worst day", "Total return (period)"])
            st.dataframe(tbl, width="stretch")
        with s2:
            st.markdown("##### Stress test: market moves")
            stt = hedge.stress(res["beta"], V, res["n_used"], res["notional"])
            stt_fmt = stt.copy()
            stt_fmt["Market move"] = stt_fmt["Market move"].map("{:+.0%}".format)
            for c in ("Portfolio P&L", "Futures P&L", "Net P&L"):
                stt_fmt[c] = stt_fmt[c].map("{:+,.0f}".format)
            st.dataframe(stt_fmt, width="stretch", hide_index=True)

        st.markdown("##### What futures do not remove")
        basis = f"{res['basis_te'] * 100:.1f}%" if not np.isnan(res["basis_te"]) else "n/a"
        st.markdown(
            f"- **Stock-specific risk**: about {res['resid_vol'] * 100:.1f}% annualized volatility remains.\n"
            f"- **Basis and tracking risk**: futures and the index ETF differ by about {basis} annualized "
            "(carry, dividends, timing differences between futures and stock closes).\n"
            "- **Beta changes**: beta is estimated from history and can shift, so hedges need periodic review.\n"
            "- **Rolling and margin**: contracts expire quarterly and are marked to market daily, which needs cash.\n"
            "- **Sector mismatch**: a tech-heavy portfolio hedged with S&P futures leaves sector risk. Consider Nasdaq-100 futures.")
        with st.expander("How this connects to portable alpha"):
            st.markdown(
                "Portable alpha separates **beta** (market exposure) from **alpha** (skill-based return). "
                "Shorting index futures strips the beta out of a portfolio, as above. Going long index futures "
                "does the reverse: it adds market exposure cheaply, because only margin is tied up. "
                "A portable alpha strategy runs an alpha source (for example a market-neutral option strategy) "
                "and uses futures to put the desired beta back on top.")
        st.caption("Beta and risk figures are estimated from historical data in-sample. Educational use only, not investment advice.")

# ---------- tab 4: about ----------
with tab4:
    st.markdown("""
### What this tool does
Most option screeners rank contracts by implied vs. historical volatility, and data terminals such as
FactSet supply prices and Greeks. Option Lab sits on top of that kind of data and explains it.

| | Typical screener or data terminal | Option Lab |
|---|---|---|
| Is the option cheap or expensive? | Numbers and ranks to interpret | Plain-language verdict per option and per stock |
| What is the option made of? | Usually not shown | Stock + cash recipe for any option |
| Does the copy work? | Not shown | Rebalancing simulation |
| How do I cut market risk in a portfolio? | Separate tools | Beta, contract count and stress test in one view |

### Method
1. Measure each stock's realized volatility from price history.
2. Pull the option chain and drop thinly traded contracts.
3. Value each option with Black-Scholes-Merton and compare with the market price.
4. Replicate each option with shares and cash.
5. For a portfolio: estimate beta against an index ETF, size the futures position as beta x value / contract notional, and compare hedged and unhedged risk.

### Limits
- Black-Scholes assumes constant volatility, no trading costs and European exercise. US stock options can be exercised early.
- A pricing gap usually reflects an expected event (earnings, news), not free money.
- Betas and correlations come from history and are not guaranteed to hold.
- Free Yahoo data is delayed and can be incomplete. Educational use only, not investment advice.
""")
