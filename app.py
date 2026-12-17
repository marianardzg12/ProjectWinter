"""Option Lab: option pricing, replication, and futures hedging of a stock portfolio."""
import os
from contextlib import contextmanager
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import hedge
import pricing

st.set_page_config(page_title="Option Lab", page_icon="📈", layout="wide")

NAVY, TEAL, SLATE = "#1e3a8a", "#0f766e", "#94a3b8"
POPULAR = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "JPM", "XOM", "LNG", "DELL", "SPY"]
DEMO_DEFAULT = os.environ.get("OPTIONLAB_DEMO") == "1"
APP_VERSION = "5"  # bump when result columns change, so open sessions re-run instead of using stale results
CHART = dict(margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white",
             font=dict(color="#0f172a"))
DEFAULT_PARAMS = dict(r=0.04, q=0.0, thr=5)

LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" width="190" height="36" viewBox="0 0 190 36">'
        '<rect x="0" y="6" width="24" height="24" rx="5" fill="#14b8a6"/>'
        '<path d="M5 24 L10 17 L14 21 L20 11" stroke="#0f172a" stroke-width="2.6" fill="none" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        '<text x="34" y="25" font-family="Arial, Helvetica, sans-serif" font-size="18" font-weight="700" '
        'letter-spacing="1.5" fill="#ffffff">OPTION LAB</text></svg>')
try:
    st.logo(LOGO, size="large")
except Exception:
    pass

st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"]{background:#eef2f7;}
header[data-testid="stHeader"]{background:#0f172a;}
header[data-testid="stHeader"] *{color:#e2e8f0;}
[data-testid="stAppDeployButton"], [data-testid="stToolbarActions"]{display:none;}
[data-testid="stForm"]{border:none;padding:0;}
.block-container{padding-top:5rem;padding-bottom:3rem;max-width:1250px;}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e2e8f0;}
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .ptitle),
div[data-testid="stVerticalBlockBorderWrapper"]:has(.ptitle){background:#fff;border-color:#dbe3ee;border-radius:10px;
    box-shadow:0 1px 3px rgba(15,23,42,.06);padding:14px 18px 10px 18px;}
.ptitle{font-size:.78rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:#334155;
    border-bottom:2px solid #0f766e;display:inline-block;padding-bottom:3px;margin-bottom:10px;}
.pagehead h1{font-size:1.65rem;font-weight:700;margin:0;padding:0;color:#0f172a;letter-spacing:-.01em;}
.pagehead p{color:#64748b;margin:2px 0 14px 0;font-size:.95rem;}
.hero{background:linear-gradient(120deg,#0f172a 0%,#1e3a8a 100%);border-radius:12px;padding:34px 36px;margin-bottom:14px;}
.hero h1{color:#f8fafc;font-size:2.2rem;font-weight:800;margin:0;padding:0;letter-spacing:-.02em;}
.hero p{color:#cbd5e1;margin:8px 0 0 0;font-size:1.05rem;max-width:720px;}
.card{background:#f8fafc;border:none;border-left:4px solid var(--c);border-radius:6px;
      padding:10px 14px;margin-bottom:10px;color:#0f172a;line-height:1.35;}
.card .t{font-size:.7rem;text-transform:uppercase;letter-spacing:.05em;color:#64748b;font-weight:600;}
.card .b{font-size:1.2rem;font-weight:700;margin:2px 0;}
.card .s{font-size:.84rem;color:#475569;}
.green{--c:#15803d}.red{--c:#b91c1c}.blue{--c:#1e3a8a}.gray{--c:#94a3b8}.amber{--c:#b45309}.teal{--c:#0f766e}
</style>
""", unsafe_allow_html=True)


# ---------- small helpers ----------
def usd(x):
    return f"&#36;{x:,.2f}"  # HTML entity so Streamlit doesn't read $...$ as math


def usd0(x):
    return f"&#36;{x:,.0f}"


def card(color, title, big, sub=""):
    st.markdown(f'<div class="card {color}"><div class="t">{title}</div><div class="b">{big}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


@contextmanager
def panel(title):
    with st.container(border=True):
        st.markdown(f'<div class="ptitle">{title}</div>', unsafe_allow_html=True)
        yield


def page_header(title, sub):
    st.markdown(f'<div class="pagehead"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def _save_demo():
    st.session_state["demo_saved"] = st.session_state["demo_w"]


def demo_toggle():
    """Demo-data switch that keeps its value when moving between pages."""
    return st.toggle("Demo data", value=st.session_state.get("demo_saved", DEMO_DEFAULT), key="demo_w",
                     on_change=_save_demo, help="Synthetic data that works offline. Use it if Yahoo Finance is "
                                                "slow or rate-limited.")


def current_results():
    """Screener results from this session, or None."""
    if st.session_state.get("version") == APP_VERSION and "results" in st.session_state:
        return st.session_state["results"], st.session_state["params"]
    return None, DEFAULT_PARAMS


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
        return data.demo_prices(list(tickers), {"1y": 252, "2y": 504, "5y": 1260}[period])
    return data.live_prices(tickers, period)


@st.cache_data(ttl=900, show_spinner=False)
def get_series(sym, period, demo):
    if demo:
        return data.demo_series(sym, {"1y": 252, "2y": 504, "5y": 1260}[period])
    return data.live_series(sym, period)


# ---------- screener engine ----------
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


# =====================================================================
# PAGE: Home
# =====================================================================
def page_home():
    st.markdown('<div class="hero"><h1>Understand option prices. Hedge portfolio risk.</h1>'
                '<p>Option Lab values listed options, shows what each one is made of, and sizes index-futures '
                'hedges for a stock portfolio, in plain terms.</p></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    for col, pg, title, text in (
        (c1, PAGES["screener"], "Option screener",
         "Compare market prices with model values across several stocks. Get a plain-language verdict on each option."),
        (c2, PAGES["replication"], "Replication",
         "See any option as shares plus cash, and simulate how well that copy tracks as the stock moves."),
        (c3, PAGES["portfolio"], "Portfolio hedge",
         "Enter your holdings, see how many futures contracts remove the market risk, and what risk remains."),
    ):
        with col:
            with panel(title):
                st.write(text)
                st.page_link(pg, label="Open", icon=":material/arrow_forward:")

    a, b = st.columns([1.2, 1])
    with a:
        with panel("What makes it different"):
            st.markdown("""
Most option screeners rank contracts by implied vs. historical volatility, and data terminals such as
FactSet supply prices and Greeks. Option Lab sits on top of that kind of data and explains it.

| | Typical screener or terminal | Option Lab |
|---|---|---|
| Cheap or expensive? | Numbers and ranks to interpret | Plain-language verdict |
| What is the option made of? | Usually not shown | Stock + cash recipe |
| Does the copy work? | Not shown | Rebalancing simulation |
| Cutting market risk | Separate tools | Beta, contracts and stress test in one view |
""")
    with b:
        with panel("Method and limits"):
            st.markdown("""
1. Measure each stock's realized volatility.
2. Pull option chains and drop thinly traded contracts.
3. Value options with Black-Scholes-Merton and compare with market prices.
4. Replicate each option with shares and cash.
5. For portfolios, estimate beta and size the futures hedge.

**Limits:** constant volatility, no trading costs, European exercise assumed. A pricing gap often reflects
expected news, not free money. Betas come from history. Free Yahoo data is delayed.
Educational use only, not investment advice.
""")


# =====================================================================
# PAGE: Option screener
# =====================================================================
def page_screener():
    h1, h2 = st.columns([5, 1])
    with h1:
        page_header("Option screener", "Market price vs. model value for listed options.")
    with h2:
        demo = demo_toggle()

    with panel("Screener settings"):
        with st.form("screen_form"):
            c1, c2, c3 = st.columns([2.2, 1.4, 1.4])
            picked = c1.multiselect("Stocks", POPULAR, default=["AAPL", "MSFT", "LNG"])
            extra = c2.text_input("Other tickers (comma-separated)", "")
            kinds = c3.multiselect("Option type", ["call", "put"], default=["call", "put"],
                                   help="Call: gains if the stock rises. Put: gains if it falls.")
            d1, d2, d3 = st.columns([2.2, 1.4, 1.4])
            days = d1.slider("Days until expiry", 5, 365, (20, 90))
            d3.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
            submitted = d3.form_submit_button("Run screen", type="primary", width="stretch")
            with st.expander("Advanced settings"):
                a1, a2, a3 = st.columns(3)
                max_exp = a1.slider("Expiration dates per stock", 1, 4, 2)
                money = a2.slider("Strike / stock price", 0.7, 1.3, (0.9, 1.1), 0.01,
                                  help="1.00 = strike equals today's stock price.")
                min_oi = a3.number_input("Minimum open interest", 0, 100000, 50, 10,
                                         help="Skips thinly traded options.")
                b1, b2, b3 = st.columns(3)
                max_spread = b1.slider("Maximum bid-ask spread (% of price)", 1, 50, 15)
                vol_window = b2.select_slider("Volatility look-back (trading days)", [20, 30, 60, 90, 180], 30)
                thr = b3.slider("Flag gaps larger than (%)", 1, 30, 5)
                e1, e2, _ = st.columns(3)
                r = e1.number_input("Risk-free rate (%)", 0.0, 15.0, 4.0, 0.1) / 100
                q = e2.number_input("Dividend yield (%)", 0.0, 15.0, 0.0, 0.1) / 100

    tickers = list(dict.fromkeys(picked + [t.strip().upper() for t in extra.split(",") if t.strip()]))
    params = dict(tickers=tickers, demo=demo, kinds=kinds, days=days, max_exp=max_exp, money=money,
                  min_oi=min_oi, max_spread=max_spread, vol_window=vol_window, r=r, q=q, thr=thr)

    res, _ = current_results()
    stale = res is None or st.session_state["params"]["demo"] != demo
    if submitted or stale:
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

    if df.empty:
        st.info("No options passed the filters. Open Advanced settings and loosen the filters, or widen the dates.")
        return

    n_c, n_e, n_f = (int((df["Signal"] == s).sum()) for s in ("Cheap", "Expensive", "Fair"))
    names = sorted(df["Ticker"].unique())

    with panel("Overview"):
        st.markdown(f"**{len(df)}** options on **{len(names)}** stock(s): "
                    f":green[**{n_c}** cheap], :red[**{n_e}** expensive], **{n_f}** fair.")
        st.caption("Cheap: the market charges less than the model value. Expensive: it charges more. "
                   "A gap is a question to investigate, not a trade signal.")
        cols = st.columns(min(len(names), 4))
        for i, tkr in enumerate(names):
            iv = df.loc[df["Ticker"] == tkr, "IV"].median()
            hv = hvs[tkr] * 100
            if pd.isna(iv):
                color, verdict, sub = "gray", "No data", "Implied volatility could not be computed."
            else:
                diff = hv - iv
                color = "green" if diff > 1 else "red" if diff < -1 else "gray"
                verdict = ("Options look cheap" if diff > 1 else
                           "Options look expensive" if diff < -1 else "Options look fair")
                sub = f"Market implies {iv:.0f}% volatility; the stock realized {hv:.0f}%."
            with cols[i % len(cols)]:
                card(color, f"{tkr} · {usd(spots[tkr])}", verdict, sub)

    left, right = st.columns(2)
    with left:
        with panel("Cheapest vs model"):
            top = df[df["Signal"] == "Cheap"].nlargest(3, "Gap %")
            if top.empty:
                card("gray", "None", "-", "")
            for _, row in top.iterrows():
                opt_card("green", row)
    with right:
        with panel("Most expensive vs model"):
            top = df[df["Signal"] == "Expensive"].nsmallest(3, "Gap %")
            if top.empty:
                card("gray", "None", "-", "")
            for _, row in top.iterrows():
                opt_card("red", row)

    with panel("All options"):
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

    with panel("Volatility smile"):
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


# =====================================================================
# PAGE: Replication
# =====================================================================
def page_replication():
    page_header("Replication", "Copy any option with shares plus a loan or deposit, and test the copy.")
    res, P = current_results()
    df = res[0] if res else pd.DataFrame()

    market, tkr_name = None, "the stock"
    with panel("Choose an option"):
        options = ["From the screener", "Enter manually"] if not df.empty else ["Enter manually"]
        mode = st.radio("Source", options, horizontal=True)
        if mode == "From the screener":
            ranked = df.reindex(df["Gap %"].abs().sort_values(ascending=False).index).reset_index(drop=True)
            labels = [opt_label(r) for _, r in ranked.iterrows()]
            pick = st.selectbox("Option (largest gaps first)", labels)
            row = ranked.iloc[labels.index(pick)]
            S0, K, kind, T = float(row["Spot"]), float(row["Strike"]), row["Type"], int(row["Days"]) / 365
            vol_src = st.radio("Volatility used", ["Realized volatility", "Market-implied volatility"], horizontal=True)
            sigma = row["HV"] / 100 if vol_src.startswith("Realized") or pd.isna(row["IV"]) else row["IV"] / 100
            market, tkr_name = float(row["Mid"]), row["Ticker"]
        else:
            if df.empty:
                st.caption("Run the Option screener first to pick from real options, or enter one here.")
            m1, m2, m3, m4, m5 = st.columns(5)
            S0 = m1.number_input("Stock price", 0.01, 100000.0, 100.0)
            K = m2.number_input("Strike", 0.01, 100000.0, 100.0)
            kind = m3.selectbox("Type", ["call", "put"])
            T = m4.number_input("Days to expiry", 1, 1000, 90) / 365
            sigma = m5.number_input("Volatility (%)", 1.0, 300.0, 25.0) / 100

    rep = pricing.replication(S0, K, T, P["r"], P["q"], sigma, kind)
    sh, bond = rep["shares"], rep["bond"]

    with panel("The copy"):
        st.markdown("Any option can be copied with **a number of shares plus a loan or deposit**. "
                    "The cost of that mix is the option's model value.")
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
            m1, m2 = st.columns(2)
            with m1:
                if gap_pct > P["thr"]:
                    card("green", "Market check", f"Market charges {usd(market)}: cheap",
                         f"The copy costs {usd(rep['price'])}, {gap_pct:.0f}% more than the market charges.")
                elif gap_pct < -P["thr"]:
                    card("red", "Market check", f"Market charges {usd(market)}: expensive",
                         f"The copy costs {usd(rep['price'])}, {abs(gap_pct):.0f}% less than the market charges.")
                else:
                    card("gray", "Market check", f"Market charges {usd(market)}: fair",
                         f"Within {P['thr']}% of the model value of {usd(rep['price'])}.")
            with m2:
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

    with panel("Rebalancing simulation"):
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


# =====================================================================
# PAGE: Portfolio hedge
# =====================================================================
def page_portfolio():
    h1, h2 = st.columns([5, 1])
    with h1:
        page_header("Portfolio hedge", "Remove the market risk of a stock portfolio with index futures.")
    with h2:
        demo_mode = demo_toggle()

    with panel("Holdings and hedge"):
        left, right = st.columns([1.15, 1])
        with left:
            hold = st.data_editor(
                pd.DataFrame({"Ticker": ["AAPL", "MSFT", "LNG"], "Value ($)": [40000.0, 30000.0, 30000.0]}),
                num_rows="dynamic", hide_index=True, width="stretch", key="holdings",
                column_config={"Value ($)": st.column_config.NumberColumn(min_value=0.0, format="%.0f")})
        with right:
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
        return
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
        return

    if fut is None:
        st.warning("Futures prices were unavailable, so the index ETF stands in for the futures in the simulation.")

    with panel("Hedge summary"):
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
        with panel("Where the risk comes from"):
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
        with panel("Cumulative return"):
            unh, hed = res["cum"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=unh.index, y=unh * 100, name="Unhedged", line=dict(color=NAVY, width=2.5)))
            fig.add_trace(go.Scatter(x=hed.index, y=hed * 100, name="Hedged", line=dict(color=TEAL, width=2.5)))
            fig.update_layout(height=250, yaxis_title="Return (%)", legend=dict(orientation="h", y=-0.2), **CHART)
            st.plotly_chart(fig, width="stretch")

    s1, s2 = st.columns(2)
    with s1:
        with panel("Risk statistics"):
            tbl = pd.DataFrame({
                "Unhedged": [f"{res['vol'][0] * 100:.1f}%", f"{res['mdd'][0] * 100:.1f}%",
                             f"{res['worst'][0] * 100:.1f}%", f"{res['total'][0] * 100:+.1f}%"],
                "Hedged": [f"{res['vol'][1] * 100:.1f}%", f"{res['mdd'][1] * 100:.1f}%",
                           f"{res['worst'][1] * 100:.1f}%", f"{res['total'][1] * 100:+.1f}%"],
            }, index=["Annualized volatility", "Max drawdown", "Worst day", "Total return (period)"])
            st.dataframe(tbl, width="stretch")
    with s2:
        with panel("Stress test: market moves"):
            stt = hedge.stress(res["beta"], V, res["n_used"], res["notional"])
            stt["Market move"] = stt["Market move"].map("{:+.0%}".format)
            for c in ("Portfolio P&L", "Futures P&L", "Net P&L"):
                stt[c] = stt[c].map("{:+,.0f}".format)
            st.dataframe(stt, width="stretch", hide_index=True)

    with panel("What futures do not remove"):
        basis = f"{res['basis_te'] * 100:.1f}%" if not np.isnan(res["basis_te"]) else "n/a"
        st.markdown(
            f"- **Stock-specific risk**: about {res['resid_vol'] * 100:.1f}% annualized volatility remains.\n"
            f"- **Basis and tracking risk**: futures and the index ETF differ by about {basis} annualized "
            "(carry, dividends, timing differences between futures and stock closes).\n"
            "- **Beta changes**: beta is estimated from history and can shift, so hedges need periodic review.\n"
            "- **Rolling and margin**: contracts expire quarterly and are marked to market daily, which needs cash.\n"
            "- **Sector mismatch**: a tech-heavy portfolio hedged with S&P futures leaves sector risk. "
            "Consider Nasdaq-100 futures.")
        with st.expander("How this connects to portable alpha"):
            st.markdown(
                "Portable alpha separates **beta** (market exposure) from **alpha** (skill-based return). "
                "Shorting index futures strips the beta out of a portfolio, as above. Going long index futures "
                "does the reverse: it adds market exposure cheaply, because only margin is tied up. "
                "A portable alpha strategy runs an alpha source (for example a market-neutral option strategy) "
                "and uses futures to put the desired beta back on top.")
        st.caption("Beta and risk figures are estimated in-sample from historical data. "
                   "Educational use only, not investment advice.")


# =====================================================================
# Navigation (top bar). Sidebar content exists only on the screener page.
# =====================================================================
PAGES = {
    "home": st.Page(page_home, title="Home", icon=":material/home:", url_path="home", default=True),
    "screener": st.Page(page_screener, title="Option screener", icon=":material/search:", url_path="screener"),
    "replication": st.Page(page_replication, title="Replication", icon=":material/layers:", url_path="replication"),
    "portfolio": st.Page(page_portfolio, title="Portfolio hedge", icon=":material/shield:", url_path="portfolio"),
}
st.navigation(list(PAGES.values()), position="top").run()
