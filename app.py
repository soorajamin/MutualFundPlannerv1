import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, datetime, timedelta
import math
import requests
import io

# optional libs
try:
    from scipy.signal import find_peaks
except Exception:
    find_peaks = None

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    SIA = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except Exception:
    SIA = None
    VADER_AVAILABLE = False

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

st.set_page_config(page_title="Global Mutual Fund & ETF Planner", layout="wide")
st.title("🌍 Global Mutual Fund & ETF Planner — Prototype")

# ------------------ Helpers ------------------
@st.cache_data(ttl=60*30)
def fetch_history(sym, start=None, end=None, period="max"):
    try:
        t = yf.Ticker(sym)
        if start and end:
            return t.history(start=start, end=end)
        return t.history(period=period)
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=60*30)
def fetch_info(sym):
    try:
        return yf.Ticker(sym).info
    except Exception:
        return {}

def sustainability_proxy(info):
    score = 5.0
    summary = (info.get("longBusinessSummary") or "").lower()
    sector = (info.get("sector") or "").lower()
    if any(k in summary for k in ("renew", "sustain", "solar", "wind", "green")):
        score += 2.0
    if any(x in sector for x in ("energy","oil","mining","metals","utilities")):
        score -= 1.0
    payout = info.get("payoutRatio")
    if payout and payout < 0.1:
        score += 0.3
    return float(max(0, min(10, round(score,1))))

def geopolitical_proxy(info):
    score = 5.0
    sector = (info.get("sector") or "").lower()
    if any(x in sector for x in ("technology","software","it","pharmaceutical","healthcare")):
        score += 1.5
    if any(x in sector for x in ("oil","mining","metals","steel","shipping")):
        score -= 1.5
    return float(max(0, min(10, round(score,1))))

def combined_score(sust, geo, w_s=0.6, w_g=0.4):
    if (w_s + w_g) == 0:
        return round((sust + geo)/2,1)
    return round((w_s*sust + w_g*geo)/(w_s+w_g),2)

def detect_peaks_troughs(series, distance=10):
    if series is None or series.empty or find_peaks is None:
        return [], []
    arr = series.values
    pk_idx, _ = find_peaks(arr, distance=distance)
    tr_idx, _ = find_peaks(-arr, distance=distance)
    peaks = series.index[pk_idx].tolist()
    troughs = series.index[tr_idx].tolist()
    return peaks, troughs

def kondratiev_trend(series):
    try:
        monthly = series.resample('M').last().dropna()
        if len(monthly) < 12:
            return monthly, None
        x = np.arange(len(monthly))
        y = np.log(monthly.values)
        A = np.vstack([x, np.ones_like(x)]).T
        m, c = np.linalg.lstsq(A, y, rcond=None)[0]
        fitted = np.exp(m*x + c)
        fitted_series = pd.Series(fitted, index=monthly.index)
        return monthly, fitted_series
    except Exception:
        return None, None

def monte_carlo_gbm(start_value, mu, sigma, years=10, sims=500, steps_per_year=12):
    dt = 1/steps_per_year
    n_steps = int(years*steps_per_year)
    results = np.zeros((sims, n_steps+1))
    results[:,0] = start_value
    for t in range(1, n_steps+1):
        z = np.random.normal(size=sims)
        results[:,t] = results[:,t-1] * np.exp((mu - 0.5*sigma*sigma)*dt + sigma*np.sqrt(dt)*z)
    times = np.linspace(0, years, n_steps+1)
    median = np.median(results, axis=0)
    p10 = np.percentile(results, 10, axis=0)
    p90 = np.percentile(results, 90, axis=0)
    return {"times": times, "median": median, "p10": p10, "p90": p90}

def simulate_sip(symbol, start_date, end_date, monthly_amount):
    hist = fetch_history(symbol, start=start_date.isoformat(), end=(end_date + timedelta(days=1)).isoformat())
    if hist is None or hist.empty:
        return pd.Series(dtype=float)
    dates = pd.date_range(start=start_date, end=end_date, freq='MS')
    portfolio = pd.Series(index=dates, dtype=float)
    units = 0.0
    for d in dates:
        price = hist['Close'].asof(d)
        if np.isnan(price):
            sub = hist[hist.index >= d][:7]
            if not sub.empty:
                price = float(sub['Close'].iloc[0])
            else:
                price = np.nan
        if not np.isnan(price) and price>0:
            units += monthly_amount / price
        current_price = hist['Close'].asof(d)
        portfolio[d] = units * (current_price if not np.isnan(current_price) else 0.0)
    return portfolio

# ------------------ UI ------------------
st.sidebar.header("Universe input")
mode = st.sidebar.radio("Universe mode", ("Auto (default ETF list)", "Manual (enter tickers)"))
if mode.startswith("Manual"):
    manual_text = st.sidebar.text_area("Enter tickers (comma-separated, e.g., VTI,VOO,RELIANCE.NS)", height=120)
    if manual_text.strip():
        symbols = [s.strip().upper() for s in manual_text.split(",") if s.strip()]
    else:
        symbols = []
else:
    try:
        sample = pd.read_csv("sample_universe.csv")
        symbols = sample['symbol'].dropna().astype(str).tolist()
    except Exception:
        symbols = ["VTI","VOO","BND","GLD","RELIANCE.NS","TCS.NS"]

st.sidebar.header("Investment inputs")
total_amount = st.sidebar.number_input("Total amount to invest (local currency)", min_value=100.0, value=10000.0, step=100.0)
invest_mode = st.sidebar.selectbox("Investment type", ("Lump sum", "SIP (monthly)"))
time_mode = st.sidebar.radio("Time horizon input", ("Years", "Start & End dates"))
if time_mode=="Years":
    years = st.sidebar.number_input("Investment duration (years)", min_value=1, max_value=50, value=5)
    start_date = date.today()
    end_date = start_date + timedelta(days=365*int(years))
else:
    start_date = st.sidebar.date_input("Start date", value=date.today()-timedelta(days=365*3))
    end_date = st.sidebar.date_input("End date", value=date.today()+timedelta(days=365))
    if start_date>=end_date:
        st.sidebar.error("Start must be before end")

risk = st.sidebar.selectbox("Risk profile", ("Safe","Balanced","Aggressive"))
expected_return_pct = st.sidebar.slider("Expected annual return (%) - optional", 0.0, 30.0, 8.0, 0.5)

st.sidebar.header("Markets & Misc")
markets = st.sidebar.multiselect("Show markets (filters for auto universe)", ["NYSE","NASDAQ","NSE","LSE","TSE","ASX"], default=["NYSE","NASDAQ","NSE"])
news_sources = st.sidebar.selectbox("News source (no API)", ("Google News RSS","Reuters RSS","None"))

st.sidebar.markdown("UI tips:\n- Click a ticker from the list to see details.\n- Manual mode allows direct tickers or upload CSV (symbol column).")

# ------------------ Compute scores & table ------------------
rows = []
for sym in symbols:
    info = fetch_info(sym)
    sust = sustainability_proxy(info)
    geo = geopolitical_proxy(info)
    score = combined_score(sust, geo, 0.6, 0.4)
    rows.append({
        "symbol": sym,
        "name": info.get("shortName") or sym,
        "sustainability": sust,
        "geopolitical": geo,
        "score": score
    })

df = pd.DataFrame(sorted(rows, key=lambda x: x['score'], reverse=True))
st.subheader("Universe summary (sorted by score)")
st.dataframe(df)

st.markdown("---")
st.header("Allocate & Recommend")

n = min(len(df), 8)
if risk=="Safe":
    chosen = df.head(n//2 if n//2>0 else 1)
elif risk=="Balanced":
    chosen = df.head(n)
else:
    chosen = df.head(n)

alloc_mode = st.selectbox("Allocation mode", ("Equal weight","Score weighted"))
if alloc_mode=="Equal weight":
    weights = np.array([1.0/len(chosen)]*len(chosen))
else:
    scores = chosen['score'].values.astype(float)
    weights = scores / scores.sum()

alloc = []
for i, row in chosen.iterrows():
    amt = round(float(total_amount * weights[list(chosen.index).index(i)]),2)
    alloc.append({"symbol": row['symbol'], "name": row['name'], "allocated": amt, "score": row['score']})

alloc_df = pd.DataFrame(alloc)
st.subheader("Recommended allocation")
st.dataframe(alloc_df)

st.download_button("Download allocation CSV", data=alloc_df.to_csv(index=False).encode('utf-8'), file_name="allocation.csv", mime="text/csv")

# ------------------ Detailed view per fund ------------------
st.markdown("---")
st.header("Click/select a fund for detailed view")
selected = st.selectbox("Select fund", options=df['symbol'].tolist())

if selected:
    info = fetch_info(selected)
    st.subheader(f"{info.get('shortName') or selected} ({selected})")
    hist = fetch_history(selected, start=start_date.isoformat(), end=(end_date + timedelta(days=1)).isoformat())
    if hist is None or hist.empty:
        st.warning("No historical data")
    else:
        price = hist['Close'].dropna()
        st.write("Price snapshot")
        c1, c2, c3 = st.columns(3)
        c1.metric("Last close", f"{price.iloc[-1]:.2f}")
        c2.metric("Return (period)", f"{((price.iloc[-1]/price.iloc[0])-1)*100:.2f}%")
        c3.metric("Volatility (daily std)", f"{price.pct_change().std():.4f}")
        peaks, troughs = detect_peaks_troughs(price, distance=max(5,int(len(price)/50)))
        monthly, kond = kondratiev_trend(price)
        if invest_mode=="Lump sum":
            bt_series = simulate_sip(selected, start_date, end_date, total_amount)
            holdings = {"sim":"lump_as_sip_demo"}
        else:
            months = max(1, ((end_date.year - start_date.year)*12 + end_date.month - start_date.month))
            monthly_amt = round(total_amount / months,2)
            bt_series = simulate_sip(selected, start_date, end_date, monthly_amt)
            holdings = {"monthly_amt": monthly_amt}
        hist5 = fetch_history(selected, period="5y")
        if hist5 is not None and not hist5.empty:
            monthly_ret = hist5['Close'].resample('M').last().pct_change().dropna()
            mu = monthly_ret.mean()*12
            sigma = monthly_ret.std()*np.sqrt(12)
        else:
            mu = expected_return_pct/100.0
            sigma = 0.15
        if PLOTLY_AVAILABLE:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=price.index, y=price.values, mode='lines', name='Price', line=dict(color='black')))
            if peaks:
                fig.add_trace(go.Scatter(x=peaks, y=price.loc[peaks], mode='markers', name='Elliott peaks', marker=dict(color='blue',symbol='triangle-up')))
            if troughs:
                fig.add_trace(go.Scatter(x=troughs, y=price.loc[troughs], mode='markers', name='Elliott troughs', marker=dict(color='blue',symbol='triangle-down')))
            if kond is not None:
                kond_interp = kond.reindex(price.index, method='nearest', tolerance=pd.Timedelta('31D'))
                fig.add_trace(go.Scatter(x=kond_interp.index, y=kond_interp.values, mode='lines', name='Kondratiev trend', line=dict(color='orange', dash='dot')))
            if bt_series is not None and not bt_series.empty:
                norm_bt = bt_series / bt_series.iloc[0] * price.iloc[0]
                fig.add_trace(go.Scatter(x=norm_bt.index, y=norm_bt.values, mode='lines', name='Simulated investment (normalized)', line=dict(color='green')))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.line_chart(price)
            if bt_series is not None and not bt_series.empty:
                st.line_chart(bt_series)
        st.subheader("Monte Carlo projection (median and 10/90 pct)")
        proj_years = st.number_input("Projection years", min_value=1, max_value=50, value=10)
        sims = st.number_input("MC sims", min_value=100, max_value=2000, value=500, step=100)
        if st.button("Run projection for selected fund"):
            with st.spinner("Running MC..."):
                mc = monte_carlo_gbm(start_value=price.iloc[-1], mu=mu, sigma=sigma, years=proj_years, sims=sims, steps_per_year=12)
                times = mc['times']
                dfp = pd.DataFrame({"median": mc['median'], "p10": mc['p10'], "p90": mc['p90']}, index=times)
                st.line_chart(dfp)
                st.download_button("Download projection CSV", data=dfp.to_csv().encode('utf-8'), file_name=f"projection_{selected}.csv", mime="text/csv")
        st.subheader("Recent headlines (Google News RSS)")
        q = selected.replace(".NS","")
        rss_url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        try:
            r = requests.get(rss_url, timeout=8)
            if r.status_code==200:
                import xml.etree.ElementTree as ET
                root = ET.fromstring(r.content)
                items = root.findall(".//item")[:6]
                for it in items:
                    title = it.find('title').text
                    pub = it.find('pubDate').text if it.find('pubDate') is not None else ""
                    st.write(f"- {pub.split(',')[-1].strip()} — {title}")
            else:
                st.write("No headlines (RSS fetch failed).")
        except Exception as e:
            st.write("News fetch error:", e)
        st.subheader("Company / Fund info (summary)")
        st.write(info.get("longBusinessSummary") or "No summary available via yfinance.")
        csv = hist[['Close','Volume']].to_csv().encode('utf-8')
        st.download_button("Download historical CSV", data=csv, file_name=f"{selected}_history.csv", mime="text/csv")
st.markdown("---")
st.write("Prototype notes: This app uses free public data (yfinance, Google News RSS). Kondratiev & Elliott overlays are heuristic. Projections are probabilistic and illustrative. For production-grade use, integrate authoritative data sources and tax engines.")