import io
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="RSI Oversold Dashboard", page_icon="📉", layout="wide")

BASE = "https://www.niftyindices.com/IndexConstituent/"
INDEXES = {
    "Nifty 50": "ind_nifty50list.csv",
    "Nifty Next 50": "ind_niftynext50list.csv",
    "Nifty Midcap 100": "ind_niftymidcap100list.csv",
    "Nifty Bank": "ind_niftybanklist.csv",
}


@st.cache_data(ttl=86400, show_spinner=False)
def constituents(index_name: str) -> pd.DataFrame:
    r = requests.get(BASE + INDEXES[index_name], headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    return df[["Company Name", "Symbol"]]


def wilder_rsi(close: pd.Series, n: int = 14) -> float:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rsi = 100 - 100 / (1 + up / dn)
    return float(rsi.iloc[-1])


@st.cache_data(ttl=300, show_spinner=False)
def scan(index_name: str) -> pd.DataFrame:
    cons = constituents(index_name)
    tickers = [s + ".NS" for s in cons["Symbol"]]
    data = yf.download(tickers, period="6mo", interval="1d", group_by="ticker",
                       progress=False, threads=True, auto_adjust=False)
    try:
        intra = yf.download(tickers, period="1d", interval="5m", group_by="ticker",
                            progress=False, threads=True, auto_adjust=False)
    except Exception:
        intra = None
    rows = []
    for name, sym in zip(cons["Company Name"], cons["Symbol"]):
        try:
            close = data[sym + ".NS"]["Close"].dropna()
            if len(close) < 20:
                continue
            vwap = None
            try:
                t = intra[sym + ".NS"].dropna(subset=["Close", "Volume"])
                if t["Volume"].sum() > 0:
                    tp = (t["High"] + t["Low"] + t["Close"]) / 3
                    vwap = float((tp * t["Volume"]).sum() / t["Volume"].sum())
            except Exception:
                pass
            price = float(close.iloc[-1])
            rows.append({
                "Symbol": sym,
                "Company": name,
                "Price (₹)": round(price, 2),
                "Day %": round((close.iloc[-1] / close.iloc[-2] - 1) * 100, 2),
                "RSI (14)": round(wilder_rsi(close), 1),
                "VWAP (₹)": round(vwap, 2) if vwap else None,
                "vs VWAP %": round((price / vwap - 1) * 100, 2) if vwap else None,
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


st.title("📉 RSI Oversold Dashboard")
c1, c2, c3, c4 = st.columns([3, 1, 1.5, 1])
selected = c1.multiselect("Index", list(INDEXES), default=["Nifty 50"])
threshold = c2.number_input("RSI below", 5, 50, 35)
vwap_mode = c3.selectbox("VWAP filter", ["Any", "Price below VWAP", "Price above VWAP"])
if c4.button("⟳ Refresh", use_container_width=True):
    scan.clear()

try:
    if not selected:
        st.info("Kam se kam ek index chuniye.")
        st.stop()
    index_name = ", ".join(selected)
    with st.spinner(f"Scanning {index_name}…"):
        parts = []
        for ix in selected:
            part = scan(ix).copy()
            part["Index"] = ix
            parts.append(part)
        df = pd.concat(parts, ignore_index=True)
        agg = {c: "first" for c in df.columns if c not in ("Symbol", "Index")}
        agg["Index"] = lambda x: ", ".join(x)
        df = df.groupby("Symbol", as_index=False).agg(agg)
        df = df[["Symbol", "Company", "Index"] + [c for c in df.columns if c not in ("Symbol", "Company", "Index")]]
    out = df[df["RSI (14)"] < threshold]
    if vwap_mode == "Price below VWAP":
        out = out[out["vs VWAP %"] < 0]
    elif vwap_mode == "Price above VWAP":
        out = out[out["vs VWAP %"] > 0]
    out = out.sort_values("RSI (14)")
    st.caption(f"{len(out)} of {len(df)} stocks in {index_name} match (RSI below {threshold}, VWAP: {vwap_mode}) · "
               f"updated {datetime.now().strftime('%d %b %Y, %I:%M:%S %p')} (server time)")
    if out.empty:
        st.info("No stocks below the threshold right now.")
    else:
        st.dataframe(out, hide_index=True, use_container_width=True)
except Exception as e:
    st.error(f"Could not load data: {e}. Click Refresh to retry.")

st.caption("Prices come from Yahoo Finance and can be delayed by about 15 minutes. "
           "RSI is the standard 14-day Wilder RSI on daily closes (today's candle uses the latest price). "
           "VWAP is the current (or last) session's volume-weighted average price from 5-minute candles. "
           "A screening aid only, not investment advice.")
