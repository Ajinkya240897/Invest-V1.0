"""Market data, indicators, news and forecasting utilities for Invest.

Yahoo Finance is used as a convenient secondary/retail data source. It is not an
exchange-authoritative feed; verify prices and disclosures on NSE/BSE before acting.
"""
from __future__ import annotations

from datetime import datetime, timezone, time as dtime
from zoneinfo import ZoneInfo
from urllib.parse import quote_plus
import math
import re
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZONS = {
    "1 month": 21,
    "3 months": 63,
    "6 months": 126,
    "1 year": 252,
}


def yahoo_symbol(symbol: str, exchange: str = "NSE") -> str:
    symbol = symbol.strip().upper().replace(" ", "")
    if not symbol:
        raise ValueError("Enter a stock ticker.")
    if symbol.endswith((".NS", ".BO")):
        return symbol
    return f"{symbol}.NS" if exchange.upper() == "NSE" else f"{symbol}.BO"


def fetch_history(symbol: str, exchange: str = "NSE", period: str = "5y") -> tuple[str, pd.DataFrame]:
    ticker = yahoo_symbol(symbol, exchange)
    data = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
        group_by="column",
    )
    if data is None or data.empty:
        raise RuntimeError(
            f"No historical price data returned for {ticker}. Check the ticker/exchange or try again later."
        )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.columns = [str(c).title() for c in data.columns]
    required = {"Close", "High", "Low"}
    if not required.issubset(set(data.columns)):
        raise RuntimeError(f"Price feed is missing required OHLC fields for {ticker}.")
    if "Volume" not in data.columns:
        data["Volume"] = 0
    if "Open" not in data.columns:
        data["Open"] = data["Close"]
    data = data.dropna(subset=["Close"]).copy()
    data.index = pd.to_datetime(data.index).tz_localize(None)
    # Do not let an unfinished current-session daily candle repaint the technical analysis.
    india_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    if len(data) > 1 and data.index[-1].date() == india_now.date() and india_now.time() < dtime(15, 45):
        data = data.iloc[:-1].copy()
    if data.empty:
        raise RuntimeError(f"No completed daily candles are available for {ticker} yet.")
    return ticker, data


def fetch_company_info(ticker: str) -> dict:
    try:
        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}


def fetch_company_name(ticker: str, info: dict) -> str:
    return info.get("longName") or info.get("shortName") or ticker.replace(".NS", "").replace(".BO", "")


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    volume = out["Volume"].fillna(0).astype(float)
    out["Return"] = close.pct_change()
    out["LogReturn"] = np.log(close / close.shift(1))
    for period in (9, 20, 50):
        out[f"EMA{period}"] = close.ewm(span=period, adjust=False).mean()
    for period in (100, 200):
        out[f"SMA{period}"] = close.rolling(period).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100 - (100 / (1 + rs))
    out["RSI14"] = out["RSI14"].fillna(50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACDSignal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACDHist"] = out["MACD"] - out["MACDSignal"]

    previous_close = close.shift(1)
    tr = pd.concat([(high - low), (high - previous_close).abs(), (low - previous_close).abs()], axis=1).max(axis=1)
    out["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["ATRpct"] = out["ATR14"] / close.replace(0, np.nan) * 100

    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    out["BBUpper"] = mid + 2 * std
    out["BBLower"] = mid - 2 * std
    out["BBWidth"] = (out["BBUpper"] - out["BBLower"]) / mid.replace(0, np.nan)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=out.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=out.index)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["ADX14"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0)

    direction = np.sign(close.diff()).fillna(0)
    out["OBV"] = (direction * volume).cumsum()
    money_flow_multiplier = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    money_flow_volume = money_flow_multiplier.fillna(0) * volume
    out["CMF20"] = money_flow_volume.rolling(20).sum() / volume.rolling(20).sum().replace(0, np.nan)

    hl2 = (high + low) / 2
    basic_upper = hl2 + 3 * out["ATR14"]
    basic_lower = hl2 - 3 * out["ATR14"]
    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    st = pd.Series(index=out.index, dtype=float)
    trend = pd.Series(index=out.index, dtype=int)
    for i in range(len(out)):
        if i == 0:
            st.iloc[i] = basic_upper.iloc[i]
            trend.iloc[i] = -1
            continue
        final_upper.iloc[i] = basic_upper.iloc[i] if (basic_upper.iloc[i] < final_upper.iloc[i - 1] or close.iloc[i - 1] > final_upper.iloc[i - 1]) else final_upper.iloc[i - 1]
        final_lower.iloc[i] = basic_lower.iloc[i] if (basic_lower.iloc[i] > final_lower.iloc[i - 1] or close.iloc[i - 1] < final_lower.iloc[i - 1]) else final_lower.iloc[i - 1]
        if st.iloc[i - 1] == final_upper.iloc[i - 1]:
            trend.iloc[i] = 1 if close.iloc[i] > final_upper.iloc[i] else -1
        else:
            trend.iloc[i] = -1 if close.iloc[i] < final_lower.iloc[i] else 1
        st.iloc[i] = final_lower.iloc[i] if trend.iloc[i] == 1 else final_upper.iloc[i]
    out["Supertrend"] = st
    out["SupertrendDirection"] = trend

    for period in (5, 21, 63, 126, 252):
        out[f"Mom{period}"] = np.log(close / close.shift(period))
    out["Vol21"] = out["LogReturn"].rolling(21).std() * np.sqrt(252)
    out["Vol63"] = out["LogReturn"].rolling(63).std() * np.sqrt(252)
    out["VolEWMA"] = out["LogReturn"].ewm(span=30, adjust=False).std() * np.sqrt(252)
    out["DistEMA20"] = close / out["EMA20"] - 1
    out["DistEMA50"] = close / out["EMA50"] - 1
    out["DistSMA200"] = close / out["SMA200"] - 1
    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std()
    out["VolumeZ"] = (volume - vol_mean) / vol_std.replace(0, np.nan)
    return out


def _feature_frame(ind: pd.DataFrame) -> pd.DataFrame:
    cols = ["Mom5", "Mom21", "Mom63", "Mom126", "Mom252", "Vol21", "Vol63", "RSI14", "MACDHist", "ATRpct", "DistEMA20", "DistEMA50", "DistSMA200", "VolumeZ", "ADX14", "CMF20"]
    x = ind[cols].copy()
    x["RSI14"] = x["RSI14"] / 100.0
    x["MACDHist"] = x["MACDHist"] / ind["Close"].replace(0, np.nan)
    x["ATRpct"] = x["ATRpct"] / 100.0
    return x.replace([np.inf, -np.inf], np.nan)


def forecast_price(ind: pd.DataFrame, horizon_days: int, reference_price_override: float | None = None, headline_risk_multiplier: float = 1.0, n_paths: int = 2500) -> dict:
    """Hybrid single-stock forecast with ridge signal + shrunk momentum + block bootstrap.

    Intervals are empirical simulations, not guaranteed or yet calibrated for the user.
    """
    close = ind["Close"].dropna().astype(float)
    if len(close) < 260:
        raise RuntimeError("At least 260 daily observations are required for a meaningful analysis.")
    current = float(reference_price_override) if reference_price_override and reference_price_override > 0 else float(close.iloc[-1])
    X = _feature_frame(ind)
    logret = ind["LogReturn"].replace([np.inf, -np.inf], np.nan)
    target = np.log(close.shift(-horizon_days) / close)
    train = pd.concat([X, target.rename("target")], axis=1).dropna()
    # Exclude observations whose forward target has not fully matured.
    last_valid_target_date = ind.index[-1 - horizon_days] if len(ind) > horizon_days else ind.index[0]
    train = train.loc[train.index <= last_valid_target_date].tail(900)
    ridge_pred = 0.0
    ridge_used = False
    ridge_r2 = None
    latest_x = X.iloc[[-1]].replace([np.inf, -np.inf], np.nan)
    if len(train) >= 100 and latest_x.notna().all(axis=1).iloc[0]:
        try:
            model = make_pipeline(StandardScaler(), Ridge(alpha=12.0))
            model.fit(train[X.columns], train["target"])
            ridge_pred = float(model.predict(latest_x)[0])
            ridge_pred = float(np.clip(ridge_pred, -0.55, 0.55))
            ridge_used = True
        except Exception:
            ridge_used = False

    def momentum_per_day(period: int) -> float:
        series = ind[f"Mom{period}"].dropna()
        return float(series.iloc[-1] / period) if not series.empty else 0.0

    trend_daily = 0.50 * momentum_per_day(21) + 0.30 * momentum_per_day(63) + 0.20 * momentum_per_day(126)
    trend_forecast = float(np.clip(trend_daily * horizon_days * 0.25, -0.30, 0.30))
    if ridge_used:
        mu = 0.65 * ridge_pred + 0.35 * trend_forecast
    else:
        mu = trend_forecast

    hist_returns = logret.dropna().tail(756).to_numpy(dtype=float)
    if len(hist_returns) < 100:
        raise RuntimeError("Insufficient clean return observations to simulate a range.")
    hist_sigma = float(np.std(hist_returns, ddof=1))
    ewma_sigma = float(ind["LogReturn"].ewm(span=30, adjust=False).std().iloc[-1])
    if not np.isfinite(ewma_sigma) or ewma_sigma <= 0:
        ewma_sigma = hist_sigma
    # Blend realised and recent volatility; do not force an artificially narrow interval.
    daily_sigma = (0.55 * hist_sigma + 0.45 * ewma_sigma) * float(np.clip(headline_risk_multiplier, 1.0, 1.25))
    scale = daily_sigma / max(hist_sigma, 1e-9)
    residuals = hist_returns - np.mean(hist_returns)
    rng = np.random.default_rng(20261212)
    paths = np.zeros((n_paths, horizon_days), dtype=np.float64)
    block = 5
    cursor = 0
    while cursor < horizon_days:
        take = min(block, horizon_days - cursor)
        starts = rng.integers(0, len(residuals) - take + 1, size=n_paths)
        for j in range(take):
            sampled = residuals[starts + j] * scale + (mu / horizon_days)
            paths[:, cursor + j] = sampled
        cursor += take
    terminal_returns = np.exp(paths.sum(axis=1)) - 1.0
    terminal_prices = current * (1.0 + terminal_returns)
    q05, q10, q20, q50, q80, q90, q95 = np.quantile(terminal_prices, [0.05, 0.10, 0.20, 0.50, 0.80, 0.90, 0.95])
    std_return = float(np.std(terminal_returns, ddof=1))
    return {
        "reference_price": current,
        "median_price": float(q50),
        "mean_price": float(np.mean(terminal_prices)),
        "low60": float(q20),
        "high60": float(q80),
        "low80": float(q10),
        "high80": float(q90),
        "low90": float(q05),
        "high90": float(q95),
        "expected_return_pct": float((q50 / current - 1) * 100),
        "mean_return_pct": float(np.mean(terminal_returns) * 100),
        "std_return_pct": std_return * 100,
        "prob_positive_pct": float(np.mean(terminal_returns > 0) * 100),
        "prob_gt_10_pct": float(np.mean(terminal_returns > 0.10) * 100),
        "ridge_used": ridge_used,
        "ridge_forecast_pct": float((np.exp(ridge_pred) - 1) * 100) if ridge_used else None,
        "trend_forecast_pct": float((np.exp(trend_forecast) - 1) * 100),
        "ensemble_log_return": float(mu),
        "paths": terminal_prices,
        "vol_annual_pct": float(daily_sigma * np.sqrt(252) * 100),
        "headline_risk_multiplier": float(np.clip(headline_risk_multiplier, 1.0, 1.25)),
    }


def fetch_news(company: str, ticker: str, sector: str = "", max_items: int = 15) -> list[dict]:
    """Fetch recent headlines from Google News RSS; headlines are signals, not verified facts."""
    queries = [
        f'"{company}" India stock order results announcement',
        f'"{company}" India regulation government policy',
    ]
    if sector:
        queries.append(f'India {sector} government policy geopolitics business')
    items: list[dict] = []
    seen = set()
    headers = {"User-Agent": "Mozilla/5.0 InvestResearchApp/1.0"}
    for query in queries:
        url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
        try:
            response = requests.get(url, headers=headers, timeout=12)
            response.raise_for_status()
            import feedparser
            feed = feedparser.parse(response.content)
            for entry in feed.entries:
                title = str(getattr(entry, "title", "")).strip()
                link = str(getattr(entry, "link", "")).strip()
                key = (title, link)
                if not title or key in seen:
                    continue
                seen.add(key)
                published = str(getattr(entry, "published", "") or "")
                source = ""
                if " - " in title:
                    title, source = title.rsplit(" - ", 1)
                category = classify_event(title)
                items.append({"title": title, "source": source, "link": link, "published": published, "category": category, "tone": headline_tone(title)})
        except Exception:
            continue
        time.sleep(0.15)
    items.sort(key=lambda x: x.get("published", ""), reverse=True)
    return items[:max_items]


def classify_event(text: str) -> str:
    t = text.lower()
    mapping = {
        "Orders / contracts": ["order book", "order win", "order worth", "contract", "tender", "project award", "purchase order"],
        "Government / policy": ["government", "policy", "budget", "subsidy", "pli", "ministry", "duty", "tariff", "notification", "regulation"],
        "Geopolitics / trade": ["war", "sanction", "geopolit", "tariff", "trade deal", "export ban", "shipping", "middle east", "red sea"],
        "Earnings / guidance": ["quarterly result", "earnings", "profit", "revenue", "guidance", "margin", "ebitda"],
        "Corporate / governance": ["auditor", "resign", "pledge", "fraud", "investigation", "sebi", "rbi", "acquisition", "merger", "stake sale"],
        "Commodities / currency": ["crude", "oil price", "copper", "aluminium", "steel price", "rupee", "dollar", "forex", "interest rate"],
    }
    for label, words in mapping.items():
        if any(w in t for w in words):
            return label
    return "General company / sector news"


def headline_tone(text: str) -> str:
    t = text.lower()
    positive = ["wins", "win", "award", "growth", "record", "profit rises", "profit up", "upgrade", "expansion", "approval", "partnership", "surge", "strong", "buy rating"]
    negative = ["fraud", "probe", "penalty", "fine", "decline", "loss", "downgrade", "delay", "cancel", "warning", "weak", "crisis", "ban", "recall", "resign"]
    p = sum(w in t for w in positive)
    n = sum(w in t for w in negative)
    if p > n:
        return "Positive keyword signal"
    if n > p:
        return "Negative keyword signal"
    return "Neutral / unclear"


def technical_reasons(ind: pd.DataFrame) -> tuple[list[str], list[str], dict]:
    last = ind.iloc[-1]
    price = float(last["Close"])
    positive, risks = [], []
    if pd.notna(last.get("SMA200")):
        (positive if price > float(last["SMA200"]) else risks).append("Price is above 200-day average" if price > float(last["SMA200"]) else "Price is below 200-day average")
    if price > float(last["EMA20"]) > float(last["EMA50"]):
        positive.append("Short/medium trend alignment is positive")
    elif price < float(last["EMA20"]) < float(last["EMA50"]):
        risks.append("Short/medium trend alignment is negative")
    rsi = float(last["RSI14"])
    if 50 <= rsi <= 68:
        positive.append(f"RSI is supportive at {rsi:.1f}")
    elif rsi > 75:
        risks.append(f"RSI is elevated at {rsi:.1f}; pullback risk is higher")
    elif rsi < 35:
        risks.append(f"RSI is weak at {rsi:.1f}")
    if float(last["MACD"]) > float(last["MACDSignal"]):
        positive.append("MACD is above its signal line")
    else:
        risks.append("MACD is below its signal line")
    if float(last["ADX14"]) > 20:
        positive.append(f"ADX indicates a developing trend ({float(last['ADX14']):.1f})")
    if float(last["CMF20"]) > 0:
        positive.append("Chaikin Money Flow is positive")
    else:
        risks.append("Chaikin Money Flow is non-positive")
    metrics = {k: float(last[k]) if pd.notna(last[k]) else None for k in ["RSI14", "ADX14", "ATRpct", "CMF20", "VolEWMA", "EMA20", "EMA50", "SMA200", "MACD", "MACDSignal"]}
    return positive, risks, metrics


def format_financials(info: dict) -> dict:
    """Format Yahoo Finance profile fields as readable values; missing data stays missing."""
    fields = {
        "Market capitalisation": ("marketCap", "currency_crore"),
        "Trailing P/E": ("trailingPE", "multiple"),
        "Forward P/E": ("forwardPE", "multiple"),
        "Price / Book": ("priceToBook", "multiple"),
        "Return on equity": ("returnOnEquity", "percent_fraction"),
        "Operating margin": ("operatingMargins", "percent_fraction"),
        "Profit margin": ("profitMargins", "percent_fraction"),
        "Revenue growth": ("revenueGrowth", "percent_fraction"),
        "Earnings growth": ("earningsGrowth", "percent_fraction"),
        "Debt-to-equity (reported)": ("debtToEquity", "percent_reported"),
        "Dividend yield": ("dividendYield", "percent_fraction"),
        "Analyst target mean": ("targetMeanPrice", "currency"),
        "Forward EPS": ("forwardEps", "currency"),
    }
    result = {}
    for label, (key, kind) in fields.items():
        value = info.get(key)
        try:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("not finite")
            if kind == "percent_fraction":
                result[label] = f"{value * 100:.1f}%"
            elif kind == "percent_reported":
                result[label] = f"{value:.1f}%"  # Yahoo reports this field in percentage points.
            elif kind == "currency_crore":
                result[label] = f"₹{value / 1e7:,.2f} crore"
            elif kind == "currency":
                result[label] = f"₹{value:,.2f}"
            elif kind == "multiple":
                result[label] = f"{value:.1f}x"
            else:
                result[label] = f"{value:,.2f}"
        except (TypeError, ValueError, OverflowError):
            result[label] = "Not available"
    return result


def build_reasons(info: dict, ind: pd.DataFrame, news: list[dict], sector: str = "") -> tuple[list[str], list[str]]:
    positives, risks, _ = technical_reasons(ind)
    if info.get("returnOnEquity") is not None:
        roe = float(info["returnOnEquity"])
        if roe >= 0.15:
            positives.append(f"Reported ROE is {roe * 100:.1f}%")
        elif roe < 0.08:
            risks.append(f"Reported ROE is relatively low at {roe * 100:.1f}%")
    if info.get("debtToEquity") is not None and sector.lower() not in ("banking", "nbfc"):
        de = float(info["debtToEquity"])
        if de > 100:
            risks.append(f"Yahoo-reported debt/equity is elevated ({de:.0f}%)")
    if info.get("forwardPE") is not None and info.get("trailingPE") is not None:
        if float(info["forwardPE"]) < float(info["trailingPE"]):
            positives.append("Vendor forward P/E is below trailing P/E; check whether earnings estimates are realistic")
        elif float(info["forwardPE"]) > float(info["trailingPE"]):
            risks.append("Vendor forward P/E is above trailing P/E")
    neg = sum(n["tone"].startswith("Negative") for n in news)
    pos = sum(n["tone"].startswith("Positive") for n in news)
    if neg:
        risks.append(f"Recent news feed contains {neg} headline(s) with negative keywords; verify the source and business impact")
    if pos:
        positives.append(f"Recent news feed contains {pos} headline(s) with positive keywords; verify whether they are material")
    if not news:
        risks.append("External-news feed returned no usable headlines; check company and sector announcements manually")
    return positives[:8], risks[:8]


def make_prediction_id() -> str:
    import uuid
    return str(uuid.uuid4())


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
