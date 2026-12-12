"""Dynamic Nifty 500 horizon-based stock scanner for Invest.

Universe source: official NSE Indices constituent CSV (runtime refresh).
Prices/profiles: Yahoo Finance via yfinance as a convenience source; verify with exchange filings.
This is a research ranking prototype, not a validated investment strategy.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import math
import time
from typing import Callable
from urllib.parse import quote_plus

import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from market_data import calculate_indicators, forecast_price, classify_event, headline_tone

APP_DIR = Path(__file__).parent
UNIVERSE_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
]
HORIZON_DAYS = {"1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252}

# Weights total 100. Governance is deliberately a small, neutral placeholder until
# exchange filings/auditor/promoter-pledge checks are connected to a licensed/verified feed.
HORIZON_WEIGHTS = {
    "1 month": {"trend": 13, "momentum": 15, "relative": 12, "volume": 7, "risk": 10, "liquidity": 5, "quality": 5, "growth": 3, "valuation": 3, "events": 5, "governance": 2, "forecast": 20},
    "3 months": {"trend": 10, "momentum": 12, "relative": 10, "volume": 5, "risk": 9, "liquidity": 4, "quality": 10, "growth": 8, "valuation": 5, "events": 7, "governance": 5, "forecast": 15},
    "6 months": {"trend": 8, "momentum": 8, "relative": 7, "volume": 4, "risk": 8, "liquidity": 3, "quality": 13, "growth": 13, "valuation": 8, "events": 8, "governance": 5, "forecast": 15},
    "1 year": {"trend": 5, "momentum": 5, "relative": 5, "volume": 2, "risk": 8, "liquidity": 3, "quality": 15, "growth": 15, "valuation": 10, "events": 10, "governance": 7, "forecast": 15},
}


def _clean_constituents(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep the official NSE industry fields instead of relying on Yahoo profiles.

    NSE constituent files commonly expose Industry and sometimes provide the
    broader Sector / Macro Economic Sector columns as well. Preserve all
    available classification levels for reliable fallbacks during enrichment.
    """
    cols = {str(c).strip().lower(): c for c in raw.columns}
    sym_col = next((cols[k] for k in cols if k in {"symbol", "ticker"}), None)
    name_col = next((cols[k] for k in cols if k in {"company name", "company", "name"}), None)
    macro_col = cols.get("macro economic sector")
    sector_col = cols.get("sector")
    industry_col = cols.get("industry")
    basic_industry_col = cols.get("basic industry")
    if sym_col is None:
        raise ValueError("Constituent CSV has no Symbol column.")

    out = pd.DataFrame()
    out["symbol"] = raw[sym_col].astype(str).str.strip().str.upper()
    out["company"] = raw[name_col].astype(str).str.strip() if name_col else out["symbol"]
    # Prefer the broadest official NSE label for the sector, while retaining
    # the more granular industry/basic-industry classification separately.
    broad_col = macro_col or sector_col
    detailed_col = industry_col or basic_industry_col
    out["nse_sector"] = raw[broad_col].fillna("").astype(str).str.strip() if broad_col else ""
    out["nse_industry"] = raw[detailed_col].fillna("").astype(str).str.strip() if detailed_col else ""
    out["nse_basic_industry"] = raw[basic_industry_col].fillna("").astype(str).str.strip() if basic_industry_col else ""
    out["industry"] = out["nse_industry"]
    if "series" in cols:
        out["series"] = raw[cols["series"]].astype(str).str.upper().str.strip()
        out = out[(out["series"].isin(["EQ", "BE", "SM"])) | out["series"].eq("")]
    out = out[out["symbol"].str.match(r"^[A-Z0-9&._-]+$")]
    out = out.drop_duplicates("symbol").reset_index(drop=True)
    if not 450 <= len(out) <= 520:
        raise ValueError(f"Expected roughly 500 constituents; received {len(out)}. Refusing to present a partial list as Nifty 500.")
    out["yahoo_ticker"] = out["symbol"] + ".NS"
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nifty500_universe() -> tuple[pd.DataFrame, str, str]:
    """Fetch and cache the current official Nifty 500 constituent CSV for one day."""
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126 Safari/537.36",
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.niftyindices.com/",
    }
    errors = []
    for url in UNIVERSE_URLS:
        try:
            response = requests.get(url, headers=headers, timeout=25)
            response.raise_for_status()
            frame = _clean_constituents(pd.read_csv(BytesIO(response.content)))
            fetched = datetime.now(timezone.utc).isoformat()
            try:
                frame.drop(columns=["yahoo_ticker"]).to_csv(APP_DIR / "nifty500_constituents_cache.csv", index=False)
            except Exception:
                pass
            return frame, url, fetched
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    cached_path = APP_DIR / "nifty500_constituents_cache.csv"
    if cached_path.exists():
        try:
            frame = _clean_constituents(pd.read_csv(cached_path))
            frame["yahoo_ticker"] = frame["symbol"] + ".NS"
            stamp = datetime.fromtimestamp(cached_path.stat().st_mtime, timezone.utc).isoformat()
            return frame, "Previously cached official constituent file (could not refresh)", stamp
        except Exception as exc:
            errors.append(f"local cache: {exc}")
    raise RuntimeError("Could not retrieve the official Nifty 500 constituent file. No Top 25 ranking has been generated. " + " | ".join(errors))


@st.cache_data(ttl=1800, show_spinner=False)
def download_price_chunk(tickers: tuple[str, ...]) -> pd.DataFrame:
    """Download a price chunk; the result is cached for 30 minutes."""
    if not tickers:
        return pd.DataFrame()
    data = yf.download(
        tickers=list(tickers), period="5y", interval="1d", auto_adjust=True,
        group_by="ticker", progress=False, threads=True, timeout=30,
    )
    return data if isinstance(data, pd.DataFrame) else pd.DataFrame()


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_profile_cached(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).get_info()
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def _ticker_frame(batch: pd.DataFrame, ticker: str, batch_tickers: tuple[str, ...]) -> pd.DataFrame:
    if batch.empty:
        return pd.DataFrame()
    if isinstance(batch.columns, pd.MultiIndex):
        levels0 = set(map(str, batch.columns.get_level_values(0)))
        levels1 = set(map(str, batch.columns.get_level_values(1)))
        if ticker in levels0:
            sub = batch[ticker].copy()
        elif ticker in levels1:
            sub = batch.xs(ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    elif len(batch_tickers) == 1:
        sub = batch.copy()
    else:
        return pd.DataFrame()
    sub.columns = [str(c).title() for c in sub.columns]
    required = {"Close", "High", "Low", "Volume"}
    if not required.issubset(sub.columns):
        return pd.DataFrame()
    sub = sub.dropna(subset=["Close"]).copy()
    try:
        sub.index = pd.to_datetime(sub.index).tz_localize(None)
    except Exception:
        pass
    # Exclude an unfinished current-session daily candle.
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    if len(sub) and pd.Timestamp(sub.index[-1]).date() == now_ist.date() and now_ist.hour < 15:
        sub = sub.iloc[:-1]
    return sub


def _safe_float(value, default=np.nan) -> float:
    try:
        val = float(value)
        return val if np.isfinite(val) else default
    except Exception:
        return default


def _metrics_for_price_frame(frame: pd.DataFrame) -> dict | None:
    if frame.empty or len(frame) < 260:
        return None
    close = frame["Close"].astype(float)
    high = frame["High"].astype(float)
    low = frame["Low"].astype(float)
    volume = frame["Volume"].fillna(0).astype(float)
    last = float(close.iloc[-1])
    if not np.isfinite(last) or last <= 0:
        return None
    logret = np.log(close / close.shift(1)).dropna()
    if len(logret) < 100:
        return None
    mom = {n: float(np.log(last / close.iloc[-n-1]) * 100) for n in (21, 63, 126, 252)}
    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50s = close.ewm(span=50, adjust=False).mean()
    ema50 = float(ema50s.iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - 100/(1+rs)).iloc[-1])
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist_pct = float((macd - macd_sig).iloc[-1] / last * 100)
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr_pct = float(tr.ewm(alpha=1/14, adjust=False).mean().iloc[-1] / last * 100)
    vol21 = float(logret.tail(21).std(ddof=1) * np.sqrt(252) * 100)
    vol63 = float(logret.tail(63).std(ddof=1) * np.sqrt(252) * 100)
    drawdown252 = float(last / close.tail(252).max() - 1)
    avg_turnover20 = float((close * volume).tail(20).mean())
    avg_turnover60 = float((close * volume).tail(60).mean())
    vol_ratio = float(volume.tail(5).mean() / max(volume.tail(60).mean(), 1))
    cmf_mult = ((close - low) - (high - close)) / (high-low).replace(0, np.nan)
    cmf20 = float((cmf_mult.fillna(0) * volume).tail(20).sum() / max(volume.tail(20).sum(), 1))
    trend = (0.25 if last > ema20 else 0) + (0.25 if last > ema50 else 0) + (0.30 if last > sma200 else 0) + (0.20 if ema20 > ema50 else 0)
    trend += 0.10 if macd_hist_pct > 0 else 0
    trend = min(1.1, trend)
    mom_blend = 0.4*mom[21] + 0.3*mom[63] + 0.2*mom[126] + 0.1*mom[252]
    return {
        "price": last, "date": str(pd.Timestamp(close.index[-1]).date()),
        "mom21": mom[21], "mom63": mom[63], "mom126": mom[126], "mom252": mom[252],
        "momentum_raw": mom_blend, "ema20": ema20, "ema50": ema50, "sma200": sma200,
        "rsi14": rsi if np.isfinite(rsi) else 50.0, "macd_hist_pct": macd_hist_pct,
        "atr_pct": atr_pct, "vol21": vol21, "vol63": vol63,
        "drawdown252_pct": drawdown252*100, "turnover20_cr": avg_turnover20/1e7,
        "turnover60_cr": avg_turnover60/1e7, "volume_ratio": vol_ratio,
        "cmf20": cmf20, "trend_raw": trend,
        "volume_raw": np.sign(mom[21]) * np.log(max(vol_ratio, 0.05)),
        "risk_raw": -(0.65*vol63 + 0.35*abs(drawdown252*100)),
    }


def _rank_score(series: pd.Series, higher_better: bool = True) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if not higher_better:
        values = -values
    result = values.rank(pct=True, method="average") * 100
    return result.fillna(50).clip(0, 100)


def _fetch_benchmark_return(horizon: str) -> tuple[float | None, str]:
    for ticker, label in [("^CRSLDX", "Nifty 500 index proxy"), ("^NSEI", "Nifty 50 fallback proxy")]:
        try:
            hist = yf.download(ticker, period="2y", interval="1d", auto_adjust=True, progress=False, threads=False, timeout=15)
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)
            c = hist["Close"].dropna()
            days = HORIZON_DAYS[horizon]
            if len(c) > days:
                return float(np.log(float(c.iloc[-1]) / float(c.iloc[-1-days]))*100), label
        except Exception:
            continue
    return None, "Cross-sectional median fallback"


def _profile_task(ticker: str) -> tuple[str, dict]:
    return ticker, fetch_profile_cached(ticker)


def _news_for_company(company: str, ticker: str) -> list[dict]:
    query = f'"{company}" India (order OR contract OR results OR government OR policy OR expansion OR tariff)'
    url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0 InvestResearch/2.0"}, timeout=10)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        out, seen = [], set()
        for entry in root.findall(".//item")[:8]:
            title = (entry.findtext("title") or "").strip()
            link = (entry.findtext("link") or "").strip()
            if not title or link in seen:
                continue
            seen.add(link)
            source = ""
            clean_title = title
            if " - " in title:
                clean_title, source = title.rsplit(" - ", 1)
            item = {
                "title": clean_title, "source": source, "link": link,
                "published": (entry.findtext("pubDate") or ""),
                "category": classify_event(clean_title), "tone": headline_tone(clean_title),
            }
            out.append(item)
        return out
    except Exception:
        return []


_SECTOR_ALIASES = {
    "basic materials": "Materials",
    "materials": "Materials",
    "technology": "Information Technology",
    "information technology": "Information Technology",
    "financial services": "Financial Services",
    "financials": "Financial Services",
    "consumer cyclical": "Consumer Discretionary",
    "consumer discretionary": "Consumer Discretionary",
    "consumer defensive": "Consumer Staples",
    "consumer staples": "Consumer Staples",
    "communication services": "Telecom & Media",
    "healthcare": "Healthcare",
    "health care": "Healthcare",
    "industrials": "Industrials",
    "real estate": "Real Estate",
    "realty": "Realty",
    "energy": "Energy",
    "utilities": "Utilities",
    "automobiles & auto components": "Automobile & Auto Components",
    "automobile and auto components": "Automobile & Auto Components",
    "automobile & auto components": "Automobile & Auto Components",
    "oil gas & consumable fuels": "Oil, Gas & Consumable Fuels",
    "oil, gas & consumable fuels": "Oil, Gas & Consumable Fuels",
    "fast moving consumer goods": "Fast Moving Consumer Goods",
    "capital goods": "Capital Goods",
    "construction materials": "Construction Materials",
    "construction": "Construction",
    "metals & mining": "Metals & Mining",
    "power": "Power",
    "services": "Services",
    "chemicals": "Chemicals",
    "consumer durables": "Consumer Durables",
    "consumer services": "Consumer Services",
    "media entertainment & publication": "Media, Entertainment & Publication",
    "telecommunication": "Telecommunication",
    "telecommunications": "Telecommunication",
    "diversified": "Diversified",
    "textiles": "Textiles",
    "fertilizers & pesticides": "Fertilizers & Pesticides",
    "paper, forest & jute products": "Paper, Forest & Jute Products",
}


def _present_label(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "unclassified", "n/a", "not available"}:
        return ""
    return text


def _infer_broad_sector(*labels: str) -> str:
    """Map Yahoo/NSE industry descriptions into readable broad sectors."""
    import re

    text = " | ".join(_present_label(value) for value in labels).lower()
    if not text:
        return ""

    # Specific patterns are deliberately checked before broad words such as
    # "finance", "construction" or "consumer" to avoid misclassification.
    rules = [
        (r"\b(bank|banking|public sector bank|private sector bank|small finance bank)\b", "Banking"),
        (r"\b(insurance|life insurance|general insurance)\b", "Insurance"),
        (r"\b(nbfc|non banking|housing finance|microfinance|asset management|capital market|stock broking|financial service|financial institution|lending|investment service)\b", "Financial Services"),
        (r"\b(automobile|automotive|auto component|auto ancillary|passenger car|commercial vehicle|two wheeler|three wheeler|tyre|tires)\b", "Automobiles & Auto Components"),
        (r"\b(pharma|pharmaceutical|drug|biotech|hospital|healthcare|health care|diagnostic|medical equipment|medical service)\b", "Healthcare"),
        (r"\b(software|it services|information technology|computer service|data processing|it consulting|systems integration|cloud service)\b", "Information Technology"),
        (r"\b(telecom|telecommunication|wireless|mobile network|media|entertainment|broadcast|publishing|advertising)\b", "Telecom & Media"),
        (r"\b(oil|gas|petroleum|refining|coal|fuel|power generation|electric utility|renewable|solar|wind energy)\b", "Energy"),
        (r"\b(utility|utilities|electricity distribution|water supply)\b", "Utilities"),
        (r"\b(real estate|realty|property development|reit)\b", "Real Estate"),
        (r"\b(logistics|transport|shipping|port operation|airline|aviation|railway|warehousing|courier)\b", "Logistics & Transportation"),
        (r"\b(defence|defense|aerospace|shipbuilding|engineering|capital goods|industrial products|heavy machinery|electrical equipment|construction and engineering|infrastructure)\b", "Industrials & Infrastructure"),
        (r"\b(steel|iron|aluminium|aluminum|copper|metal|mining|cement|building material|glass|paper|packaging|chemicals|fertili[sz]er|agro chemical|paint|petrochemical)\b", "Materials & Chemicals"),
        (r"\b(fmcg|food product|beverage|dairy|personal care|household product|consumer staple|tobacco|packaged food)\b", "Consumer Staples"),
        (r"\b(retail|consumer service|hotel|hospitality|tourism|restaurant|textile|apparel|footwear|consumer durable|home appliance|electronics)\b", "Consumer Discretionary"),
        (r"\b(agriculture|agro|farm|seed|crop|sugar|plantation)\b", "Agriculture & Allied"),
    ]
    for pattern, sector in rules:
        if re.search(pattern, text):
            return sector

    # If the profile's broad sector is already a recognised label, preserve it.
    for label in labels:
        cleaned = _present_label(label)
        if cleaned and cleaned.lower() in _SECTOR_ALIASES:
            return _SECTOR_ALIASES[cleaned.lower()]
    return ""


def resolve_sector(info: dict | None, nse_sector: str = "", nse_industry: str = "", fallback_name: str = "") -> tuple[str, str]:
    """Resolve the displayed sector using NSE classification first, Yahoo second.

    The official Nifty 500 constituent CSV has an Industry category (for
    example Financial Services, Capital Goods, Healthcare, Power and Realty).
    That India-specific classification is preferred over Yahoo's broader
    international sector taxonomy when it is available.
    """
    info = info or {}
    yahoo_sector = _present_label(info.get("sector"))
    yahoo_industry = _present_label(info.get("industry"))
    official_sector = _present_label(nse_sector)
    official_industry = _present_label(nse_industry)

    sector_source = official_sector or official_industry or yahoo_sector or yahoo_industry
    sector = _SECTOR_ALIASES.get(sector_source.lower(), sector_source) if sector_source else ""
    if not sector:
        sector = _infer_broad_sector(yahoo_sector, yahoo_industry)
    if not sector:
        sector = "Sector data unavailable"

    industry = yahoo_industry or official_industry
    return sector, industry



def lookup_nse_classification(symbol: str) -> tuple[str, str]:
    """Return the official Nifty 500 sector/industry labels for a symbol."""
    clean_symbol = str(symbol or "").strip().upper().replace(".NS", "").replace(".BO", "")
    if not clean_symbol:
        return "", ""
    try:
        universe, _, _ = fetch_nifty500_universe()
        match = universe.loc[universe["symbol"].astype(str).str.upper() == clean_symbol]
        if not match.empty:
            row = match.iloc[0]
            return _present_label(row.get("nse_sector", "")), _present_label(row.get("nse_industry", row.get("industry", "")))
    except Exception:
        pass
    return "", ""


def _normalise_info(info: dict, fallback_name: str, nse_sector: str = "", nse_industry: str = "") -> dict:
    sector, industry = resolve_sector(info, nse_sector, nse_industry, fallback_name)
    return {
        "company": str(info.get("longName") or info.get("shortName") or fallback_name),
        "sector": sector,
        "industry": industry,
        "sector_source": "NSE constituent classification" if (_present_label(nse_sector) or _present_label(nse_industry)) else "Yahoo Finance" if _present_label(info.get("sector")) else "Yahoo industry / fallback",
        "market_cap": _safe_float(info.get("marketCap")),
        "trailing_pe": _safe_float(info.get("trailingPE")),
        "forward_pe": _safe_float(info.get("forwardPE")),
        "price_to_book": _safe_float(info.get("priceToBook")),
        "ev_ebitda": _safe_float(info.get("enterpriseToEbitda")),
        "roe": _safe_float(info.get("returnOnEquity")),
        "roa": _safe_float(info.get("returnOnAssets")),
        "operating_margin": _safe_float(info.get("operatingMargins")),
        "profit_margin": _safe_float(info.get("profitMargins")),
        "revenue_growth": _safe_float(info.get("revenueGrowth")),
        "earnings_growth": _safe_float(info.get("earningsGrowth")),
        "debt_to_equity": _safe_float(info.get("debtToEquity")),
        "free_cashflow": _safe_float(info.get("freeCashflow")),
        "operating_cashflow": _safe_float(info.get("operatingCashflow")),
        "total_revenue": _safe_float(info.get("totalRevenue")),
        "net_income": _safe_float(info.get("netIncomeToCommon")),
        "current_ratio": _safe_float(info.get("currentRatio")),
        "quick_ratio": _safe_float(info.get("quickRatio")),
        "gross_margin": _safe_float(info.get("grossMargins")),
        "earnings_quarterly_growth": _safe_float(info.get("earningsQuarterlyGrowth")),
        "beta": _safe_float(info.get("beta")),
        "analyst_target": _safe_float(info.get("targetMeanPrice")),
        "forward_eps": _safe_float(info.get("forwardEps")),
        "long_summary": str(info.get("longBusinessSummary") or ""),
    }


def _build_profile_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Build quality/growth/valuation scores from comparable, ranked metrics.

    Each ratio is ranked independently, avoiding the error of averaging raw
    ratios with incompatible units (e.g. ROE fractions and debt/equity percent).
    Sector-relative ranks are used where at least five peers are available.
    """
    out = frame.copy()
    sector = out["sector"].fillna("Sector data unavailable").astype(str)
    finance_mask = sector.str.contains("financial|bank|insurance", case=False, regex=True, na=False)

    def component_rank(column: str, higher: bool = True, sector_relative: bool = True) -> pd.Series:
        values = pd.to_numeric(out[column], errors="coerce")
        if not higher:
            values = -values
        overall = values.rank(pct=True, method="average") * 100
        if not sector_relative:
            return overall
        peer_rank = pd.Series(index=out.index, dtype=float)
        groups = sector.groupby(sector).groups
        for _, indexes in groups.items():
            ix = list(indexes)
            if len(ix) >= 5:
                peer_rank.loc[ix] = values.loc[ix].rank(pct=True, method="average") * 100
            else:
                peer_rank.loc[ix] = overall.loc[ix]
        return peer_rank

    # Compute ranks only for fields with meaningful directionality.
    # Negative/zero valuation multiples are not meaningful "cheapness" signals.
    for col in ["forward_pe", "trailing_pe", "price_to_book", "ev_ebitda"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] <= 0, col] = np.nan

    rank_columns = {
        "roe": component_rank("roe"),
        "roa": component_rank("roa"),
        "operating_margin": component_rank("operating_margin"),
        "profit_margin": component_rank("profit_margin"),
        "gross_margin": component_rank("gross_margin"),
        "debt_to_equity": component_rank("debt_to_equity", higher=False),
        "revenue_growth": component_rank("revenue_growth"),
        "earnings_growth": component_rank("earnings_growth"),
        "earnings_quarterly_growth": component_rank("earnings_quarterly_growth"),
        "forward_pe": component_rank("forward_pe", higher=False),
        "trailing_pe": component_rank("trailing_pe", higher=False),
        "ev_ebitda": component_rank("ev_ebitda", higher=False),
        "price_to_book": component_rank("price_to_book", higher=False),
    }
    for name, values in rank_columns.items():
        out[f"_{name}_rank"] = values

    cfo_pat = pd.Series(np.nan, index=out.index, dtype=float)
    valid_cfo = out["operating_cashflow"].notna() & out["net_income"].notna() & (out["net_income"] > 0)
    cfo_pat.loc[valid_cfo] = out.loc[valid_cfo, "operating_cashflow"] / out.loc[valid_cfo, "net_income"]
    out["_cfo_pat_rank"] = component_rank_from_values(cfo_pat, sector)

    quality_scores, growth_scores, valuation_scores, data_counts = [], [], [], []
    for idx, row in out.iterrows():
        qkeys = ["_roe_rank", "_operating_margin_rank", "_profit_margin_rank", "_gross_margin_rank", "_debt_to_equity_rank", "_cfo_pat_rank"]
        if finance_mask.loc[idx]:
            qkeys = ["_roe_rank", "_roa_rank", "_profit_margin_rank"]
        gkeys = ["_revenue_growth_rank", "_earnings_growth_rank", "_earnings_quarterly_growth_rank"]
        vkeys = ["_forward_pe_rank", "_trailing_pe_rank", "_price_to_book_rank"] if finance_mask.loc[idx] else ["_forward_pe_rank", "_trailing_pe_rank", "_ev_ebitda_rank"]
        qvals = [row[k] for k in qkeys if pd.notna(row[k])]
        gvals = [row[k] for k in gkeys if pd.notna(row[k])]
        vvals = [row[k] for k in vkeys if pd.notna(row[k])]
        quality_scores.append(float(np.mean(qvals)) if qvals else 50.0)
        growth_scores.append(float(np.mean(gvals)) if gvals else 50.0)
        valuation_scores.append(float(np.mean(vvals)) if vvals else 50.0)
        data_counts.append(sum(pd.notna(row.get(k)) for k in [
            "roe", "roa", "operating_margin", "profit_margin", "gross_margin",
            "revenue_growth", "earnings_growth", "forward_pe", "trailing_pe",
            "debt_to_equity", "operating_cashflow", "net_income",
        ]))
    out["quality_score"] = quality_scores
    out["growth_score"] = growth_scores
    out["valuation_score"] = valuation_scores
    out["financial_fields_available"] = data_counts
    out["data_quality_score"] = (out["financial_fields_available"] / 12 * 100).clip(0, 100)
    return out


def component_rank_from_values(values: pd.Series, sector: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    overall = values.rank(pct=True, method="average") * 100
    peer_rank = pd.Series(index=values.index, dtype=float)
    for _, indexes in sector.groupby(sector).groups.items():
        ix = list(indexes)
        if len(ix) >= 5:
            peer_rank.loc[ix] = values.loc[ix].rank(pct=True, method="average") * 100
        else:
            peer_rank.loc[ix] = overall.loc[ix]
    return peer_rank


def _profile_and_events(candidates: pd.DataFrame, progress: Callable[[float, str], None] | None = None) -> pd.DataFrame:
    symbols = candidates["yahoo_ticker"].tolist()
    profiles = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_profile_task, s): s for s in symbols}
        done = 0
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                _, info = future.result()
                source_row = candidates.loc[candidates["yahoo_ticker"] == ticker].iloc[0]
                profiles[ticker] = _normalise_info(
                    info or {}, ticker.replace(".NS", ""),
                    str(source_row.get("nse_sector", "") or ""),
                    str(source_row.get("nse_industry", source_row.get("industry", "")) or ""),
                )
            except Exception:
                source_rows = candidates.loc[candidates["yahoo_ticker"] == ticker]
                source_row = source_rows.iloc[0] if not source_rows.empty else pd.Series(dtype=object)
                profiles[ticker] = _normalise_info(
                    {}, ticker.replace(".NS", ""),
                    str(source_row.get("nse_sector", "") or ""),
                    str(source_row.get("nse_industry", source_row.get("industry", "")) or ""),
                )
            done += 1
            if progress and done % 10 == 0:
                progress(0.55 + 0.18*done/max(len(symbols), 1), f"Reading company profiles: {done}/{len(symbols)}")
    rows = []
    for _, row in candidates.iterrows():
        profile = profiles.get(
            row["yahoo_ticker"],
            _normalise_info(
                {}, row["company"], str(row.get("nse_sector", "") or ""),
                str(row.get("nse_industry", row.get("industry", "")) or ""),
            ),
        )
        rows.append({**row.to_dict(), **profile})
    out = pd.DataFrame(rows)
    out = _build_profile_scores(out)

    # External headlines are checked for the strongest 55 candidates; headline labels are triage only.
    event_pool = out.sort_values("preliminary_score", ascending=False).head(55)
    event_map = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_news_for_company, str(row["company"]), str(row["yahoo_ticker"])): row["yahoo_ticker"]
            for _, row in event_pool.iterrows()
        }
        done = 0
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                event_map[ticker] = future.result()
            except Exception:
                event_map[ticker] = []
            done += 1
            if progress and done % 10 == 0:
                progress(0.73 + 0.10*done/max(len(futures), 1), f"Checking company news: {done}/{len(futures)}")
    out["news"] = out["yahoo_ticker"].map(lambda s: event_map.get(s, []))
    event_scores = []
    event_counts = []
    for items in out["news"]:
        positive = sum(str(x.get("tone", "")).startswith("Positive") for x in items)
        negative = sum(str(x.get("tone", "")).startswith("Negative") for x in items)
        event_scores.append(float(np.clip(50 + positive*10 - negative*14, 0, 100)) if items else 50.0)
        event_counts.append(len(items))
    out["event_score"] = event_scores
    out["event_count"] = event_counts
    return out


def _fetch_macro_events() -> list[dict]:
    query = "India government policy RBI interest rate crude oil geopolitics trade tariff corporate sectors"
    url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0 InvestResearch/2.0"}, timeout=10)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        events = []
        for entry in root.findall(".//item")[:12]:
            title = (entry.findtext("title") or "").strip()
            if not title:
                continue
            source = ""
            clean_title = title
            if " - " in title:
                clean_title, source = title.rsplit(" - ", 1)
            events.append({
                "title": clean_title, "source": source,
                "link": (entry.findtext("link") or "").strip(),
                "published": (entry.findtext("pubDate") or ""),
                "category": classify_event(clean_title), "tone": headline_tone(clean_title),
            })
        return events
    except Exception:
        return []



def _ranking_reasons(row: pd.Series, horizon: str, return_col: str, benchmark_label: str) -> list[str]:
    """Create company-specific, fact-led ranking reasons from this stock's own data."""
    reasons: list[str] = []
    price = _safe_float(row.get("price"))
    sma200 = _safe_float(row.get("sma200"))
    ema20 = _safe_float(row.get("ema20"))
    ema50 = _safe_float(row.get("ema50"))
    if np.isfinite(price) and np.isfinite(sma200) and price > sma200:
        reasons.append(f"The share price (₹{price:,.2f}) is above its 200-day average (₹{sma200:,.2f}), indicating a positive long-term trend.")
    if np.isfinite(ema20) and np.isfinite(ema50) and ema20 > ema50:
        reasons.append(f"The short-term average (₹{ema20:,.2f}) is above the medium-term average (₹{ema50:,.2f}), showing improving price momentum.")

    horizon_log_return = _safe_float(row.get(return_col))
    if np.isfinite(horizon_log_return):
        horizon_return = float(np.expm1(horizon_log_return / 100.0) * 100.0)
        if horizon_return > 0.5:
            reasons.append(f"The share price has gained {horizon_return:.1f}% over the last {horizon.lower()}.")
        elif horizon_return < -0.5 and _safe_float(row.get("relative_raw"), 0.0) > 0:
            reasons.append(f"Although the share price has been weak, it has held up better than the comparison market over the last {horizon.lower()}.")

    relative = _safe_float(row.get("relative_raw"), 0.0)
    if relative > 0:
        if "fallback" in str(benchmark_label).lower():
            reasons.append(f"Its performance has been stronger than the average share in the screened group over the last {horizon.lower()}.")
        else:
            reasons.append(f"It has performed better than the wider market over the last {horizon.lower()}.")

    revenue_growth = _safe_float(row.get("revenue_growth"))
    earnings_growth = _safe_float(row.get("earnings_growth"))
    if np.isfinite(revenue_growth) and revenue_growth > 0:
        reasons.append(f"Latest reported revenue growth is {revenue_growth * 100:.1f}%.")
    if np.isfinite(earnings_growth) and earnings_growth > 0:
        reasons.append(f"Latest reported earnings growth is {earnings_growth * 100:.1f}%.")

    roe = _safe_float(row.get("roe"))
    if np.isfinite(roe) and roe >= 0.15:
        reasons.append(f"Reported return on equity is {roe * 100:.1f}%, indicating good use of shareholders’ funds.")

    if _safe_float(row.get("risk_score"), 50.0) >= 70:
        reasons.append("Recent price movements have been steadier than those of many other screened shares.")
    turnover = _safe_float(row.get("turnover20_cr"))
    if np.isfinite(turnover) and _safe_float(row.get("liquidity_score"), 0.0) >= 70:
        reasons.append(f"Average daily traded value is around ₹{turnover:,.1f} crore, supporting easier buying and selling.")

    forward_pe = _safe_float(row.get("forward_pe"))
    if np.isfinite(forward_pe) and forward_pe > 0 and _safe_float(row.get("valuation_score"), 0.0) >= 70:
        reasons.append(f"Its forward price-to-earnings valuation is about {forward_pe:.1f} times and compares favourably within the screened group.")

    # Retain only the most useful facts, avoiding generic repeated filler on every stock.
    if not reasons:
        reasons.append("It ranked well after combining its available price trend, financial profile, trading activity and risk measures.")
    return reasons[:6]

def scan_nifty500(horizon: str, progress: Callable[[float, str], None] | None = None) -> dict:
    if horizon not in HORIZON_DAYS:
        raise ValueError("Unsupported holding horizon.")
    universe, universe_source, universe_timestamp = fetch_nifty500_universe()
    all_tickers = tuple(universe["yahoo_ticker"].tolist())
    price_rows = []
    price_frames: dict[str, pd.DataFrame] = {}
    batch_size = 50
    batches = [all_tickers[i:i+batch_size] for i in range(0, len(all_tickers), batch_size)]
    for ix, batch_symbols in enumerate(batches, start=1):
        batch_data = download_price_chunk(tuple(batch_symbols))
        for ticker in batch_symbols:
            frame = _ticker_frame(batch_data, ticker, tuple(batch_symbols))
            if frame.empty:
                continue
            metrics = _metrics_for_price_frame(frame)
            if metrics is None:
                continue
            sym = ticker.replace(".NS", "")
            match = universe.loc[universe["symbol"] == sym]
            base = match.iloc[0].to_dict() if not match.empty else {"symbol": sym, "company": sym, "industry": ""}
            price_rows.append({**base, **metrics})
            price_frames[ticker] = frame
        if progress:
            progress(0.05 + 0.43*ix/max(len(batches), 1), f"Downloading Nifty 500 price history: batch {ix}/{len(batches)} · {len(price_rows)} securities usable")
        time.sleep(0.15)

    price_frame = pd.DataFrame(price_rows)
    if price_frame.empty or len(price_frame) < 350:
        raise RuntimeError(f"Only {len(price_frame)} of {len(universe)} Nifty 500 constituents have usable price history. The scanner will not label a partial scan as a complete Top 25. Try again later or check Yahoo Finance availability.")

    benchmark_return, benchmark_label = _fetch_benchmark_return(horizon)
    return_col = {"1 month": "mom21", "3 months": "mom63", "6 months": "mom126", "1 year": "mom252"}[horizon]
    if benchmark_return is None:
        benchmark_return = float(price_frame[return_col].median())
    price_frame["relative_raw"] = price_frame[return_col] - benchmark_return
    price_frame["trend_score"] = _rank_score(price_frame["trend_raw"])
    price_frame["momentum_score"] = _rank_score(price_frame[return_col])
    price_frame["relative_score"] = _rank_score(price_frame["relative_raw"])
    price_frame["volume_score"] = _rank_score(price_frame["volume_raw"])
    price_frame["risk_score"] = _rank_score(price_frame["risk_raw"])
    price_frame["liquidity_score"] = _rank_score(np.log1p(price_frame["turnover20_cr"].clip(lower=0)))
    # Use a broad horizon-weighted pre-screen to select candidates for slower profile/event/forecast checks.
    pre_weights = {
        # Keep the broad pre-screen balanced so liquidity alone cannot dominate
        # and remove otherwise promising mid/small-cap candidates prematurely.
        "1 month": (0.22, 0.22, 0.20, 0.12, 0.14, 0.10),
        "3 months": (0.18, 0.19, 0.18, 0.10, 0.17, 0.16),
        "6 months": (0.14, 0.15, 0.15, 0.08, 0.20, 0.26),
        "1 year": (0.12, 0.12, 0.14, 0.06, 0.22, 0.32),
    }[horizon]
    # Preliminary candidate selection is a two-stage computation; no company is called a final pick yet.
    price_frame["preliminary_score"] = (
        pre_weights[0]*price_frame["trend_score"] + pre_weights[1]*price_frame["momentum_score"] +
        pre_weights[2]*price_frame["relative_score"] + pre_weights[3]*price_frame["volume_score"] +
        pre_weights[4]*price_frame["risk_score"] + pre_weights[5]*price_frame["liquidity_score"]
    )
    candidate_n = min(180, len(price_frame))
    candidates = price_frame.nlargest(candidate_n, "preliminary_score").copy()
    if progress:
        progress(0.53, f"Price/technical pre-screen complete: {candidate_n} candidates from {len(price_frame)} securities")
    candidates = _profile_and_events(candidates, progress)

    # Forecast every financially enriched candidate. Failed forecasts are excluded
    # from the final shortlist rather than silently receiving a placeholder target.
    forecast_n = len(candidates)
    forecast_candidates = candidates.nlargest(forecast_n, "preliminary_score").copy()
    forecasts = {}
    for i, (_, row) in enumerate(forecast_candidates.iterrows(), start=1):
        ticker = str(row["yahoo_ticker"])
        frame = price_frames.get(ticker)
        try:
            ind = calculate_indicators(frame)
            negative = sum(str(x.get("tone", "")).startswith("Negative") for x in row.get("news", []))
            fm = forecast_price(ind, HORIZON_DAYS[horizon], headline_risk_multiplier=min(1.15, 1+0.025*negative), n_paths=700)
            forecasts[ticker] = {k: v for k, v in fm.items() if k != "paths"}
        except Exception:
            forecasts[ticker] = {}
        if progress and i % 10 == 0:
            progress(0.83 + 0.14*i/max(forecast_n, 1), f"Running horizon forecasts: {i}/{forecast_n}")

    candidates["forecast"] = candidates["yahoo_ticker"].map(lambda s: forecasts.get(s, {}))
    candidates["forecast_available"] = candidates["forecast"].map(
        lambda f: isinstance(f, dict) and np.isfinite(_safe_float(f.get("median_price"), np.nan))
    )
    candidates["forecast_return"] = candidates["forecast"].map(lambda f: _safe_float(f.get("expected_return_pct")) if isinstance(f, dict) else np.nan)
    candidates = candidates[candidates["forecast_available"]].copy()
    if len(candidates) < 25:
        raise RuntimeError(f"Only {len(candidates)} candidates received usable forecasts. Invest will not fill the Top 25 with missing or invented targets.")
    candidates["forecast_score"] = _rank_score(candidates["forecast_return"])
    weights = HORIZON_WEIGHTS[horizon]
    for component in ["quality", "growth", "valuation"]:
        if component + "_score" not in candidates:
            candidates[component + "_score"] = 50.0
        candidates[component + "_score"] = candidates[component + "_score"].fillna(50)
    candidates["governance_score"] = 50.0  # unverified, deliberately neutral; not a clean bill of health
    components = {
        "trend": candidates["trend_score"], "momentum": candidates["momentum_score"],
        "relative": candidates["relative_score"], "volume": candidates["volume_score"],
        "risk": candidates["risk_score"], "liquidity": candidates["liquidity_score"],
        "quality": candidates["quality_score"], "growth": candidates["growth_score"],
        "valuation": candidates["valuation_score"], "events": candidates["event_score"],
        "governance": candidates["governance_score"], "forecast": candidates["forecast_score"],
    }
    candidates["raw_factor_score"] = sum(components[k]*v/100 for k, v in weights.items())
    # Incomplete vendor profiles reduce, but never inflate, a candidate's score.
    # This does not replace manual filing checks or establish governance quality.
    coverage_factor = 0.80 + 0.20 * candidates["data_quality_score"].fillna(0).clip(0, 100) / 100
    candidates["overall_score"] = candidates["raw_factor_score"] * coverage_factor
    candidates = candidates.sort_values("overall_score", ascending=False).reset_index(drop=True)
    final = candidates.head(25).copy()

    output_rows = []
    financial_keys = [
        "market_cap", "trailing_pe", "forward_pe", "price_to_book", "ev_ebitda",
        "roe", "roa", "operating_margin", "profit_margin", "gross_margin",
        "revenue_growth", "earnings_growth", "debt_to_equity", "current_ratio",
        "quick_ratio", "free_cashflow", "operating_cashflow", "total_revenue",
        "net_income", "beta", "analyst_target", "forward_eps",
    ]
    for rank, (_, row) in enumerate(final.iterrows(), start=1):
        fc = row.get("forecast") if isinstance(row.get("forecast"), dict) else {}
        reasons = _ranking_reasons(row, horizon, return_col, benchmark_label)
        financial_indicators = {
            key: (float(row[key]) if key in row and pd.notna(row[key]) else None)
            for key in financial_keys
        }
        output_rows.append({
            "rank": rank, "symbol": row["symbol"], "ticker": row["yahoo_ticker"],
            "company": row["company"], "sector": row.get("sector") or row.get("industry") or "Sector data unavailable",
            "industry": row.get("industry", ""), "score": round(float(row["overall_score"]), 1),
            "price": round(float(row["price"]), 2), "price_date": row["date"],
            "expected_return_pct": round(_safe_float(fc.get("expected_return_pct"), 0.0), 2),
            "median_price": round(_safe_float(fc.get("median_price"), row["price"]), 2),
            "low60": round(_safe_float(fc.get("low60"), row["price"]), 2),
            "high60": round(_safe_float(fc.get("high60"), row["price"]), 2),
            "low90": round(_safe_float(fc.get("low90"), row["price"]), 2),
            "high90": round(_safe_float(fc.get("high90"), row["price"]), 2),
            "prob_positive_pct": round(_safe_float(fc.get("prob_positive_pct"), 50.0), 1),
            "std_return_pct": round(_safe_float(fc.get("std_return_pct"), np.nan), 2),
            "rsi14": round(float(row["rsi14"]), 1), "vol63_pct": round(float(row["vol63"]), 1),
            "turnover20_cr": round(float(row["turnover20_cr"]), 2),
            "quality_score": round(float(row["quality_score"]), 1),
            "growth_score": round(float(row["growth_score"]), 1),
            "valuation_score": round(float(row["valuation_score"]), 1),
            "technical_score": round(float((row["trend_score"]+row["momentum_score"]+row["relative_score"])/3), 1),
            "event_score": round(float(row["event_score"]), 1),
            "forward_pe": _safe_float(row.get("forward_pe")), "trailing_pe": _safe_float(row.get("trailing_pe")),
            "roe": _safe_float(row.get("roe")), "revenue_growth": _safe_float(row.get("revenue_growth")),
            "earnings_growth": _safe_float(row.get("earnings_growth")),
            "financial_fields_available": int(row.get("financial_fields_available", 0)),
            "financial_data_coverage_pct": round(float(row.get("data_quality_score", 0)), 1),
            "financial_indicators": financial_indicators,
            "data_coverage_adjusted_score": round(float(row.get("overall_score", 0)), 1),
            "governance_status": "Manual verification required – not automatically cleared",
            "reasons": reasons, "news": row.get("news", []),
            "forecast_method": "Ridge + shrunk momentum + 5-day historical block bootstrap (exploratory, uncalibrated)",
        })
    macro_events = _fetch_macro_events()
    result = {
        "scan_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "horizon": horizon, "horizon_days": HORIZON_DAYS[horizon],
        "universe": "Nifty 500", "constituent_count": len(universe),
        "price_coverage": len(price_frame), "profile_candidate_count": len(candidates),
        "profile_data_count": int(candidates["financial_fields_available"].gt(0).sum()),
        "price_data_date": str(price_frame["date"].max()),
        "universe_source": universe_source, "universe_retrieved_at": universe_timestamp,
        "benchmark_return_pct": float(benchmark_return), "benchmark_label": benchmark_label,
        "weights": weights, "methodology_version": "Invest-Nifty500-HorizonRank-1.1",
        "macro_events": macro_events,
        "limitations": [
            "Price/technical factors were calculated for all usable Nifty 500 constituents.",
            "The deeper Yahoo financial-profile pass was applied to the top 180 price/technical pre-screen candidates, not all 500; company-headline checks were applied to the top 55 of those candidates.",
            "A data-coverage adjustment reduces scores for incomplete financial profiles, but missing profile values are not a substitute for audited accounts or exchange filings.",
            "Yahoo Finance is an unofficial data source; fundamentals can be incomplete or stale.",
            "Promoter pledge, auditor, related-party and full exchange-disclosure governance checks are not automated; manual review is required.",
            "External headlines are keyword triage, not verified causal impact analysis. Order books are not comprehensively extracted.",
            "Forecast ranges are exploratory and not yet historically calibrated. They are not proven confidence intervals.",
        ],
        "top25": output_rows,
    }
    if progress:
        progress(1.0, "Dynamic Top 25 ranking completed.")
    return result
