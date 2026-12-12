from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
import yfinance as yf

from market_data import (
    HORIZONS, build_reasons, calculate_indicators, fetch_company_info,
    fetch_company_name, fetch_history, fetch_news, forecast_price,
    format_financials, make_prediction_id, now_iso, technical_reasons,
)
from storage import (
    get_outcome, init_storage, list_predictions, save_outcome,
    save_prediction, save_ranking_scan, list_ranking_scans,
)
from scanner import (
    scan_nifty500, fetch_nifty500_universe, download_price_chunk,
    lookup_nse_classification, resolve_sector,
)


st.set_page_config(page_title="Invest (V1.0)", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.05rem; padding-bottom: 2.2rem; max-width: 1480px;}
[data-testid="stMetric"] {background: #ffffff; border: 1px solid #e6ebf2; padding: 0.85rem 1rem; border-radius: 14px; box-shadow: 0 2px 8px rgba(18,38,63,.035);}
[data-testid="stMetricLabel"] {font-size: .84rem; color: #596579;}
[data-testid="stMetricValue"] {font-size: 1.45rem; font-weight: 700; color: #14243a;}
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 650; min-height: 2.65rem;}
div[data-testid="stExpander"] {border: 1px solid #e6ebf2; border-radius: 12px; overflow: hidden;}
.invest-hero {background: linear-gradient(115deg,#10243b 0%,#1e4968 100%); color: white; padding: 1.2rem 1.4rem; border-radius: 16px; margin: .15rem 0 1.2rem 0; box-shadow: 0 5px 18px rgba(16,36,59,.12);}
.invest-title {font-size: 1.7rem; font-weight: 800; letter-spacing: -.03em; margin: 0;}
.invest-subtitle {font-size: .9rem; color: #d9e6f0; margin-top: .25rem;}
.invest-version {display: inline-block; vertical-align: middle; font-size: .72rem; background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.28); padding: .18rem .5rem; border-radius: 20px; margin-left: .45rem; letter-spacing: .03em;}
.section-note {color: #65748a; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)


def _get_secret(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    try:
        value = st.secrets.get(name, value)
    except Exception:
        pass
    return str(value or "")


# Optional single-user gate. Configure APP_PASSWORD in Streamlit secrets for a private personal app.
APP_PASSWORD = _get_secret("APP_PASSWORD")
if _get_secret("SUPABASE_SERVICE_ROLE_KEY") and not APP_PASSWORD:
    st.error("Security setup incomplete: configure APP_PASSWORD in Streamlit Secrets before enabling Supabase service-role storage.")
    st.stop()
if APP_PASSWORD and not st.session_state.get("authenticated", False):
    st.title("Invest (V1.0)")
    st.caption("Personal stock research terminal")
    with st.form("login_form"):
        entered = st.text_input("App password", type="password")
        submitted = st.form_submit_button("Unlock Invest", use_container_width=True)
        if submitted:
            if entered == APP_PASSWORD:
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.error("Incorrect password.")
    st.stop()

init_storage()



def money(value: float) -> str:
    return f"₹{value:,.2f}"


def pct(value: float) -> str:
    return f"{value:+.2f}%"


def display_time(value: str, date_only: bool = False) -> str:
    """Convert stored UTC timestamps to readable India local time."""
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        return str(value or "Date not available")
    parsed = parsed.tz_convert("Asia/Kolkata")
    return parsed.strftime("%d %b %Y" if date_only else "%d %b %Y, %I:%M:%S %p IST")


def price_band(low, high) -> str:
    try:
        lo, hi = float(low), float(high)
        if np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi >= lo:
            return f"{money(lo)} – {money(hi)}"
    except (TypeError, ValueError):
        pass
    return "Not available"


def financial_indicator_table(indicators: dict) -> pd.DataFrame:
    """Turn vendor profile values into plain-language labels and consistent units."""
    indicators = indicators or {}
    definitions = [
        ("Market capitalisation", "market_cap", "crore"),
        ("Trailing P/E", "trailing_pe", "multiple"),
        ("Forward P/E", "forward_pe", "multiple"),
        ("Price-to-book", "price_to_book", "multiple"),
        ("Enterprise value / EBITDA", "ev_ebitda", "multiple"),
        ("Return on equity", "roe", "fraction_pct"),
        ("Return on assets", "roa", "fraction_pct"),
        ("Operating margin", "operating_margin", "fraction_pct"),
        ("Net profit margin", "profit_margin", "fraction_pct"),
        ("Gross margin", "gross_margin", "fraction_pct"),
        ("Revenue growth", "revenue_growth", "fraction_pct"),
        ("Earnings growth", "earnings_growth", "fraction_pct"),
        ("Debt-to-equity (reported)", "debt_to_equity", "reported_pct"),
        ("Current ratio", "current_ratio", "multiple"),
        ("Quick ratio", "quick_ratio", "multiple"),
        ("Free cash flow", "free_cashflow", "crore"),
        ("Operating cash flow", "operating_cashflow", "crore"),
        ("Total revenue", "total_revenue", "crore"),
        ("Net income", "net_income", "crore"),
        ("Beta (share-price movement)", "beta", "number"),
        ("Analyst target price", "analyst_target", "currency"),
        ("Forward EPS", "forward_eps", "currency"),
    ]
    rows = []
    for label, key, kind in definitions:
        value = indicators.get(key)
        try:
            value = float(value)
            if not np.isfinite(value):
                continue
            if kind == "crore":
                shown = f"₹{value / 1e7:,.2f} crore"
            elif kind == "currency":
                shown = f"₹{value:,.2f}"
            elif kind == "multiple":
                shown = f"{value:.2f}x"
            elif kind == "fraction_pct":
                shown = f"{value * 100:.1f}%"
            elif kind == "reported_pct":
                shown = f"{value:.1f}%"
            else:
                shown = f"{value:.2f}"
            rows.append({"Financial indicator": label, "Latest reported value": shown})
        except (TypeError, ValueError, OverflowError):
            continue
    # Compatibility with ranking snapshots created before this version.
    if not rows:
        legacy = {
            "Forward P/E": indicators.get("forward_pe"),
            "Trailing P/E": indicators.get("trailing_pe"),
            "Return on equity": indicators.get("roe"),
            "Revenue growth": indicators.get("revenue_growth"),
            "Earnings growth": indicators.get("earnings_growth"),
        }
        for label, value in legacy.items():
            try:
                val = float(value)
                if np.isfinite(val):
                    shown = f"{val * 100:.1f}%" if label in {"Return on equity", "Revenue growth", "Earnings growth"} else f"{val:.1f}x"
                    rows.append({"Financial indicator": label, "Latest reported value": shown})
            except (TypeError, ValueError):
                pass
    return pd.DataFrame(rows, columns=["Financial indicator", "Latest reported value"])


def render_price_chart(ind: pd.DataFrame) -> None:
    data = ind.tail(220).copy()
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
        row_heights=[0.55, 0.14, 0.16, 0.15],
        subplot_titles=("Price, trend and Bollinger bands", "Volume", "RSI (14)", "MACD"),
    )
    fig.add_trace(go.Candlestick(
        x=data.index, open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"],
        name="Price", increasing_line_color="#16a085", decreasing_line_color="#d35454",
    ), row=1, col=1)
    for col, name, color in [("EMA20", "EMA 20", "#f39c12"), ("EMA50", "EMA 50", "#3498db"), ("SMA200", "SMA 200", "#9b59b6")]:
        if col in data and data[col].notna().any():
            fig.add_trace(go.Scatter(x=data.index, y=data[col], mode="lines", name=name, line=dict(width=1.3, color=color)), row=1, col=1)
    if data["BBUpper"].notna().any():
        fig.add_trace(go.Scatter(x=data.index, y=data["BBUpper"], line=dict(width=0.8, color="rgba(120,120,120,.5)"), name="BB upper"), row=1, col=1)
        fig.add_trace(go.Scatter(x=data.index, y=data["BBLower"], line=dict(width=0.8, color="rgba(120,120,120,.5)"), fill="tonexty", fillcolor="rgba(120,120,120,.08)", name="BB lower"), row=1, col=1)
    fig.add_trace(go.Bar(x=data.index, y=data["Volume"], name="Volume", marker_color="#6c8ebf"), row=2, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["RSI14"], name="RSI", line=dict(color="#8e44ad", width=1.4)), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="gray", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="gray", row=3, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MACD"], name="MACD", line=dict(color="#2980b9", width=1.3)), row=4, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["MACDSignal"], name="Signal", line=dict(color="#e67e22", width=1.2)), row=4, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="gray", row=4, col=1)
    fig.update_layout(height=850, template="plotly_white", xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.02), margin=dict(l=15, r=15, t=60, b=15))
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)


def render_news(news: list[dict]) -> None:
    if not news:
        st.info("No usable headlines were returned. Check exchange filings and official company announcements manually.")
        return
    for item in news:
        tone = item.get("tone", "Neutral / unclear")
        color = "green" if tone.startswith("Positive") else "red" if tone.startswith("Negative") else "gray"
        title = item.get("title", "Untitled")
        source = item.get("source", "News source")
        published = item.get("published", "Date unavailable")
        st.markdown(f"**[{title}]({item.get('link', '#')})**")
        st.caption(f"{source} · {published} · {item.get('category', 'General')} · {tone}")


def build_snapshot(symbol_input: str, exchange: str, horizon: str, entry_price: float | None) -> dict:
    yf_ticker, raw = fetch_history(symbol_input, exchange, "5y")
    info = fetch_company_info(yf_ticker)
    company = fetch_company_name(yf_ticker, info)
    nse_sector, nse_industry = lookup_nse_classification(symbol_input)
    sector, industry = resolve_sector(info, nse_sector, nse_industry, company)
    ind = calculate_indicators(raw)
    horizon_days = HORIZONS[horizon]
    news = fetch_news(company, yf_ticker, sector, max_items=15)
    negative_headlines = sum(1 for item in news if item.get("tone", "").startswith("Negative"))
    # Keyword-based headlines only widen risk bands slightly; they never push the target up/down.
    headline_risk_multiplier = min(1.15, 1.0 + 0.03 * negative_headlines)
    forecast = forecast_price(ind, horizon_days, reference_price_override=entry_price, headline_risk_multiplier=headline_risk_multiplier)
    # Store only serialisable forecast statistics, never the full Monte Carlo path array.
    forecast = {k: v for k, v in forecast.items() if k != "paths"}
    positives, risks = build_reasons(info, ind, news, sector)
    tech_positive, tech_risks, metrics = technical_reasons(ind)
    reference_date = str(ind.index[-1].date())
    data_price = float(ind["Close"].iloc[-1])
    actual_entry = entry_price if entry_price and entry_price > 0 else data_price
    forecast["reference_price"] = float(actual_entry)
    forecast["reference_price_source"] = "User-entered execution price" if entry_price and entry_price > 0 else "Latest available adjusted daily close"
    calendar_days = {"1 month": 31, "3 months": 92, "6 months": 183, "1 year": 366}[horizon]
    created = datetime.now(timezone.utc)
    snapshot = {
        "id": make_prediction_id(),
        "created_at": created.isoformat(),
        "expected_review_date": (created + timedelta(days=calendar_days)).date().isoformat(),
        "ticker": yf_ticker,
        "company": company,
        "exchange": exchange,
        "sector": sector,
        "industry": industry,
        "horizon": horizon,
        "horizon_days": horizon_days,
        "price_data_date": reference_date,
        "price_data_close": data_price,
        "forecast": forecast,
        "fundamentals": format_financials(info),
        "technicals": metrics,
        "positive_reasons": positives,
        "risk_reasons": risks,
        "news": news,
        "model_version": "Invest-Hybrid-0.1",
        "methodology": "Ridge regression + shrunk momentum + 5-day block bootstrap of historical daily log returns. The intervals are exploratory and not yet empirically calibrated.",
    }
    return snapshot, ind


def page_header():
    st.markdown("""<div class="invest-hero"><div class="invest-title">Invest <span class="invest-version">V1.0</span></div><div class="invest-subtitle">Personal Indian equity research · NSE / BSE · 1 month to 1 year</div></div>""", unsafe_allow_html=True)


def page_dynamic_top25():
    page_header()
    st.subheader("Top 25 stocks selected from the Nifty 500")
    st.markdown("Choose how long you plan to hold your investment. Invest reviews the current Nifty 500 and ranks 25 stocks for that time period.")
    st.info("The list is recalculated for the selected holding period. Every completed scan is saved separately, so your earlier rankings remain unchanged.")
    c1, c2 = st.columns([2, 1])
    with c1:
        horizon = st.selectbox("Your intended holding period", list(HORIZONS.keys()), index=1, key="nifty500_scan_horizon")
    with c2:
        st.metric("Stocks requested", "25")
    force = st.checkbox("Refresh market data before scanning", value=False, help="Fetch the latest available market and Nifty 500 constituent data instead of using recently saved data. This can take longer.")
    if st.button("Scan Nifty 500 and generate Top 25", type="primary", use_container_width=True):
        if force:
            try:
                download_price_chunk.clear()
                fetch_nifty500_universe.clear()
            except Exception:
                pass
        bar = st.progress(0)
        status = st.empty()
        def update_progress(value: float, message: str):
            bar.progress(max(0, min(100, int(value * 100))))
            if "Downloading" in message or "price history" in message:
                friendly = "Reviewing share prices and trading activity across the market..."
            elif "company profiles" in message or "financial" in message.lower():
                friendly = "Reviewing available company financial information..."
            elif "news" in message.lower() or "headline" in message.lower():
                friendly = "Checking recent company and market developments..."
            elif "forecast" in message.lower():
                friendly = "Preparing estimates for the selected holding period..."
            else:
                friendly = "Reviewing Nifty 500 companies..."
            status.caption(friendly)
        try:
            with st.spinner("Scanning the Nifty 500. This can take several minutes because the application checks hundreds of securities."):
                scan = scan_nifty500(horizon, progress=update_progress)
                backend = save_ranking_scan(scan)
            st.session_state["last_ranked_scan"] = scan
            st.session_state["last_ranked_scan_backend"] = backend
            st.success("Your new Top 25 ranking has been generated and saved.")
        except Exception as exc:
            st.error(f"Nifty 500 scan could not be completed: {exc}")
            st.warning("Invest will not substitute the old fixed 25-stock list or label a partial download as a full-universe ranking. Check the app logs, network access and Yahoo Finance availability, then retry.")

    scan = st.session_state.get("last_ranked_scan")
    if scan and scan.get("horizon") != horizon:
        st.info(f"Your previous saved result is for {scan.get('horizon')}. Run a new scan to generate a fresh Top 25 for {horizon}.")
        scan = None
    if not scan:
        st.markdown("#### How the ranking works")
        st.markdown("""- All available constituents are checked for price history, liquidity, trend, momentum, relative strength and volatility.
- A horizon-specific preliminary screen selects candidates for slower company-profile and news checks.
- Candidate scores combine price/technical factors, available financial quality/growth/valuation metrics, event headlines and the horizon-specific forecast model.
- Missing data is not treated as positive evidence. Governance remains marked for manual filing-level verification.""")
        return

    st.divider()
    st.markdown(f"### Top 25 · {scan['horizon']} holding period")
    st.caption(f"Ranking prepared {display_time(scan['created_at'])} · Market price data up to {scan['price_data_date']}")

    rows = scan["top25"]
    table = pd.DataFrame(rows)
    display = pd.DataFrame({
        "Rank": table["rank"],
        "NSE symbol": table["symbol"],
        "Company": table["company"],
        "Sector": table["sector"],
        "Invest score": table["score"],
        "Current price": table["price"].map(money),
        "Estimated price": table["median_price"].map(money),
        "Estimated change": table["expected_return_pct"].map(pct),
        "Estimated price range": [price_band(lo, hi) for lo, hi in zip(table["low90"], table["high90"])],
        "Estimated chance of gain": table["prob_positive_pct"].map(lambda x: f"{float(x):.0f}%"),
    })
    st.dataframe(
        display, use_container_width=True, hide_index=True,
        column_config={"Invest score": st.column_config.ProgressColumn("Invest score", min_value=0, max_value=100, format="%.1f")},
    )
    st.caption("Invest score is a relative comparison of the stocks in this scan; it is not a probability of profit.")
    st.download_button("Download this Top 25 ranking (CSV)", data=display.to_csv(index=False).encode("utf-8"), file_name=f"Invest_Nifty500_Top25_{scan['horizon'].replace(' ', '_')}.csv", mime="text/csv")

    st.markdown("#### Sector distribution of selected stocks")
    sector_counts = table.groupby("sector").size().sort_values(ascending=False).rename("Stocks").reset_index()
    st.dataframe(sector_counts, use_container_width=True, hide_index=True)

    macro_events = scan.get("macro_events", [])
    with st.expander("India-wide policy, macroeconomic and geopolitical headlines"):
        if macro_events:
            for event in macro_events:
                st.markdown(f"- [{event['title']}]({event['link']}) · {event.get('source','')} · {event.get('published','')}")
        else:
            st.caption("No usable macro headlines were returned. Check RBI, government and official notifications independently.")

    st.markdown("#### Stock-by-stock analysis")
    for item in rows:
        with st.expander(f"#{item['rank']} · {item['company']} ({item['symbol']}) · Invest score {item['score']:.1f}"):
            a, b, c, d = st.columns(4)
            a.metric("Current price", money(item["price"]))
            b.metric("Estimated price", money(item["median_price"]), pct(item["expected_return_pct"]))
            c.metric("Estimated chance of gain", f"{item['prob_positive_pct']:.0f}%")
            d.metric("Holding period", scan["horizon"])
            st.markdown(f"**Estimated price range at the end of the holding period:** {price_band(item.get('low90'), item.get('high90'))}")
            st.caption("The price range is an indicative estimate, not a guaranteed trading level. The forecast model has not yet been validated over a long live record.")

            score_cols = st.columns(5)
            score_cols[0].metric("Price trend", f"{item['technical_score']:.0f}/100")
            score_cols[1].metric("Financial strength", f"{item['quality_score']:.0f}/100")
            score_cols[2].metric("Business growth", f"{item['growth_score']:.0f}/100")
            score_cols[3].metric("Valuation", f"{item['valuation_score']:.0f}/100")
            score_cols[4].metric("News signals", f"{item['event_score']:.0f}/100")

            st.markdown("**Why this stock is ranked here**")
            for reason in item.get("reasons", []):
                st.markdown(f"- {reason}")

            st.markdown("**Available financial indicators**")
            indicators = item.get("financial_indicators") or {
                "forward_pe": item.get("forward_pe"), "trailing_pe": item.get("trailing_pe"),
                "roe": item.get("roe"), "revenue_growth": item.get("revenue_growth"),
                "earnings_growth": item.get("earnings_growth"),
            }
            ftable = financial_indicator_table(indicators)
            if not ftable.empty:
                st.table(ftable)
            else:
                st.info("The data provider did not return usable financial indicators for this company.")
            st.caption("Financial figures are sourced from the available company profile and may be delayed or incomplete. Verify important figures against the latest company results and exchange filings.")

            st.warning("Company governance checks are not fully automated. Review promoter pledging, auditor remarks, related-party transactions and exchange disclosures before making a decision.")
            news = item.get("news", [])
            st.markdown("**Recent company news to review**")
            if news:
                for headline in news:
                    st.markdown(f"- [{headline['title']}]({headline['link']}) · {headline.get('source','')} · {headline.get('published','')}")
            else:
                st.caption("No usable company-specific headlines were returned. This does not confirm that no material event exists.")


def page_scan_history():
    page_header()
    st.subheader("Saved Nifty 500 Top 25 scan history")
    try:
        scans = list_ranking_scans(50)
    except Exception as exc:
        st.error(f"Could not load saved scans: {exc}")
        return
    if not scans:
        st.info("No saved Nifty 500 scans yet. Open Top 25 by Horizon and run a scan.")
        return
    labels = [f"{display_time(s['created_at'])} · {s['horizon']}" for s in scans]
    selected = st.selectbox("Select a saved ranking snapshot", range(len(scans)), format_func=lambda i: labels[i])
    snap = scans[selected]
    st.caption("This is the original saved ranking. Later scans do not change it.")
    frame = pd.DataFrame(snap.get("top25", []))
    if not frame.empty:
        history_view = pd.DataFrame({
            "Rank": frame["rank"], "NSE symbol": frame["symbol"], "Company": frame["company"],
            "Sector": frame["sector"], "Invest score": frame["score"],
            "Current price": frame["price"].map(money), "Estimated price": frame["median_price"].map(money),
            "Estimated change": frame["expected_return_pct"].map(pct),
            "Estimated price range": [price_band(lo, hi) for lo, hi in zip(frame.get("low90", frame["price"]), frame.get("high90", frame["price"]))],
        })
        st.dataframe(history_view, use_container_width=True, hide_index=True)
        st.download_button("Download saved ranking", data=history_view.to_csv(index=False).encode("utf-8"), file_name=f"Invest_saved_ranking_{snap['horizon'].replace(' ', '_')}.csv", mime="text/csv")


def page_analyse():
    page_header()
    st.subheader("Create a new forecast snapshot")
    st.info("A forecast created here is stored as a new immutable snapshot. Later price changes and new analysis runs do not overwrite it.")
    latest_scan = st.session_state.get("last_ranked_scan") or {}
    dynamic_candidates = latest_scan.get("top25", [])
    choice_list = ["Custom ticker"] + [f"{r.get('symbol')} — {r.get('company')}" for r in dynamic_candidates]
    selected = st.selectbox("Choose from your latest horizon-ranked Top 25 or enter a custom ticker", choice_list)
    default_symbol = "RELIANCE"
    default_exchange = "NSE"
    if selected != "Custom ticker":
        default_symbol = selected.split(" — ")[0]
        default_exchange = "NSE"
    with st.form("analysis_form"):
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            symbol = st.text_input("NSE/BSE ticker", value=default_symbol, help="Examples: RELIANCE, HDFCBANK, BEL, M&M. Do not add .NS or .BO unless already part of your ticker.")
        with c2:
            exchange = st.selectbox("Exchange", ["NSE", "BSE"], index=0 if default_exchange == "NSE" else 1)
        with c3:
            horizon = st.selectbox("Holding horizon", list(HORIZONS.keys()), index=1)
        entry_input = st.number_input("Your actual purchase price (optional; 0 = use latest available close)", min_value=0.0, value=0.0, step=0.05)
        submitted = st.form_submit_button("Run analysis and lock forecast", type="primary", use_container_width=True)
    if submitted:
        try:
            with st.spinner("Fetching price history, company data, indicators and recent headlines; calculating the forecast..."):
                snapshot, ind = build_snapshot(symbol, exchange, horizon, entry_input if entry_input > 0 else None)
                backend = save_prediction(snapshot)
                st.session_state["last_snapshot"] = snapshot
                st.session_state["last_chart_data"] = ind
                st.session_state["last_backend"] = backend
            st.success("Your forecast has been saved as a new record. Earlier forecasts remain unchanged.")
        except Exception as exc:
            st.error(f"Analysis could not be completed: {exc}")
            st.caption("Possible causes: ticker mapping, Yahoo Finance rate limits, missing history, or temporary network/data-provider issues. Confirm the symbol and retry.")

    snapshot = st.session_state.get("last_snapshot")
    ind = st.session_state.get("last_chart_data")
    if snapshot and ind is not None:
        st.divider()
        render_snapshot(snapshot, ind)


def render_snapshot(snapshot: dict, ind: pd.DataFrame | None = None):
    f = snapshot["forecast"]
    st.subheader(f"{snapshot['company']} · {snapshot['ticker']}")
    st.caption(f"Forecast saved {display_time(snapshot['created_at'])} · Market price data as at {snapshot['price_data_date']} · {snapshot['horizon']} holding period")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reference / entry price", money(f["reference_price"]))
    m2.metric("Estimated price", money(f["median_price"]), pct(f["expected_return_pct"]))
    m3.metric("Estimated price change", pct(f["expected_return_pct"]))
    m4.metric("Estimated chance of gain", f"{f['prob_positive_pct']:.0f}%")
    st.markdown(f"**Estimated price range at the end of the holding period:** {price_band(f.get('low90'), f.get('high90'))}")
    st.caption("This is an indicative model estimate, not a guaranteed price level. Forecast ranges have not yet been validated over a long live record.")

    st.markdown("#### Available financial indicators")
    fund = snapshot.get("fundamentals", {})
    if fund:
        fdf = pd.DataFrame([{"Financial indicator": k, "Latest reported value": v} for k, v in fund.items() if str(v) != "Not available"])
        if not fdf.empty:
            st.table(fdf)
        else:
            st.info("The data provider did not return usable financial indicators for this company.")
    else:
        st.info("Financial indicators are not available for this company from the current data provider.")
    st.caption("Figures are based on the available company profile and can be delayed or incomplete. Confirm important numbers from audited results and exchange filings.")

    if ind is not None:
        st.markdown("#### Technical charts")
        render_price_chart(ind)
    st.markdown("#### Factors supporting or challenging the outlook")
    positives = snapshot.get("positive_reasons", [])
    risks = snapshot.get("risk_reasons", [])
    if positives:
        st.markdown("**Positive factors**")
        for reason in positives:
            st.markdown(f"- ✅ {reason}")
    if risks:
        st.markdown("**Points to watch**")
        for reason in risks:
            st.markdown(f"- ⚠️ {reason}")
    st.markdown("#### Recent news and developments")
    render_news(snapshot.get("news", []))


def page_monitor():
    page_header()
    st.subheader("Live monitor – original forecasts remain unchanged")
    try:
        predictions = list_predictions(100)
    except Exception as exc:
        st.error(f"Could not load forecast history: {exc}")
        return
    if not predictions:
        st.info("No forecasts saved yet. Go to Stock Analysis and run your first analysis.")
        return
    options = {f"{display_time(p['created_at'])} · {p['company']} · {p['horizon']}": p for p in predictions}
    selected = st.selectbox("Select an original prediction", list(options.keys()))
    p = options[selected]
    f = p["forecast"]
    st.markdown(f"### {p['company']} ({p['ticker']})")
    a, b, c = st.columns(3)
    a.metric("Original reference price", money(f["reference_price"]))
    b.metric("Original median target", money(f["median_price"]))
    c.metric("Original expected return", pct(f["expected_return_pct"]))
    st.caption(f"Original snapshot: {p['created_at']} · Expected review date: {p.get('expected_review_date', 'Not recorded')}")
    if st.button("Fetch current price – do not alter original forecast", type="primary"):
        try:
            hist = yf.Ticker(p["ticker"]).history(period="5d", interval="1d", auto_adjust=True)
            if hist.empty:
                st.warning("Current price could not be fetched.")
            else:
                live = float(hist["Close"].dropna().iloc[-1])
                move = (live / float(f["reference_price"]) - 1) * 100
                gap = (float(f["median_price"]) / live - 1) * 100
                st.metric("Latest available market price", money(live), pct(move) + " from original reference")
                st.metric("Distance to original median target", pct(gap))
                st.info(f"Original median target remains {money(f['median_price'])}. Original price ranges and probabilities are unchanged.")
        except Exception as exc:
            st.error(f"Could not fetch current price: {exc}")
    st.divider()
    st.markdown("#### Record an outcome check")
    st.caption("This saves a separate mark-to-market outcome. It does not edit the forecast snapshot.")
    if st.button("Save latest price as an outcome check", key="save_outcome"):
        try:
            hist = yf.Ticker(p["ticker"]).history(period="5d", interval="1d", auto_adjust=True)
            if hist.empty:
                st.error("No current price returned.")
            else:
                live = float(hist["Close"].dropna().iloc[-1])
                actual_ret = (live / float(f["reference_price"]) - 1) * 100
                expected_date = p.get("expected_review_date", "")
                matured = datetime.now(timezone.utc).date().isoformat() >= expected_date if expected_date else False
                note = "Horizon matured" if matured else "Interim mark-to-market; holding period not yet matured"
                save_outcome(p["id"], now_iso(), live, actual_ret, note)
                st.success(f"Outcome check saved: {money(live)} ({pct(actual_ret)}). {note}.")
        except Exception as exc:
            st.error(f"Could not save outcome: {exc}")
    prior = get_outcome(p["id"])
    if prior:
        st.write(f"Last outcome check: {prior.get('checked_at')} · Price {money(float(prior.get('actual_price', 0)))} · Return {pct(float(prior.get('actual_return_pct', 0)))} · {prior.get('note', '')}")


def page_history():
    page_header()
    st.subheader("Immutable forecast history")
    try:
        predictions = list_predictions(200)
    except Exception as exc:
        st.error(f"Unable to load saved history: {exc}")
        return
    if not predictions:
        st.info("No saved forecast records yet.")
        return
    rows = []
    for p in predictions:
        f = p["forecast"]
        rows.append({
            "Created": display_time(p["created_at"]), "Ticker": p["ticker"], "Company": p["company"],
            "Holding period": p["horizon"], "Reference price": money(f["reference_price"]),
            "Estimated price": money(f["median_price"]), "Estimated change": pct(f["expected_return_pct"]),
            "Estimated price range": price_band(f.get("low90"), f.get("high90")),
            "Estimated chance of gain": f"{f['prob_positive_pct']:.0f}%",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    selected_id = st.selectbox("Inspect saved forecast", [p["id"] for p in predictions], format_func=lambda x: next((f"{p['company']} · {p['horizon']} · {display_time(p['created_at'], date_only=True)}" for p in predictions if p["id"] == x), "Saved forecast"))
    snap = next(p for p in predictions if p["id"] == selected_id)
    render_snapshot(snap, None)


def page_methodology():
    page_header()
    st.subheader("Methodology, data limitations and sources")
    st.markdown("""
### Dynamic Nifty 500 screening methodology
- Universe: refreshed from the official NSE Indices Nifty 500 constituent CSV at scan time (cached for up to 24 hours); a failed refresh falls back only to a previously cached official file. If no official file or cache is available, the scan stops rather than inventing a universe.
- Price coverage: adjusted daily OHLCV history is downloaded in batches for all retrieved constituents. The app requires at least 350 usable histories before calling the run a full-universe scan.
- Two-stage scan: price/trend/momentum/relative-strength/volatility/liquidity pre-screen across the usable universe; Yahoo company profiles for the leading 180 candidates; company-news checks for the leading 55; horizon forecasts for every candidate with a successful profile enrichment.
- Forecast horizons: 21, 63, 126 and 252 trading sessions as approximations for 1, 3, 6 and 12 months.
- Forecast: Ridge regression on lagged technical/return features, combined with shrunk momentum; 5-day block bootstrap of historical daily log returns.
- Technical factors: EMA20/50, SMA200, RSI, MACD, ATR, volatility, turnover, price momentum, relative strength, volume confirmation and CMF.
- Fundamental factors: available Yahoo profile fields such as ROE/ROA, margins, revenue growth, earnings growth, debt/equity and valuation multiples. Financials are not complete for all Indian securities and some fields may be missing or stale.
- Events: Google News RSS company headline triage; event labels/tone are keyword-based and require source verification. Order-book values, government policy impact, geopolitical transmission and official governance checks are not comprehensively automated in this release.
- Every scan stores its own horizon, universe coverage, factor weights and Top 25 in a separate immutable ranking snapshot.

### Horizon-specific factor weights
The scanner uses different weights for 1M, 3M, 6M and 1Y: short horizons favour momentum/trend/relative strength; longer horizons raise the influence of quality, earnings growth, valuation and business/event factors. See each scan's methodology expander for the exact weights.

### Important limitations
1. This release is a dynamic ranking prototype, not a validated Nifty 500 stock-selection strategy. The deeper financial-profile pass is applied to the top 180 price/technical candidates, not every constituent; headlines are checked for the leading 55.
2. Yahoo Finance is unofficial and may be delayed, incomplete, rate-limited or inaccurate. Confirm prices and financial results using NSE/BSE and audited company filings.
3. Promoter pledge, auditor observations, related-party transactions and regulatory proceedings are not automatically cleared. Governance is explicitly marked for manual verification.
4. The app does not comprehensively extract order books, parse official government notifications, or quantify geopolitical transmission into each company's earnings. Headlines are research leads, not verified causal factors.
5. Simulated price ranges are exploratory and not calibrated prediction intervals. They must not be interpreted as guaranteed or proven 60%/90% coverage.
6. Model ranking scores are relative rankings within the candidate pool, not probabilities of return or guarantees of outperformance.
7. Corporate actions, suspensions, illiquidity, circuit limits, taxes, transaction costs and slippage can materially affect realised returns.

### Primary verification sources
- [NSE corporate financial results](https://www.nseindia.com/companies-listing/corporate-filings-financial-results)
- [NSE shareholding patterns](https://www.nseindia.com/companies-listing/corporate-filings-shareholding-pattern)
- [BSE India](https://www.bseindia.com/)
- [SEBI corporate filings](https://www.sebi.gov.in/curation/corporate_filings.html)
- [Nifty 500 index and constituents](https://www.niftyindices.com/indices/equity/broad-based-indices/nifty-500)
- [RBI](https://www.rbi.org.in/)
- [India Budget](https://www.indiabudget.gov.in/)
- [eGazette of India](https://egazette.gov.in/)

### Forecast integrity
Every run creates a new record. The app never updates an old forecast. A current price check is saved separately as an outcome observation. For durable history on Streamlit Cloud, configure Supabase using the included SQL schema and Streamlit secrets.
""")


with st.sidebar:
    st.title("Invest (V1.0)")
    st.caption("Personal stock analysis")
    page = st.radio("Navigate", ["Top 25 by Horizon", "Single Stock Analysis", "Live Monitor", "Forecast History", "Nifty 500 Scan History", "Methodology & Sources"], index=0)
    st.divider()
    st.caption("Dynamic Nifty 500 scanner · Research use only")

if page == "Top 25 by Horizon":
    page_dynamic_top25()
elif page == "Single Stock Analysis":
    page_analyse()
elif page == "Live Monitor":
    page_monitor()
elif page == "Forecast History":
    page_history()
elif page == "Nifty 500 Scan History":
    page_scan_history()
else:
    page_methodology()

st.divider()
st.caption("Invest is a personal research tool, not investment advice. Market securities are subject to risk. Verify all information against official disclosures before making decisions.")
