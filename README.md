# Invest (V1.0) — Dynamic Nifty 500 Stock Selection & Personal Analysis

Invest (V1.0) is a Streamlit research prototype. Its main screen is a **dynamic Top 25 scanner**: choose a 1-month, 3-month, 6-month or 1-year holding horizon, and the application retrieves the current Nifty 500 constituent file, screens available prices across the universe, applies horizon-specific ranking weights, and returns the 25 highest-ranked research candidates for that run.

**It is not a fixed 25-stock watchlist.** The results can differ by horizon and by scan date. Every scan is saved as a separate immutable ranking snapshot.

> Research-only warning: this is not a validated investment strategy and does not guarantee returns. Prices and company profiles come from Yahoo Finance as an unofficial convenience source. Forecast ranges are exploratory, not calibrated confidence intervals. Confirm prices and filings with NSE/BSE and company disclosures before taking an investment decision.

## What the dynamic scanner does

1. Fetches the current official Nifty 500 constituent CSV from NSE Indices (`https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv`), with an NSE archives URL as a fallback. A successfully fetched file is cached for 24 hours. If both sources fail, the app uses only a previously cached official file; if none exists, it stops rather than substituting a fixed list.
2. Downloads up to five years of adjusted daily OHLCV history for all constituents in 50-symbol batches. It requires at least 350 usable histories before describing a run as a full-universe screen.
3. Calculates momentum, trend, relative strength, RSI, MACD, ATR, volatility, drawdown, volume confirmation, CMF and rupee turnover for every usable price history.
4. Applies a horizon-specific pre-screen. The leading 180 candidates receive slower company-profile checks; the leading 55 receive company-headline checks; every enriched candidate with a valid forecast is considered for the final ranking.
5. Ranks candidates using 100-point horizon-specific weights across trend, momentum, relative strength, volume, risk, liquidity, quality, growth, valuation, events, governance-data status and model forecast.
6. Uses the official Nifty 500 constituent file's Industry classification (and broader Sector/Macro Economic Sector fields when supplied) for the displayed sector. Yahoo Finance sector/industry fields are fallbacks, so a missing Yahoo profile no longer overwrites the NSE classification with “Unclassified”.
7. Displays the Top 25 with one plain-language estimated price range, expected price change, chance of gain, readable factor scores, formatted financial indicators and source-linked headlines.
7. Stores each scan as an immutable record. A new scan never overwrites an earlier horizon/date snapshot.

## Horizon weights

| Component | 1 month | 3 months | 6 months | 1 year |
|---|---:|---:|---:|---:|
| Trend | 13 | 10 | 8 | 5 |
| Momentum | 15 | 12 | 8 | 5 |
| Relative strength | 12 | 10 | 7 | 5 |
| Volume | 7 | 5 | 4 | 2 |
| Risk | 10 | 9 | 8 | 8 |
| Liquidity | 5 | 4 | 3 | 3 |
| Quality | 5 | 10 | 13 | 15 |
| Growth | 3 | 8 | 13 | 15 |
| Valuation | 3 | 5 | 8 | 10 |
| Events | 5 | 7 | 8 | 10 |
| Governance | 2 | 5 | 5 | 7 |
| Quantitative forecast | 20 | 15 | 15 | 15 |
| **Total** | **100** | **100** | **100** | **100** |

The weights are initial research choices, not empirically optimised weights. They should be revised only after point-in-time, out-of-sample validation.

## Important data and model limitations

- The entire available Nifty 500 price universe is screened. Slower Yahoo financial-profile checks are applied to the top 180 price/technical candidates and company-news checks to the top 55. This is a two-stage research screen, not a full audited fundamental score for every constituent.
- Yahoo Finance company profiles can be stale, incomplete or missing. Missing values receive a neutral placeholder rather than a false positive; the scanner also applies an explicit data-coverage adjustment that can reduce the candidate's composite score. This is not a substitute for audited accounts.
- Promoter pledging, auditor remarks, related-party transactions, insider transactions and regulatory proceedings are **not automatically cleared**. Every final candidate is marked for manual governance verification.
- Company-specific Google News RSS headlines and India-wide macro/policy/geopolitical headlines are only keyword-based discovery and triage. They are not verified causal assessments. Order-book values are not comprehensively extracted; an order headline does not prove revenue or margin impact.
- Forecasts use the existing Ridge + shrunk-momentum model and a five-day block bootstrap of historical returns. The displayed ranges are exploratory and have not been calibrated to a proven 60% or 90% coverage rate.
- Scores are relative ranks within the candidate pool. A score of 85 is not an 85% probability of profit.
- Yahoo may throttle or fail during a 500-stock request. If fewer than 350 usable price histories are returned, the scan fails closed instead of presenting a misleading Top 25.
- Use price and financial statement disclosures from exchange filings to independently verify results. The tool is not a SEBI-registered Research Analyst or Investment Adviser.

## Project files

- `app.py` — Streamlit interface, dynamic Top 25 page, single-stock analysis, live monitor and history.
- `scanner.py` — Nifty 500 constituent refresh, official NSE sector/industry retention, 500-stock price screen, horizon scoring, profile/event enrichment and Top 25 output.
- `market_data.py` — technical indicators, individual ticker forecast, headline helpers and financial display.
- `storage.py` — immutable single-stock and Nifty 500 scan snapshots; Supabase or local SQLite.
- `supabase_schema.sql` — persistent storage tables including `ranking_scans`.
- `requirements.txt` — Python dependencies.

## GitHub deployment

1. Download and unzip `Invest_V1.0_GitHub_Ready.zip`.
2. Create a GitHub repository named `Invest` (Private is preferable for a personal research tool).
3. Upload the **contents** of the extracted `Invest` folder to the repository root. The root should directly contain `app.py`, `scanner.py`, `market_data.py`, `storage.py`, `requirements.txt` and `supabase_schema.sql`. There is no hard-coded Top 25 list; the scanner downloads the current Nifty 500 universe at run time.
4. Commit to the `main` branch. Do not upload passwords, API tokens or `secrets.toml`.

## Streamlit Community Cloud deployment

1. Open <https://share.streamlit.io/> and sign in with GitHub.
2. Choose **Create app**.
3. Select your GitHub account, repository `Invest`, branch `main`, and main file `app.py`.
4. Select Python 3.11 if available and deploy.
5. Open **Manage app → Settings → Secrets** and set a personal password:

```toml
APP_PASSWORD = "choose-a-long-private-password"
```

## Persistent scan history (recommended)

Streamlit Community Cloud's local filesystem should not be treated as durable across restarts/redeployments. To retain immutable scan history:

1. Create a project at <https://supabase.com/>.
2. Open SQL Editor and run the full `supabase_schema.sql` file.
3. Copy the Project URL and service-role key from Supabase project settings.
4. Add these only to Streamlit app Secrets:

```toml
APP_PASSWORD = "choose-a-long-private-password"
SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
SUPABASE_SERVICE_ROLE_KEY = "YOUR_SERVICE_ROLE_KEY"
```

5. Save and reboot the app. In the sidebar/methodology page, confirm storage reports Supabase.

The service-role key is privileged and bypasses row-level security. Never commit it to GitHub or expose it in client-side code or screenshots. Keep `APP_PASSWORD` enabled.

## How to use

1. Open **Top 25 by Horizon**.
2. Choose 1 month, 3 months, 6 months or 1 year.
3. Click **Scan Nifty 500 and generate Top 25**.
4. Wait for the data download, profile/news enrichment and horizon forecast pass to complete. First scan may be slow and can be limited by Yahoo Finance throttling.
5. Review the rank, estimated price, one estimated price range, chance of gain, ranking reasons and available financial indicators.
6. Check promoter pledge, audit qualifications, related-party transactions and official announcements manually before investing.
7. Use **Nifty 500 Scan History** to inspect previous immutable scans.

The optional force-refresh checkbox clears local in-process caches and fetches the universe/prices again.

## Primary sources

- Official Nifty 500 index page and constituent download: <https://www.niftyindices.com/indices/equity/broad-based-indices/NIFTY-500>
- Official constituent CSV: <https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv>
- NSE financial results: <https://www.nseindia.com/companies-listing/corporate-filings-financial-results>
- NSE shareholding: <https://www.nseindia.com/companies-listing/corporate-filings-shareholding-pattern>
- SEBI corporate filings: <https://www.sebi.gov.in/curation/corporate_filings.html>
- RBI: <https://www.rbi.org.in/>
- India Budget: <https://www.indiabudget.gov.in/>
- eGazette: <https://egazette.gov.in/>

**Invest is for personal research and education. It does not provide investment advice or guarantee gains.**
