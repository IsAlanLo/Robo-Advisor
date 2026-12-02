# Hong Kong Stock Robo-Advisor & Portfolio Optimisation Dashboard

**COM3115 Financial Technology — Track 2: AI & Machine Learning in FinTech**

A rule-based, end-to-end Hong Kong equity Robo-Advisor prototype built with Python and Streamlit. Starting from an 8-question investor suitability questionnaire, the system maps each investor to a risk profile, constructs a constrained Markowitz portfolio across a fixed 10-stock HKEX universe, supports dual-track machine learning enhancements (return forecasting and volatility forecasting), simulates HKEX-compliant board-lot and tick-rounded trading, evaluates strictly out-of-sample 2025 performance against multiple benchmarks, and includes a compliance-gated AI trade explainer grounded exclusively in the actual trade log and trading rules.

> **Disclaimer**: This application is an academic course prototype for technical demonstration and educational discussion only. It does **not** constitute investment advice, an offer, or a solicitation to buy or sell any security. Historical data, backtests, and model outputs do not indicate future performance.

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Quick Start](#2-quick-start)
3. [Application Overview (8 Pages + AI Explainer)](#3-application-overview-8-pages--ai-explainer)
4. [Data Pipeline & HKEX Market Microstructure](#4-data-pipeline--hkex-market-microstructure)
5. [Risk Profiling & Portfolio Optimisation Engine](#5-risk-profiling--portfolio-optimisation-engine)
6. [Rule-Based Trading Engine & Signal Analytics](#6-rule-based-trading-engine--signal-analytics)
7. [Machine Learning: Dual-Track Evaluation](#7-machine-learning-dual-track-evaluation)
8. [2025 Out-of-Sample Backtest Results](#8-2025-out-of-sample-backtest-results)
9. [Regulatory & Algorithmic Governance Analysis (Hong Kong)](#9-regulatory--algorithmic-governance-analysis-hong-kong)
10. [Automated Verification Suite](#10-automated-verification-suite)
11. [Project Structure](#11-project-structure)
12. [Limitations & Roadmap](#12-limitations--roadmap)
13. [References](#13-references)

---

## 1. System Architecture

Data flows strictly in one direction from locked local JSON snapshots to quantitative modules and the Streamlit frontend. No module outside `download_data.py` makes unsolicited network calls during backtesting, guaranteeing deterministic, reproducible results across every run.

```mermaid
flowchart LR
    YF["Yahoo Finance<br/>(download_data.py)"] --> JSON["Locked JSON Snapshots<br/>data/*.json (2020–2025)"]
    JSON --> DU["Data & Microstructure<br/>data_utils.py"]
    DU --> RP["Risk Assessment<br/>risk_profile.py"]
    DU --> PO["Markowitz Engine<br/>portfolio_optimizer.py"]
    DU --> ML["ML Return & HAR-RV Vol<br/>ml_enhance.py / volatility.py"]
    DU --> TR["Trading Rules & Signals<br/>trade_rules.py / signals.py / regime.py"]
    RP --> PO
    ML --> PO
    PO --> BT["HKEX Backtest Engine<br/>backtest_utils.py"]
    TR --> BT
    BT --> UI["8-Page Streamlit Dashboard<br/>app.py / ui_theme.py / i18n.py"]
    BT --> BOT["Grounded AI Trade Explainer<br/>Qwen via DashScope API"]
    UI --> BOT
```

### Core Design Principles

- **Strict Temporal Separation**: Training is locked to `2020-01-02 → 2024-12-31` (1,230 trading days); `2025-01-02 → 2025-12-31` (246 trading days / 1,707 hourly bars) is reserved strictly for out-of-sample evaluation.
- **No Look-Ahead Bias**: Rolling historical backtests estimate μ and Σ solely from data available up to day `t`; technical trading signals execute with a strict 1-day lag (`t` close signal → `t+1` execution); ML return and volatility models use chronological splits with explicit purge/embargo gaps matching the 5-day forecast horizon.
- **HKEX Execution Fidelity**: Enforces point-in-time board-lot schedules, `Decimal`-based HKEX tick-size rounding, single-action-per-stock-per-day deduplication, hard single-stock caps with drift trimming (`RISK_CAP_TRIM`), and dividend-adjusted prices.
- **Compliance-First UX**: All portfolio, backtest, market data, signal, volatility, and AI chatbot features are gated behind both risk questionnaire completion and explicit regulatory acknowledgement.

---

## 2. Quick Start

### Option A — Windows One-Click Launch

Double-click [`run.bat`](run.bat) in the repository root. It automatically bootstraps `uv`, prepares a Python 3.11–3.12 virtual environment, syncs `requirements.txt` (with automatic offline fallback if packages are already installed), and opens the dashboard at `http://127.0.0.1:8501`.

### Option B — Manual Installation (Windows / macOS / Linux)

```bash
# 1. Create and activate a virtual environment (Python 3.11–3.12 recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Refresh locked JSON snapshots from Yahoo Finance
#    Pre-downloaded locked datasets are already included under data/
python download_data.py

# 4. Launch the dashboard
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Optional — Configuring the AI Trade Explainer ("Ask the bot")

The floating **Ask the bot** widget uses Qwen (`qwen4-max`) via Alibaba Cloud DashScope's OpenAI-compatible HTTPS endpoint. Create `.streamlit/secrets.toml` (excluded from Git via `.gitignore`):

```toml
DASHSCOPE_API_KEY = "sk-your-dashscope-api-key"
QWEN_MODEL = "qwen4-max"
QWEN_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
```

---

## 3. Application Overview (8 Pages + AI Explainer)

The dashboard defaults to **English** and supports instant **English / 繁體中文** bilingual switching alongside **Dark / Light** themes in the sidebar.

| Navigation | Page | Purpose |
| --- | --- | --- |
| Step 1 | **Risk Assessment** | 8-question investor suitability form mapping to Conservative, Balanced, or Aggressive (internal score hidden). |
| Gate | **Regulatory & Compliance** | SFC licensing, suitability mapping, KYC/AML gaps, PDPO notice, and kill-switch governance; mandatory acknowledgement gate. |
| Step 2 | **Recommended Portfolio** | Markowitz optimal weights, weight allocation pie chart, 4,000-sample constrained efficient frontier, in-sample equity/drawdown curves, and optional ML Return / HAR-RV Volatility overlays. |
| Step 3 | **Historical Backtest** | Walk-forward rolling daily rebalancing over 2020–2024 with simulated holdings, filterable trade ledger, and CSV exports. |
| Step 4 | **2025 Live Backtest** | Fixed-weight + Bollinger/Granville signal backtest over 2025 hourly bars, benchmarked against `^HSI`, `2800.HK` total-return proxy, and Equal-Weight `1/N`, with interactive and animated candlesticks plus `B` / `S` execution markers. |
| Research | **Market Data** | Cleaned prices, summary statistics, correlation heatmap, return distributions, and interactive multi-timeframe candlesticks (Daily / Weekly / Monthly / Quarterly / Yearly). |
| Research | **Signals** | Three-layer analytics: Layer 1 active trading actions (`trade_rules.py`), Layer 2 experimental scoring (`signals.py`), and Layer 3 regime exit framework (`regime.py`), with on-demand dual-regime (2025 & 2022) validation tables. |
| Research | **Volatility** | HAR-RV vs RandomForest vs Naive purged walk-forward comparison ($R^2$ and QLIKE), 5-day volatility forecasts, $\Sigma = D R D$ covariance impact, and inverse-volatility risk budgeting. |

### Grounded AI Trade Explainer (`Ask the bot`)

Available as a floating button in the bottom-right corner once the risk assessment and compliance acknowledgement are completed:

- **Strict Data Grounding**: System prompts isolate the model context (2025 trade log, Markowitz recommended weights, and 32 trading rules) from user queries. The bot explains *why* a trade occurred or why a weight was chosen without fabricating trades or issuing personalised buy/sell recommendations.
- **Profile & Mode Aware**: Adapts explanations to the active risk profile, ML mode, and interface language, and suggests contextual follow-up questions based on the active trade log.
- **Security Hardening**: Enforces HTTPS endpoints, sanitises Markdown output against image injection and raw LaTeX formatting glitches, limits input length, and suppresses raw API error/credential details.

---

## 4. Data Pipeline & HKEX Market Microstructure

### Fixed 10-Stock HKEX Universe

Ten large-cap Hong Kong equities — one per sector, all listed prior to 2020 — fixed across training and testing to avoid post-hoc stock selection:

| Ticker | Company | Sector | Current Board Lot | Point-in-Time Lot Schedule |
| --- | --- | --- | ---: | --- |
| `0981.HK` | SMIC (中芯國際) | Semiconductors | 500 | 500 |
| `0005.HK` | HSBC Holdings (匯豐控股) | Banking | 400 | 400 |
| `1299.HK` | AIA Group (友邦保險) | Insurance | 200 | 200 |
| `0883.HK` | CNOOC (中國海洋石油) | Energy | 1,000 | 1,000 |
| `0823.HK` | Link REIT (領展房產基金) | Real Estate | 100 | 500 → 100 (2020-01-02) |
| `1177.HK` | Sino Biopharmaceutical (中國生物製藥) | Healthcare | 1,000 | 4,000 → 1,000 (2015-11-16) |
| `6055.HK` | China Tobacco International (中煙香港) | Consumer Staples | 1,000 | 1,000 |
| `2638.HK` | HK Electric-SS (港燈-SS) | Utilities | 500 | 500 |
| `0941.HK` | China Mobile (中國移動) | Telecom | 500 | 500 |
| `1211.HK` | BYD Company (比亞迪股份) | EV / Automotive | 100 | 500 → 100 (2025-09-19) |

### Locked Simulation Parameters & Data Integrity

| Parameter | Configuration |
| --- | --- |
| Training Window | `2020-01-02 → 2024-12-31` (`1,230` daily bars, dividend-adjusted) |
| Out-of-Sample Test Window | `2025-01-02 → 2025-12-31` (`246` daily bars / `1,707` dividend-adjusted hourly bars) |
| Initial Capital | `HK$1,000,000` (100% equity allocation; leftover uninvestable board-lot cash earns 0% interest) |
| Rebalancing Schedule | Daily at market close (with 60-day warm-up for rolling historical backtests) |
| Transaction Cost Baseline | `HK$0` (with explicit HKEX cost sensitivity analysis in [Section 8](#8-2025-out-of-sample-backtest-results)) |
| Price Adjustment | Hourly `yfinance` bars are raw prices and are adjusted day-by-day against daily dividend-adjusted closes (`adjust_hourly_with_daily`) |
| Tick-Size Rounding | Exact `Decimal` rounding to the official HKEX spread table (`round_to_tick`) |
| Point-in-Time Lots | `lot_size(ticker, on_date)` enforces historical board-lot rules (e.g., `1211.HK` traded in 500-share lots until 18 Sep 2025 and 100-share lots from 19 Sep 2025, yielding **0** lot violations across all 2025 trades) |
| Mock Isolation | Enabling `Force simulated data (mock)` or `--mock` uses reproducible synthetic paths without overwriting locked JSON files |

---

## 5. Risk Profiling & Portfolio Optimisation Engine

### Investor Risk Profiling (`risk_profile.py`)

Eight equal-weight questions (1–4 points each; internal score 8–32 hidden from the investor) cover investment objective, investment horizon, maximum holding horizon, income allocation ratio, emergency reserve coverage, investment experience, maximum acceptable drawdown, and behavioural reaction to a 15% drop:

| Risk Profile | Internal Score | Markowitz Objective | Single-Stock Cap | In-Sample Return (2020–2024) | In-Sample Vol | In-Sample Sharpe (rf = 3%) | In-Sample MDD |
| --- | :---: | --- | :---: | ---: | ---: | ---: | ---: |
| **Conservative** | 8 – 16 | `min_variance` | 15% | 6.17% | 17.78% | 0.18 | −25.24% |
| **Balanced** | 17 – 24 | `max_sharpe` | 20% | 27.00% | 25.51% | 0.94 | −31.84% |
| **Aggressive** | 25 – 32 | `max_return` | 25% | 32.01% | 32.83% | 0.88 | −33.14% |

### Constrained Markowitz Optimisation (`portfolio_optimizer.py`)

- **Constraints**: $\sum_i w_i = 1$, $0 \le w_i \le w_{\max}$ (long-only, single-stock cap 15% / 20% / 25%), risk-free rate `3%`.
- **Numerical Solvers**:
  - `min_variance` and `max_sharpe` use `scipy.optimize.minimize(method="SLSQP")` with analytical Jacobians (gradients) and automatic fallback to `min_variance` if all assets have non-positive excess return.
  - `max_return` uses an exact linear closed-form greedy allocation up to `cap`.
  - Post-solve projection (`cap_and_normalise`) guarantees strict feasibility ($0 \le w_i \le w_{\max}$ and $\sum w_i = 1$) without re-violating the cap.
  - If `max_weight × n_assets < 1`, the cap automatically relaxes to `1/n` with a visible warning.

---

## 6. Rule-Based Trading Engine & Signal Analytics

### Active Execution Layer (`trade_rules.py`)

The 2025 live backtest pairs fixed training-period Markowitz weights with a deterministic, auditable rule engine:

1. **Bollinger Bands (20, 2σ) + Volume Confirmation**:
   - Upper-band breakout + low-zone MACD golden cross + daily volume > 20-day average volume → **`STRONG_BUY`** (targets `1.15 × weight`, hard-capped at `max_weight`).
   - Lower-band cross (oversold) → **`BUY`** (rebalance to target weight).
   - Upward mid-band cross → **`ADD`** (top up to target weight).
   - Downward mid-band cross → **`SELL`** (scale out **50%** of current shares, rounded to board lots).
2. **Granville's Eight Moving Average Rules**: Six moving averages (`MA5 / 10 / 20 / 60 / 120 / 250`) vote independently; a ≥ 3-vote majority yields `BUY`, `ADD`, or `SELL`.
3. **Regime Gate Routing**:
   - **Bull trend**: suppresses `SELL` → `HOLD` to avoid premature exits in strong trends.
   - **Range-bound market**: relies on Bollinger Bands only, ignoring noisy MA crossover whipsaws.
   - **Bear trend**: merges Bollinger and Granville rules normally (conflicts resolve to `HOLD`; volume-confirmed `STRONG_BUY` takes priority).
4. **Execution Discipline**:
   - **1-Day Execution Lag**: signals computed at day `t` close execute on day `t+1`.
   - **Single Action per Stock per Day**: deduplicates hourly bars so a `SELL` signal executes once rather than repeatedly intraday.
   - **Sell-Before-Buy & Drift Trimming (`RISK_CAP_TRIM`)**: each checkpoint runs signal `SELL` orders first, then trims any holding drifting above `cap + 0.5pp` back within `cap` (using `ceil` board-lot sizing), and finally executes `BUY` / `ADD` / `STRONG_BUY` orders with strict non-negative cash guards.
   - **Full Auditability**: every trade records its exact trigger reason in Chinese and English.

### Experimental Display-Only Layers (`signals.py` & `regime.py`)

- **Layer 2 — Composite Technical Scoring (`signals.py`)**: Scores each stock from `−3` to `+3` across MA alignment, MACD (`12, 26, 9`), and Bollinger `%B`. Kept **display-only** after live dual-regime validation (2025 bull + 2022 bear) showed that active filtering degraded performance in most profile/year combinations while multiplying turnover.
- **Layer 3 — Three-Layer Regime Exit Table (`regime.py`)**: Hierarchical MA direction (with weekly multi-timeframe confirmation), Bollinger position, and MACD momentum exits. Kept **display-only** by default to avoid cost-sensitive whipsaws in up markets, while remaining programmatically available for research comparison.

---

## 7. Machine Learning: Dual-Track Evaluation

Machine learning modifies **only the Markowitz inputs** (μ or Σ), never the optimiser itself, ensuring clean attribution of any portfolio change.

### Track 1 — Return Forecasting (`ml_enhance.py`): Negative Empirical Result

| Specification | Detail |
| --- | --- |
| Features (9) | Lag returns (`1 / 2 / 3 / 5 / 10 / 20` days), `MA5 / MA20` ratio, 20-day rolling volatility, 14-day RSI |
| Target | 5-day forward return (`shift(-5)`) |
| Model | `RandomForestRegressor(n_estimators=120, max_depth=3, random_state=42)` |
| Validation Split | Chronological 80% / 20% (no shuffling) with a **5-day purge gap** preventing target window overlap |
| Annualisation & Guard | `pred_5d × 50`, clipped to ±1.2% per 5 days (±60% annualised); automatic fallback to historical mean if usable samples < 150 |
| **2025 Out-of-Sample Result** | Mean 5-day RMSE = **`0.0494`**, Mean R² = **`−0.1001`** (positive R² on only **2 / 10** stocks) |

**Analytical Finding**: Daily technical indicators exhibit no reliable predictive skill for 5-day forward equity returns, consistent with weak-form market efficiency. Rather than hiding or overfitting this result, the dashboard explicitly flags the negative out-of-sample R² when Return ML mode is enabled.

### Track 2 — Volatility Forecasting (`volatility.py`): Modest, Persistent Skill

While short-horizon returns are noisy, volatility exhibits strong clustering. We evaluate **HAR-RV** (Corsi, 2009: daily, weekly, and monthly realised-volatility components with Ridge α = 1.0) against RandomForest and a 22-day Naive baseline using **purged walk-forward validation** (50-day step, `embargo = 5` days, strict `shift(-5)` forward realised volatility target) on identical test dates:

| Model | Mean Walk-Forward R² | Mean QLIKE Loss (lower is better) | QLIKE Beats Naive |
| --- | ---: | ---: | :---: |
| **HAR-RV (Ridge)** | **+0.022** | **−1.464** | **8 / 10 stocks** |
| RandomForest (200 trees, depth 4) | −0.086 | −1.402 | — |
| Naive (22-day realised volatility) | −0.095 | −1.396 | — |

**Key Insights**:

- **Parsimony Wins on Small Samples**: On 1,230 daily observations per stock, the 3-feature linear HAR-RV model consistently outperforms the more flexible RandomForest, which overfits noise.
- **Look-Ahead Prevention**: Using a contemporaneous volatility target produces a spurious R² ≈ +0.64 due to window overlap; enforcing a strict forward `shift(-5)` target plus a 5-day embargo exposes the genuine out-of-sample skill (R² = +0.022).
- **Covariance Integration ($\Sigma = D R D$)**: Replacing the diagonal volatility matrix $D$ with HAR-RV forecasts while keeping historical correlations $R$ and historical means μ yields lower realised portfolio volatility in 2025 (`Balanced`: `23.03% → 17.95%`, MDD `−17.80% → −13.96%`), at the cost of lower bull-market return (`+48.80% → +35.85%`) as defensive low-volatility stocks lagged in 2025. Consequently, HAR-RV is scoped to the **Recommended Portfolio** and **Volatility** pages while the 2025 live backtest preserves base fixed weights for clean benchmarking.

| Profile (Fixed-Weight 2025) | Historical Σ | HAR-RV Σ | Forecast Portfolio Vol (Hist → HAR) |
| --- | --- | --- | --- |
| Conservative (15% cap) | +43.60% (MDD −11.16%, Vol 16.04%) | +37.96% (MDD −11.53%, Vol 15.88%) | 17.78% → 11.73% |
| Balanced (20% cap) | +48.80% (MDD −17.80%, Vol 23.03%) | +35.85% (MDD −13.96%, Vol 17.95%) | 25.51% → 13.19% |
| Aggressive (25% cap) | +56.14% (MDD −23.13%, Vol 31.66%) | +56.14% (MDD −23.13%, Vol 31.66%) | 32.83% → 24.31% |

- **Inverse-Volatility Risk Budgeting Reference (Fixed-Weight 2025)**: 15% cap `+42.46%` (MDD `−12.12%`), 20% cap `+41.51%` (MDD `−11.51%`), 25% cap `+41.29%` (MDD `−10.82%`) — lower returns than Equal-Weight `1/N` (`+50.79%`, MDD `−14.71%`) in exchange for 2.6–3.9pp shallower drawdowns.

---

## 8. 2025 Out-of-Sample Backtest Results

All figures below are generated programmatically via `python make_report.py` using locked 2025 hourly data (`1,707` bars), `HK$1,000,000` initial capital, point-in-time board lots, HKEX tick rounding, and `HK$0` baseline fees.

### Benchmarks (Full-Year 2025)

| Benchmark | 2025 Return | Notes |
| --- | ---: | --- |
| `^HSI` Hang Seng Index | **+30.61%** | Price index (`19,623.32 → 25,630.54`, excludes dividends) |
| `2800.HK` Tracker Fund (Adjusted) | **+34.58%** | Total-return proxy (dividends reinvested; comparable to adjusted portfolio prices) |
| Equal-Weight `1/N` (Fixed Rebalance) | **+50.79%** | 10% per stock, no signals, MDD `−14.71%` |

> Comparing dividend-adjusted portfolios against the price-only `^HSI` overstates excess return by **~4.0pp** (the index dividend yield). Both `^HSI` and `2800.HK` are therefore reported side by side.

### Risk Profiles (2025 Out-of-Sample)

| Profile | Fixed-Weight Return | Signal-Driven Return | Signal MDD | Signal Trades | Max Single Weight (Close / Intraday) | Days Above Cap |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| Conservative (15% cap) | +43.60% | **+38.06%** | **−9.94%** | 204 | 15.47% / 16.30% | 88 / 246 |
| Balanced (20% cap) | +48.80% | **+33.40%** | **−13.37%** | 143 | 20.50% / 21.06% | 85 / 246 |
| Aggressive (25% cap) | +56.14% | **+34.56%** | **−16.97%** | 122 | 25.48% / 27.20% | 38 / 246 |

### Risk Cap Enforcement (`STRONG_BUY` Cap + `RISK_CAP_TRIM`)

Enforcing hard caps on `1.15×` `STRONG_BUY` allocations plus end-of-day drift trimming (`cap + 0.5pp` trigger) substantially curbs concentration risk:

| Profile | Variant | Peak Intraday Weight | Hourly Bars Over Cap | Drift-Trim Trades | 2025 Return |
| --- | --- | ---: | ---: | ---: | ---: |
| Conservative (15%) | Uncapped `STRONG_BUY` | 16.36% | 1,010 / 1,707 | 0 | +38.13% |
| Conservative (15%) | **Capped + Drift Trim** | **16.30%** | **654 / 1,707** | 6 | +38.06% |
| Balanced (20%) | Uncapped `STRONG_BUY` | 23.43% | 1,322 / 1,707 | 0 | +34.60% |
| Balanced (20%) | **Capped + Drift Trim** | **21.06%** | **654 / 1,707** | 10 | +33.40% |
| Aggressive (25%) | Uncapped `STRONG_BUY` | 33.81% | 1,382 / 1,707 | 0 | +37.15% |
| Aggressive (25%) | **Capped + Drift Trim** | **27.20%** | **377 / 1,707** | 22 | +34.56% |

> Caps are enforced at each daily close checkpoint (with a 0.5pp tolerance band to avoid micro-churn), mirroring end-of-day portfolio compliance workflows; brief intraday breaches occur between checkpoints when a stock rallies sharply.

### Critical Interpretation & Transaction Cost Sensitivity

1. **Beta vs Alpha (`1/N` Benchmark)**: Equal-Weight `1/N` (`+50.79%`) outperformed all three signal-driven profiles and both Conservative/Balanced fixed-weight portfolios. Training-period return ranks had Spearman correlation **−0.19** with 2025 returns — demonstrating that outperforming `^HSI` reflects universe beta rather than stock-picking foresight.
2. **Role of Signal Trading**: In a strong bull year, partial `SELL` signals reduce upside versus pure fixed weights, but materially reduce maximum drawdown (`Aggressive` MDD `−23.13% → −16.97%`, `Balanced` `−17.80% → −13.37%`) and trade frequency.
3. **Zero-Fee Assumption & HKEX Cost Impact**: Reported backtest returns represent a **zero-cost upper bound**. Applying realistic Hong Kong equity trading friction (~`0.1405%` one-way: `0.10%` HKEX stamp duty rounded up to the nearest `HK$1`, SFC/AFRC/trading levies, and `0.03%` brokerage) reduces 2025 signal-driven returns by **2.06–2.67pp**. In production, minimum brokerage fees (`HK$50–$100`/order) and stamp duty rounding further penalise small frequent rebalances.

---

## 9. Regulatory & Algorithmic Governance Analysis (Hong Kong)

Operating a live Robo-Advisor in Hong Kong falls under the Securities and Futures Commission (**SFC**) regime and Hong Kong's **PDPO**. The dashboard's **Regulatory & Compliance** page enforces user acknowledgement of these boundaries before unlocking recommendations.

### 9.1 SFC Licensing & Online Advisory Guidelines

- **Required Licences**: Providing automated portfolio advice, order execution, or discretionary rebalancing in Hong Kong generally requires SFC **Type 1** (Dealing in Securities), **Type 4** (Advising on Securities), and/or **Type 9** (Asset Management) regulated activity licences. This prototype holds no licence and executes no real orders.
- **SFC *Guidelines on Online Distribution and Advisory Platforms* (July 2019)**: Require investor risk assessment, suitability matching, algorithm governance and testing, human oversight, and comprehensive audit-trail retention.
  - *Implemented in Prototype*: Structured 8-question risk profiling → mandatory compliance acknowledgement gate → deterministic suitability mapping to objective & hard concentration caps → auditable per-trade rule logs.
  - *Pre-Launch Requirements*: Client identity verification, product due diligence records, immutable advice audit logs, and licensed responsible-officer supervision.

### 9.2 Suitability Mapping

| Questionnaire Item | SFC Suitability Factor | Effect in Model |
| --- | --- | --- |
| Q1 — Investment Objective | Investment objectives | Equal-weight score (1–4 pts) → profile band |
| Q2–Q3 — Horizon & Max Holding Period | Investment horizon | Equal-weight score (2 items, 1–4 pts each) → profile band |
| Q4 — Share of Income Invested | Financial situation | Equal-weight score (1–4 pts) → profile band |
| Q5 — Emergency Cash Reserves | Financial capacity | Equal-weight score (1–4 pts) → profile band |
| Q6 — Investment Experience | Investment knowledge | Equal-weight score (1–4 pts) → profile band |
| Q7 — Max Acceptable Drawdown | Risk tolerance | Equal-weight score (1–4 pts) → profile band |
| Q8 — Reaction to a 15% Decline | Risk attitude (behavioural) | Equal-weight score (1–4 pts) → profile band |

### 9.3 KYC / AML & Personal Data (PDPO)

- **KYC / AML**: Production deployment requires full Customer Due Diligence (CDD), Ultimate Beneficial Owner (UBO) verification, source-of-funds checks, sanctions/PEP screening, and Suspicious Transaction Reporting (STR) to Hong Kong's Joint Financial Intelligence Unit (**JFIU**). None of these are implemented in the local prototype.
- **PDPO Compliance**: Financial profile responses constitute personal data under the Personal Data (Privacy) Ordinance. In this prototype, questionnaire answers and portfolio states remain strictly in ephemeral local session memory and are never persisted to a database. If the optional **Ask the bot** widget is used, only the user's question, active risk-profile label, and simulated 2025 trade summary are transmitted over HTTPS to Alibaba Cloud DashScope (Singapore region); users are explicitly warned not to enter personally identifiable information.

### 9.4 Algorithmic Risk Controls & Kill-Switch Specification

Drawing lessons from high-profile algorithmic failures such as Knight Capital (2012, `US$460M` loss in 45 minutes), algorithmic controls are structured across four layers:

| Control Layer | Mechanism | Prototype Status |
| --- | --- | --- |
| Portfolio Layer | Hard single-asset concentration cap | Implemented (`max_weight` + `RISK_CAP_TRIM`) |
| Order Layer | Single-order notional cap & daily turnover ceiling | Roadmap (pre-launch requirement) |
| Model Layer | Out-of-sample drift monitoring & auto-disable | Partial (walk-forward R² / QLIKE monitored; manual toggle) |
| Operational Layer | Staged rollout, real-time alerting, accountable operator | Roadmap (pre-launch requirement) |

**Target Production Kill-Switch Specification**:
1. **Trigger Thresholds**: Daily portfolio drawdown > 3%, or cumulative drawdown breaching profile limits (Conservative 10% / Balanced 20% / Aggressive 30%).
2. **Single-Action Shutoff**: One `kill_switch()` control executable by authorised risk staff, halting rebalancing and cancelling open orders within **60 seconds**.
3. **Fail-Safe Post-Stop State**: No new orders generated; existing positions preserved intact; immediate operational alert dispatched.
4. **Pre-Launch Rehearsal**: Mandatory live fire drill intentionally tripping a risk threshold to verify < 60-second containment before go-live.

### 9.5 HKEX Microstructure & AI Governance (EU AI Act Perspective)

- **HKEX Rules**: Point-in-time board-lot schedule (`LOT_SIZE_SCHEDULE`) and exact `Decimal` tick-size rounding (`TICK_TABLE`) are enforced throughout backtesting; stamp duty and statutory levies are quantified in sensitivity analysis.
- **AI Transparency & Human Oversight**: Consistent with international AI governance principles (including EU AI Act transparency and human-oversight standards), the system exposes RandomForest feature importances, reports negative out-of-sample R² transparently, logs every rule trigger, and keeps humans in control of risk confirmation and execution.

---

## 10. Automated Verification Suite

Every module is backed by deterministic verification scripts supporting both locked real data and offline synthetic (`--mock`) execution:

```bash
python check_data.py             # 11 / 11  — Data cleaning, PSD covariance, mock isolation
python check_portfolio.py        # 45 / 45  — Risk bands, SLSQP constraints, frontier, closed-form max_return
python check_ml.py               # 42 / 42  — Feature shifts, 5-day purge gap, clipping, reproducibility
python check_backtest.py         # 52 / 52  — Cash conservation, ticks, board lots, zero look-ahead
python check_signals.py          # 14 / 14  — MA/BOLL/MACD identities, scoring, zero look-ahead
python check_regime.py           # 16 / 16  — Multi-timeframe regime states, weight transitions
python check_trade_rules.py      # 69 / 69  — 32 rules, 1-day lag, intraday dedup, point-in-time lots, cap trim
python check_volatility.py       # 32 / 32  — HAR-RV vs RF vs Naive purged walk-forward & QLIKE
python backtest_2025.py          #  9 /  9  — Train/test separation, OOS backtests & ML RMSE/R²
python check_app.py              # 30 / 30  — All 8 pages (0 errors/warnings), compliance gate, bot, i18n, HSI KPIs
python make_report.py            # Regenerates all 2025 benchmark, strategy, ML, and risk-budget tables
```

All scripts also pass with `--mock` (`check_trade_rules.py --mock`: 65/65; `check_app.py --mock`: 29/29), totalling **320 automated checks** on real data.

---

## 11. Project Structure

```text
Robo-Advisor/
├── app.py                    # Streamlit entry point (8-page st.navigation, compliance gate, floating Qwen bot)
├── data_utils.py             # 10-stock HKEX universe, JSON I/O, point-in-time lots, Decimal tick rounding, mock engine
├── download_data.py          # Sole yfinance fetcher generating locked JSON snapshots under data/
├── risk_profile.py           # 8-question suitability form and Conservative / Balanced / Aggressive profiles
├── portfolio_optimizer.py    # Constrained Markowitz SLSQP (analytical gradients), closed-form max_return, frontier
├── ml_enhance.py             # RandomForest 5-day return forecaster with chronological purge gap & fallback
├── volatility.py             # HAR-RV volatility forecaster, purged walk-forward (QLIKE), Σ = D R D builder
├── trade_rules.py            # Active Bollinger + Granville + volume + regime-gated execution rules
├── signals.py                # Experimental MA / MACD / Bollinger composite scoring engine
├── regime.py                 # Experimental 3-layer multi-timeframe regime tracking framework
├── backtest_utils.py         # Walk-forward & signal-driven HKEX backtest simulator (lots, ticks, drift trim)
├── backtest_2025.py          # Standalone 2025 out-of-sample evaluation script
├── eda_charts.py             # EDA plots and interactive / animated Plotly candlestick charts with B/S markers
├── portfolio_charts.py       # Allocation pies, efficient frontier, NAV/drawdown, and Portfolio vs HSI charts
├── ui_theme.py               # Dark / Light theme tokens, CSS system, and reusable UI components
├── i18n.py                   # Bilingual English / Traditional Chinese localisation (English default)
├── make_report.py            # Programmatic report generator for reproducible 2025 performance tables
├── check_*.py                # 10 automated test suites (data, portfolio, ML, backtest, rules, vol, app)
├── run.bat                   # Windows one-click uv launcher with offline fallback
├── requirements.txt          # Pinned dependency ranges (Python 3.11–3.12, Streamlit >= 1.65)
├── .streamlit/config.toml    # Default dark theme, cross-platform fonts, and safe error display
└── data/                     # Locked local JSON datasets (daily, hourly, volume, ^HSI, 2800.HK, OHLC caches)
```

---

## 12. Limitations & Roadmap

### Key Limitations

1. **Single Out-of-Sample Year (2025)**: One bull market year is insufficient to establish long-term strategy superiority; supplementary 2022 bear-market checks rely on a shorter (~490-day) training window.
2. **Universe Size & Survivorship Bias**: Ten pre-2020 Hong Kong large-cap stocks introduce inherent survivorship bias; historical return rankings showed weak negative persistence into 2025 (Spearman −0.19).
3. **Optimistic Execution & Zero-Fee Baseline**: Trades fill at bar close with zero slippage, bid-ask spread, or market impact (note that 1 board lot of HSBC represents ~4.7% of a `HK$1,000,000` portfolio). Real HKEX transaction fees would reduce 2025 signal-driven returns by ~2.06–2.67pp.
4. **ML Generalisation Boundaries**: Daily return forecasting failed out of sample (R² = −0.1001); HAR-RV volatility forecasting achieved statistically modest but consistent QLIKE gains (`8/10` stocks), yet reduced 2025 bull-market return when applied to static weights.
5. **Prototype Regulatory Scope**: No live brokerage connectivity, KYC/AML onboarding, immutable advice audit trail, or automated production kill switch.

### Future Roadmap

- **Execution Cost Integration**: Optional toggleable HKEX fee model incorporating minimum brokerage and `HK$1`-rounded stamp duty.
- **Multi-Regime Out-of-Sample Testing**: Expand universe and evaluate additional historical bear/sideways years alongside VR/ARBR sell-filter validation on 2023–2024.
- **Compliance & Risk Infrastructure**: Integrate eKYC/AML verification, immutable advice logging, order-level notional limits, and a rehearsed 60-second kill switch prior to any live pilot.

---

## 13. References

- Markowitz, H. (1952). *Portfolio Selection*. The Journal of Finance, 7(1), 77–91.
- Granville, J. E. (1963). *Granville's New Key to Stock Market Profits*. Prentice-Hall.
- Bollinger, J. (2002). *Bollinger on Bollinger Bands*. McGraw-Hill.
- Corsi, F. (2009). *A Simple Approximate Long-Memory Model of Realized Volatility*. Journal of Financial Econometrics, 7(2), 174–196.
- Securities and Futures Commission (SFC) (2019). *Guidelines on Online Distribution and Advisory Platforms*. Hong Kong.
- HKEX (2025). *Change in Board Lot Size — BYD Company Limited (1211.HK)*, HKEXnews Filing `2025082901562.pdf`.
