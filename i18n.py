"""介面語言：中文 / English（2026-11-17 新增）。

用法：
- app.py 每次 run 開頭 set_lang()；之後任何地方 T("中文", "English") 揀字。
- 計算模組（risk_profile / backtest_utils / ml_enhance …）繼續出中文，唔使改；
  顯示嗰陣用 tc() 譯單個固定字串（表頭、標籤、題目），用 tdf() 譯成個 DataFrame
  （欄名、index、固定標籤格、原因句子嘅片語）。
- 計算結果唔受語言影響，所以 st.cache_data 唔使將語言加入 key。
"""

from __future__ import annotations

import threading

import pandas as pd

LANGS: dict[str, str] = {"中文": "zh", "English": "en"}
DEFAULT_LANG_LABEL = "English"  # 2026-11-18 使用者最終決定：預設英文（中間一度話改返中文，23:23 更正話講錯咗，預設應該係英文）

# ponytail: Streamlit 每個 session 嘅 script 喺自己條 thread 跑，所以用 thread-local 記語言就夠，唔使周圍傳參數。
_local = threading.local()


def set_lang(code: str) -> None:
    _local.lang = code if code in ("zh", "en") else "en"


def lang() -> str:
    return getattr(_local, "lang", "en")


def is_en() -> bool:
    return lang() == "en"


def T(zh: str, en: str) -> str:
    """揀字：英文模式回傳 en，否則 zh。"""
    return en if is_en() else zh


# 固定中文字串 → 英文（計算模組出嘅表頭、標籤、題目、選項、風險等級文案、股票名）。
EN: dict[str, str] = {
    # --- risk_profile：問卷題目、說明、選項 ---
    '你的投資目標是？': 'What is your investment objective?',
    '投資目標直接反映你願意為回報承受幾大風險。': 'Your objective directly reflects how much risk you are willing to take for returns.',
    '資本保障：旨在保障本金，爭取穩定但較低的回報': 'Capital preservation: protect principal, aiming for stable but lower returns',
    '收益：旨在收取定期收益（利息／股息），本金輕微波動可接受': 'Income: earn regular income (interest / dividends); minor fluctuation in principal is acceptable',
    '平衡增長：旨在平衡收益與增長，中等波動可接受': 'Balanced growth: balance income and growth; moderate volatility is acceptable',
    '進取型增長：旨在透過投資以爭取最高總回報，投資可能包括槓桿及複雜／非傳統產品': 'Aggressive growth: seek the highest total return; may include leveraged and complex / non-traditional products',
    '你的投資期限大約多長？（短期內是否需要取回本金）': 'What is your approximate investment horizon? (Will you need the principal back soon?)',
    '投資期限越長，越有時間承受短期波動、等待價值回歸。': 'The longer the horizon, the more time to ride out short-term volatility and wait for values to recover.',
    '少於 1 年': 'Less than 1 year',
    '1 – 3 年': '1 – 3 years',
    '3 – 5 年': '3 – 5 years',
    '5 年以上': 'More than 5 years',
    '你可接受的最長投資年期是？': 'What is the longest investment period you can accept?',
    '最長可接受年期越長，越有時間承受短期波動、等待價值回歸。': 'The longer the maximum acceptable period, the more time to ride out short-term volatility and wait for values to recover.',
    '1 年或以下': '1 year or less',
    '3 年或以下': '3 years or less',
    '5 年或以下': '5 years or less',
    '10 年或以下': '10 years or less',
    '你計劃將收入的多少百分比分配作投資及儲蓄用途？': 'What percentage of your income do you plan to allocate to investing and saving?',
    '願意將較高比例收入投放市場，代表承受能力較高。': 'Willingness to put a larger share of income into the market indicates a higher capacity for risk.',
    '10% 或以下': '10% or less',
    '10% 至 20%': '10% to 20%',
    '20% 至 30%': '20% to 30%',
    '超過 30%': 'More than 30%',
    '你已預留多少個月的支出作為緊急備用資金？（不包括投資資產）': 'How many months of expenses have you set aside as an emergency fund? (excluding investment assets)',
    '應急儲備越充足，越有能力承受投資波動而唔使被迫賣出。': 'The larger your emergency reserve, the better you can withstand volatility without being forced to sell.',
    '少於 3 個月': 'Less than 3 months',
    '3 至 <6 個月': '3 to <6 months',
    '6 至 <12 個月': '6 to <12 months',
    '12 個月或以上': '12 months or more',
    '你的投資經驗如何？': 'How much investment experience do you have?',
    '有實戰經驗的投資者通常對波動與回撤有更真實的心理預期。': 'Investors with hands-on experience usually have more realistic expectations of volatility and drawdowns.',
    '完全沒有投資經驗': 'No investment experience',
    '少於 2 年，主要買過基金或定期存款': 'Less than 2 years, mainly funds or time deposits',
    '2 – 5 年，自己選股或買賣 ETF': '2 – 5 years, picking stocks or trading ETFs myself',
    '5 年以上，熟悉股票、ETF、債券等多種資產': 'More than 5 years, familiar with stocks, ETFs, bonds and other assets',
    '組合一年內最多下跌幾多，你先接受到？（可接受的最大回撤）': 'What is the largest one-year decline in your portfolio you could accept? (maximum acceptable drawdown)',
    '最大回撤是評估風險承受能力最直接的指標之一。': 'Maximum drawdown is one of the most direct measures of risk tolerance.',
    '最多只能接受 5% 的下跌': 'A decline of up to 5% only',
    '最多能接受 15% 的下跌': 'A decline of up to 15%',
    '最多能接受 30% 的下跌': 'A decline of up to 30%',
    '30% 以上的下跌也可以接受': 'A decline of more than 30% is acceptable',
    '假設組合在一個月內下跌 15%，你會怎麼做？': 'If your portfolio fell 15% within a month, what would you do?',
    '面對虧損的第一反應，往往比自評風險偏好更真實。': 'Your first reaction to losses is often more telling than a self-assessed risk appetite.',
    '立即全部賣出，避免繼續虧損': 'Sell everything immediately to avoid further losses',
    '賣出一部分，降低風險': 'Sell part of it to reduce risk',
    '繼續持有，觀察一段時間': 'Keep holding and watch for a while',
    '趁低加碼買入': 'Buy more on the dip',
    # --- risk_profile：三檔風險等級 ---
    '保守型（Conservative）': 'Conservative',
    '優先控制波動與回撤': 'Prioritise controlling volatility and drawdown',
    '目標函數 **min_variance**：在可行範圍內最小化組合年化變異數，令淨值曲線盡量平順。\n\n單一資產權重上限 **15%**（最少要分散到 7 檔），避免任何一隻股票主導整個組合；預期會偏向港燈-SS、中國移動、領展房產基金等低波動防守型標的。\n\n適合投資期限較短、對本金損失容忍度低的投資者。代價是長期預期收益通常低於進取型組合。': "Objective **min_variance**: minimise the portfolio's annualised variance within the feasible set, keeping the NAV curve as smooth as possible.\n\nPer-asset weight cap **15%** (at least 7 holdings), so no single stock dominates the portfolio; expect a tilt toward low-volatility defensive names such as HK Electric, China Mobile and Link REIT.\n\nSuitable for investors with a shorter horizon and low tolerance for loss of principal. The trade-off is a long-run expected return that is usually lower than an aggressive portfolio's.",
    '保守不等於保本：最小方差組合仍可能在市場急跌時出現明顯回撤。': 'Conservative does not mean capital-guaranteed: a minimum-variance portfolio can still suffer a notable drawdown in a sharp market sell-off.',
    '平穩型（Balanced）': 'Balanced',
    '在收益與風險之間取得平衡': 'Balance return and risk',
    '目標函數 **max_sharpe**：最大化風險調整後報酬（以無風險利率 3% 計算超額收益）。\n\n單一資產權重上限 **20%**，容許適度集中於高 Sharpe 標的，同時保留分散效果。\n\n適合投資期限 2–5 年、能承受中等波動的投資者。這也是多數 Robo-Advisor 的預設檔位。': 'Objective **max_sharpe**: maximise risk-adjusted return (excess return over a 3% risk-free rate).\n\nPer-asset weight cap **20%**, allowing moderate concentration in high-Sharpe names while keeping diversification.\n\nSuitable for investors with a 2–5 year horizon who can tolerate moderate volatility. This is also the default tier for most robo-advisors.',
    'Sharpe 最大化依賴歷史平均收益估計，估計誤差會直接影響權重。': 'Sharpe maximisation relies on estimates of historical mean returns; estimation error feeds directly into the weights.',
    '進取型（Aggressive）': 'Aggressive',
    '以追求預期收益為目標，接受較大波動': 'Pursue expected return, accepting higher volatility',
    '目標函數 **max_return**：在權重上限內最大化組合預期年化收益。\n\n單一資產權重上限 **25%**，容許適度集中，預期會偏重歷史收益最高的標的。\n\n適合投資期限 5 年以上、有實戰經驗、能承受 30% 以上回撤的投資者。注意：最大化歷史收益本質上是在押注「過去的贏家會延續」，並不保證未來回報。': 'Objective **max_return**: maximise the portfolio\'s expected annual return within the weight cap.\n\nPer-asset weight cap **25%**, allowing moderate concentration; expect a tilt toward the names with the highest historical returns.\n\nSuitable for investors with a horizon of 5+ years, hands-on experience and the ability to withstand drawdowns above 30%. Note: maximising historical return is essentially a bet that "past winners keep winning" and does not guarantee future returns.',
    '進取型組合的行業與個股集中度較高，短期回撤可能顯著大於保守型。': "An aggressive portfolio has higher sector and single-stock concentration; short-term drawdowns can be significantly larger than a conservative one's.",
    # --- data_utils：資產池名稱（公司官方英文名）---
    "中芯國際 (半導體)": "SMIC (Semiconductors)",
    "匯豐控股 (銀行)": "HSBC Holdings (Banking)",
    "友邦保險 (保險)": "AIA Group (Insurance)",
    "中國海洋石油 (能源)": "CNOOC (Energy)",
    "領展房產基金 (房地產)": "Link REIT (Real Estate)",
    "中國生物製藥 (醫療保健)": "Sino Biopharmaceutical (Healthcare)",
    "中煙香港 (煙草消費)": "China Tobacco International (HK) (Tobacco)",
    "港燈-SS (公用事業)": "HK Electric Investments-SS (Utilities)",
    "中國移動 (電訊)": "China Mobile (Telecom)",
    "比亞迪股份 (新能源車)": "BYD Company (New Energy Vehicles)",
    # --- 通用表頭 ---
    "股票代碼": "Ticker",
    "代碼": "Ticker",
    "名稱": "Name",
    "日期": "Date",
    "方向": "Side",
    "價格": "Price",
    "股數": "Shares",
    "成交金額": "Amount",
    "手續費": "Fee",
    "原因": "Reason",
    "觸發訊號": "Trigger signal",
    "權重": "Weight",
    "收市價": "Close",
    "價格 (HKD)": "Price (HKD)",
    "持倉市值 (HKD)": "Market value (HKD)",
    "相關係數": "Correlation",
    "買入": "Buy",
    "賣出": "Sell",
    "冇交易": "No trade",
    # --- data_utils：summary_table、訊息 ---
    "年化平均收益": "Mean annual return",
    "年化波動": "Annualised volatility",
    "樣本內累計收益": "In-sample cumulative return",
    "樣本內 CAGR": "In-sample CAGR",
    "樣本內最大回撤": "In-sample max drawdown",
    "使用者勾選「強制使用模擬數據」，本頁所有數字均來自可復現的模擬價格。":
        "\"Force simulated data\" is on: every number on this page comes from reproducible simulated prices.",
    "已使用模擬數據。": "Using simulated data.",
    "模擬小時數據 (每日收盤價重複 7 個小時 bar)。": "Simulated hourly data (daily close repeated as 7 hourly bars).",
    "模擬區間太短，無法產生足夠的樣本": "Simulation window too short to generate enough samples",
    "小時線下載後清洗為空": "Hourly data is empty after cleaning",
    # --- portfolio_optimizer ---
    "最小變異數 Min Variance": "Min Variance",
    "最大 Sharpe Max Sharpe": "Max Sharpe",
    "最大預期收益 Max Return": "Max Return",
    "推薦組合（最小變異數 Min Variance）": "Recommended (Min Variance)",
    "推薦組合（最大 Sharpe Max Sharpe）": "Recommended (Max Sharpe)",
    "推薦組合（最大預期收益 Max Return）": "Recommended (Max Return)",
    "年化預期收益": "Expected annual return",
    # --- backtest_utils ---
    "每日": "Daily",
    "每小時": "Hourly",
    "每月": "Monthly",
    "每季": "Quarterly",
    "手續費 $0（唔計交易成本）": "Fee $0 (no transaction costs)",
    "價格數據為空，無法執行回測": "Price data is empty; cannot run the backtest",
    # --- K 線週期（app 選項值）---
    "小時K": "Hourly",
    "日K": "Daily",
    "周K": "Weekly",
    "月K": "Monthly",
    "季K": "Quarterly",
    "年K": "Yearly",
    # --- ml_enhance ---
    "1 日 lag 收益": "1-day lagged return",
    "2 日 lag 收益": "2-day lagged return",
    "3 日 lag 收益": "3-day lagged return",
    "5 日 lag 收益": "5-day lagged return",
    "10 日 lag 收益": "10-day lagged return",
    "20 日 lag 收益": "20-day lagged return",
    "MA5 / MA20 比率": "MA5 / MA20 ratio",
    "20 日滾動波動": "20-day rolling volatility",
    "ML 5 日預測": "ML 5-day forecast",
    "ML 5 日預測（原始）": "ML 5-day forecast (raw)",
    "ML 年化預測": "ML annualised forecast",
    "測試集 RMSE (5 日)": "Test RMSE (5-day)",
    "測試集 R²": "Test R²",
    "訓練樣本": "Train samples",
    "測試樣本": "Test samples",
    "狀態": "Status",
    "歷史年化收益": "Historical annual return",
    "差異（ML − 歷史）": "Diff (ML − historical)",
    "歷史收益版權重": "Weight (historical returns)",
    "ML 收益版權重": "Weight (ML returns)",
    "差異（百分點）": "Diff (pp)",
    "特徵": "Feature",
    "說明": "Description",
    "平均特徵重要性": "Mean feature importance",
    "收益輸入": "Return input",
    "預期年化收益": "Expected annual return",
    "最大單一權重": "Max single weight",
    "持有檔數": "Holdings",
    "歷史平均收益版": "Historical mean returns",
    "ML 預測收益版": "ML predicted returns",
    # --- volatility ---
    "日分量（|日對數收益| 年化）": "Daily component (|daily log return|, annualised)",
    "週分量（5 日滾動波動，年化）": "Weekly component (5-day rolling vol, annualised)",
    "月分量（22 日滾動波動，年化）": "Monthly component (22-day rolling vol, annualised)",
    "波動之波動（22 日）": "Vol of vol (22-day)",
    "MA5/MA20 偏離": "MA5/MA20 gap",
    "5 日平均絕對收益（年化）": "5-day mean absolute return (annualised)",
    "預測 5 日年化波動": "Forecast 5-day annualised vol",
    "QLIKE 勝 naive": "QLIKE beats naive",
    "波動率預測：樣本不足，全部回退到 22 日已實現波動。":
        "Volatility forecast: insufficient samples; all fall back to 22-day realised volatility.",
    # --- regime ---
    "模式": "Mode",
    "週線模式": "Weekly mode",
    "動作": "Action",
    "DIF 喺零軸上": "DIF above zero",
    "多頭跟蹤": "Bull (trend-following)",
    "空頭跟蹤": "Bear (trend-following)",
    "震盪觀望": "Range (wait and see)",
    "多頭": "Bull",
    "空頭": "Bear",
    "震盪": "Range",
    "買入／持有": "Buy / Hold",
    "持有唔加倉": "Hold (no adding)",
    "離場／唔買": "Exit / No buy",
    # --- signals ---
    "中性": "Neutral",
    "強勢": "Strong",
    "弱勢": "Weak",
    "MA 評分": "MA score",
    "MACD 評分": "MACD score",
    "BOLL 評分": "BOLL score",
    "總分": "Total score",
    "訊號": "Signal",
    # --- app.py 快取 helper 嘅標籤 ---
    "期間": "Period",
    "風險等級": "Risk profile",
    "無過濾": "No filter",
    "有框架": "With framework",
    "有過濾": "With filter",
    "差 (pp)": "Diff (pp)",
    "2022（跌市）": "2022 (bear market)",
    "2025（升市）": "2025 (bull market)",
    # --- ui_theme.MODES ---
    ":material/light_mode: 白色": ":material/light_mode: Light",
    ":material/dark_mode: 黑色": ":material/dark_mode: Dark",
}
# trade_rules.latest_trade_rules 嘅「MA{p}訊號」欄
EN.update({f"MA{p}訊號": f"MA{p} signal" for p in (5, 10, 20, 60, 120, 250)})

# 句子片語 → 英文（例如交易原因「葛蘭碧 4 票買入 vs 1 票賣出（MA5…）」），按次序 str.replace。
# 長片語放前面，避免短片語先食咗佢；最後先換全形標點。
FRAGMENTS: list[tuple[str, str]] = [
    # --- trade_rules：BOLL 原因 ---
    ("BOLL 突破上軌＋MACD 低位金叉＋量能確認（當日量＞20 日均量）",
     "BOLL upper-band breakout + MACD golden cross below zero + volume confirmation (volume > 20-day avg)"),
    ("BOLL 突破上軌＋MACD 低位金叉", "BOLL upper-band breakout + MACD golden cross below zero"),
    ("收市價跌穿 BOLL 下軌（超賣買入）", "Close broke below lower BOLL band (oversold buy)"),
    ("收市價上穿 BOLL 中軌（加碼）", "Close crossed above middle BOLL band (add)"),
    ("收市價跌穿 BOLL 中軌", "Close broke below middle BOLL band"),
    # --- trade_rules：葛蘭碧投票 ---
    ("葛蘭碧 ", "Granville "),
    (" 票買入 vs ", " buy vs "),
    (" 票賣出 vs ", " sell vs "),
    (" 1 票買入（", " 1 buy vote ("),
    (" 1 票賣出（", " 1 sell vote ("),
    (" 票買入（", " buy votes ("),
    (" 票賣出（", " sell votes ("),
    # --- trade_rules：各條 MA 嘅葛蘭碧規則（MA{p} 喺片語後面）---
    *[(f"貼近 MA{p} 回升", f"rebound near MA{p}") for p in (5, 10, 20, 60, 120, 250)],
    ("遠低於 MA", "far below MA"),
    ("遠高於 MA", "far above MA"),
    ("升唔到 MA", "failed to reclaim MA"),
    ("上穿 MA", "crossed above MA"),
    ("跌穿 MA", "broke below MA"),
    # --- data_utils：數據來源訊息 ---
    ("小時線數據來自 ", "Hourly data from "),
    ("數據來自 ", "Data from "),
    ("，由 download_data.py 用 yfinance (1h) 下載並用日線調整價校正。",
     ", downloaded by download_data.py via yfinance (1h) and adjusted with daily adjusted prices."),
    ("，由 download_data.py 用 yfinance (1h) 下載 (", ", downloaded by download_data.py via yfinance (1h) ("),
    ("，由 download_data.py 用 yfinance 下載 (", ", downloaded by download_data.py via yfinance ("),
    (")，本程式冇直接下載。", "); this app does not download data itself."),
    (")，只用作評估，唔用嚟訓練。", "); used for evaluation only, never for training."),
    (")，訓練繼續用日線。", "); training still uses daily data."),
    ("以下標的無有效數據，已從本次分析中剔除：", "No valid data for these tickers; excluded from this analysis: "),
    ("（可留意是否停牌或代碼有誤）", " (check for a trading suspension or a wrong ticker)"),
    ("yfinance 下載失敗（", "yfinance download failed ("),
    ("），已自動切換到模擬數據。", "); switched to simulated data automatically."),
    ("清洗後只剩 ", "only "),
    (" 個交易日，不足以做統計", " trading days left after cleaning, too few for statistics"),
    ("yfinance 回傳空 DataFrame", "yfinance returned an empty DataFrame"),
    ("yfinance 回傳欄位缺少 Close", "yfinance response is missing the Close column"),
    ("yfinance 回傳欄位缺少 Volume", "yfinance response is missing the Volume column"),
    # --- portfolio_optimizer：notes ---
    ("單資產上限 ", "Per-asset cap "),
    (" 隻 = ", " assets = "),
    (" < 1，約束不可行；已自動放寬上限到 ", " < 1, infeasible; cap relaxed automatically to "),
    ("所有資產預期超額收益均 ≤ 0（無風險利率 ", "All assets have expected excess return <= 0 (risk-free rate "),
    ("），最大夏普改回退到最小方差組合。", "); max-Sharpe fell back to minimum-variance portfolio."),
    ("SLSQP 未完全收斂（", "SLSQP did not fully converge ("),
    ("），已對結果做可行性投影。", "); result projected onto the feasible set."),
    ("優化求解失敗（", "Optimisation failed ("),
    ("），回退到上限內的等權重組合。", "); fell back to a capped equal-weight portfolio."),
    ("推薦組合（", "Recommended ("),
    # --- backtest_utils：錯誤訊息 ---
    ("樣本只有 ", "Only "),
    (" 個交易日，不足以在累積 ", " trading days in the sample, not enough to schedule a rebalance after "),
    (" 日歷史後安排任何再平衡日", " days of history"),
    # --- ml_enhance：狀態、摘要 ---
    ("fallback：", "fallback: "),
    ("可用樣本僅 ", "only "),
    (" 筆（< ", " usable samples (< "),
    ("訓練/測試樣本不足（", "insufficient train/test samples ("),
    ("訓練失敗（", "training failed ("),
    ("預測失敗（", "prediction failed ("),
    ("最新特徵不足，無法預測", "insufficient latest features to predict"),
    ("ML 預測完成：全部 ", "ML forecast done: all "),
    ("ML 預測完成：", "ML forecast done: "),
    (" 隻使用 RandomForest（n_estimators=", " use RandomForest (n_estimators="),
    (" 隻使用 RandomForest，", " use RandomForest, "),
    (" 隻回退到歷史平均收益。", " fall back to historical mean returns."),
    # --- volatility：摘要 ---
    ("波動率預測（HAR-RV，horizon=", "Volatility forecast (HAR-RV, horizon="),
    (" 日）：", " days): "),
    (" 隻股票。walk-forward 平均 R² ", " stocks. Walk-forward mean R² "),
    ("（naive ", " (naive "),
    ("），平均 QLIKE ", "), mean QLIKE "),
    # --- 全形標點（放最後）---
    ("）。", ")."),
    ("（", " ("),
    ("）", ")"),
    ("、", ", "),
    ("，", ", "),  # 2026-11-18 補：葛蘭碧原因入面用全形逗號分隔各條 MA（例「MA5 上穿 MA，MA20 貼近 MA60 回升」）
    ("；", "; "),
    ("：", ": "),
    ("。", "."),
]


def tc(text):
    """譯單個固定字串；冇對照就原樣返回（非字串都原樣返回）。"""
    if not is_en() or not isinstance(text, str):
        return text
    if text in EN:
        return EN[text]
    out = text
    for zh, en in FRAGMENTS:
        if zh in out:
            out = out.replace(zh, en)
    return out


def tdf(df: pd.DataFrame) -> pd.DataFrame:
    """譯 DataFrame：欄名、index 標籤、index 名、文字格。中文模式原樣返回（唔複製）。"""
    if not is_en():
        return df
    out = df.rename(columns=tc, index=lambda v: tc(v))
    out.columns.name = tc(out.columns.name)
    out.index.name = tc(out.index.name)
    for idx in range(out.shape[1]):
        series = out.iloc[:, idx]
        # 2026-11-18 修正：pandas 3.x 字串欄 dtype 係 str 唔係 object，
        # 舊寫法 `dtype == object` 會跳過晒所有文字欄（股票名、觸發訊號原因），
        # 英文模式下表頭譯咗、格仔內容留返中文。改用 is_string_dtype 涵蓋 object / str / StringDtype；
        # 用 iloc 按位置處理避免同名欄回傳 DataFrame，亦支援 CategoricalDtype。
        if isinstance(series.dtype, pd.CategoricalDtype):
            out.iloc[:, idx] = series.cat.rename_categories(tc)
        elif pd.api.types.is_string_dtype(series.dtype):
            out.iloc[:, idx] = series.map(tc)
    return out


def fmt(formats: dict) -> dict:
    """Styler.format 嘅 {欄名: 格式}：欄名跟 tdf 一齊譯。"""
    return {tc(k): v for k, v in formats.items()}
