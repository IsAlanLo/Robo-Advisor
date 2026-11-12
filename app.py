"""港股 Robo-Advisor & Portfolio Optimisation Dashboard
階段 3：風險問卷 → 風險等級 → Markowitz 推薦組合（可選 ML 增強）

運行：
    streamlit run app.py

固定 UI 流程
------------
1. 打開頁面先顯示風險承受能力問卷（8 題）。
2. 未提交問卷前不顯示任何組合結果。
3. 提交後顯示風險等級、策略說明與 Markowitz 推薦組合（權重表、餅圖、指標卡、
   有效前沿、樣本內累計曲線）。
4. 側邊欄可勾選「使用 ML 預測收益增強 Markowitz」：用 RandomForest 預測未來 5 日收益
   並年化，作為 Markowitz 的 expected returns，並與歷史收益版本對比。
5. 頁面底部固定免責聲明。
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import backtest_utils as bt
import data_utils as du
import eda_charts as eda
import ml_enhance as ml
import portfolio_charts as pcharts
import portfolio_optimizer as po
import regime as rg
import risk_profile as rp
import signals as sg
import trade_rules as tr
import ui_theme as ui

DISCLAIMER = (
    "⚠️ **免責聲明**：本應用程式為課程原型（course prototype），僅用於技術示範與學術討論，"
    "**不構成任何投資建議、投資要約或買賣推薦**。所有價格、收益率與模型輸出均可能延遲、"
    "不完整或包含誤差；歷史數據、樣本內回測與機器學習預測均不代表未來表現。任何實際投資"
    "決策及其風險應由使用者自行判斷並承擔，如有需要請諮詢持牌專業人士。"
)

BACKTEST_NOTE = (
    "⚠️ **這不是嚴格的 walk-forward 回測**：推薦權重是用「整個樣本期」的歷史數據優化出來的，"
    "再套回同一段歷史價格，存在樣本內前視偏誤（look-ahead bias），實際表現通常會比此曲線差。"
    "此圖只用作說明組合的風險特徵，不能當作未來回報的預測。"
)

st.set_page_config(
    page_title="港股 Robo-Advisor | 階段 3 ML 增強",
    page_icon="📊",
    layout="wide",
)

# 全域主題：金融科技藍 + 淺灰白卡片（CSS 集中在 ui_theme.py，見該檔註解）
ui.inject_css()


# ---------------------------------------------------------------------------
# 數據載入（帶快取，避免每次 rerun 都重新下載）
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="正在下載並清洗港股日線數據…", ttl=3600)
def load_market_data(start: str, end: str, force_mock: bool) -> du.MarketData:
    # V2: 數據唔係由 app.py 直接下載。先讀 data/train_prices_2020_2024.json
    # (由 download_data.py 用富途 OpenAPI 下載)；檔案唔存在先至下載。
    # start / end 已經鎖定 (2020-01-01 → 2024-12-31)，呢度只係保留參數名。
    return du.load_locked_prices(force_mock=force_mock)


@st.cache_data(show_spinner="正在為每隻股票訓練 RandomForest 模型…", ttl=3600)
def load_ml_predictions(prices: pd.DataFrame) -> ml.MLPredictions:
    """快取 ML 預測結果（RF 訓練需要幾秒，避免每次 rerun 重跑）。"""
    return ml.predict_annual_returns(prices)


@st.cache_data(show_spinner=False)
def _cached_trade_actions_2025(force_mock: bool):
    """2025 年買賣訊號（BOLL + 葛蘭碧 + MACD + 量能）：用成段歷史（訓練日線 + 2025 日線）
    計指標，咁 2025-01-02 嗰陣 MA20 / BOLL / MACD / 20 日均量已經有數據，唔會因為暖機期出唔到訊號；
    再切返 2025 年嗰段畀回測用。訊號本身只係用收市價同成交量計，唔會用 2025 年數據重新計權重。

    2026-11-12：加入成交量（`data/volume_2020_2025.json`）做量價確認，
    突破上軌要「當日量 > 20 日均量」先算數，通過嘅會標記 STRONG_BUY。
    """
    train = du.load_locked_prices(force_mock=force_mock).prices
    test = du.load_test_prices(force_mock=force_mock).prices
    full = pd.concat([train, test])
    volume = du.load_locked_volume(force_mock=force_mock)
    actions = tr.panel_trade_actions(full, volume=volume)
    # 執行滯後一日：t 日收市先確認到訊號，t+1 日先可以落單（消除 look-ahead）。
    # 滯後之後 2025 年第一日執行的是 2024-12-31 的訊號。
    return tr.execution_actions(actions, lag=1).loc[test.index]


@st.cache_data(show_spinner=False)
def _cached_trade_reasons_2025(force_mock: bool):
    """2025 年買賣原因（同 _cached_trade_actions_2025 對齊：同一組規則、同一日滯後）。
    每格係一句中文原因，解釋嗰日點解出 BUY / STRONG_BUY / SELL / ADD；
    HOLD 嗰格係空字串。用途：交易記錄表「觸發訊號」欄。
    注意：原因對應嘅係訊號日（收市計出嗰日），所以同 actions 一樣 shift(1)，
    先至對得上交易日（t 日訊號嘅原因，t+1 日執行嗰陣先用得）。"""
    train = du.load_locked_prices(force_mock=force_mock).prices
    test = du.load_test_prices(force_mock=force_mock).prices
    full = pd.concat([train, test])
    volume = du.load_locked_volume(force_mock=force_mock)
    reasons = tr.panel_trade_reasons(full, volume=volume)
    return reasons.shift(1).fillna("").loc[test.index]


@st.cache_data(show_spinner=False)
def _cached_2025_backtest(weights, test_prices, initial_capital, fee_rate, rebalance_freq, trade_actions=None):
    """快取 2025 年固定權重回測結果：結果只由（權重、測試價、本金、手續費、再平衡頻率、買賣訊號）決定，
    拖動畫面日期 slider 嗰陣唔使重跑回測，個 slider 先至唔會 lag。
    2026-11-11 起用訊號交易（BOLL + 葛蘭碧）：BUY / ADD 買到目標權重，SELL 清倉，HOLD 唔郁；
    半手規則已經刪除，訊號本身就係觸發條件。"""
    return bt.run_fixed_weight_rebalance_backtest(
        test_prices, weights,
        initial_capital=initial_capital, fee_rate=fee_rate,
        rebalance_freq=rebalance_freq,
        trade_actions=trade_actions,
    )


@st.cache_data(show_spinner="正在模擬持倉與交易明細…", ttl=3600)
def load_backtest(
    prices: pd.DataFrame,
    profile_key: str,
    rebalance_freq: str,
    fee_rate: float,
    initial_capital: float,
) -> bt.BacktestResult:
    """快取回測結果（每月再平衡需要多次 SLSQP 求解）。

    參數一律用基本型別，避免 Streamlit 快取對自訂物件的 hash 問題。
    """
    config = bt.BacktestConfig(
        initial_capital=initial_capital,
        rebalance_freq=rebalance_freq,
        fee_rate=fee_rate,
    )
    return bt.run_rebalance_backtest(prices, rp.profile_from_key(profile_key), config)


# ---------------------------------------------------------------------------
# 側邊欄設定
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SidebarConfig:
    """側邊欄所有設定的一次性快照。"""

    start: str
    end: str
    force_mock: bool
    use_ml: bool
    rebalance_freq: str        # "D" / "M" / "Q"
    fee_rate: float            # 小數，例如 0.001 = 0.1%
    initial_capital: float


# ---------------------------------------------------------------------------
# 問卷狀態管理
# ---------------------------------------------------------------------------
def reset_assessment() -> None:
    """清空問卷答案與評估結果，回到「未提交」狀態。"""
    for question in rp.QUESTIONS:
        st.session_state.pop(f"q_{question.key}", None)
    for key in ("risk_score", "risk_profile_key", "assessment_done"):
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# 側邊欄
# ---------------------------------------------------------------------------
def render_sidebar() -> SidebarConfig:
    with st.sidebar:
        st.header("⚙️ 數據設定")

        # V2: 日期已鎖定，唔可以再改。訓練期 2020-01-01 → 2024-12-31，
        # 2025 年只作測試（見 backtest_2025.py），唔可以用 2025 年數據訓練。
        # UI：用輕量資訊卡取代大面積高亮的 st.info。
        ui.info_card(
            "🔒 日期已鎖定",
            [
                ("起始日期", du.DEFAULT_START),
                ("結束日期", du.DEFAULT_END),
                ("2025 年數據", "只作樣本外測試"),
            ],
        )
        force_mock = st.checkbox(
            "強制使用模擬數據（Mock）",
            value=False,
            help="勾選後完全不下載網絡數據，改用固定隨機種子（seed=42）生成的模擬價格。",
        )

        if st.button("🔄 清除快取並重新下載"):
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.subheader("🤖 ML 增強")
        use_ml = st.checkbox(
            "使用 ML 預測收益增強 Markowitz",
            value=False,
            help="勾選後用 RandomForestRegressor 預測每隻股票未來 5 日收益並年化（×250/5），"
            "作為 Markowitz 的 expected returns，並與歷史收益版本對比。"
            "協方差矩陣仍用歷史數據估計。",
        )
        st.caption("⚠️ ML 預測僅作課程原型示範，結果可能不穩定，不構成投資建議。")

        st.divider()
        st.subheader("📋 投資記錄設定")
        # 2026-11-11 使用者鎖定：初始資金 HK$1,000,000、每日再平衡，側邊欄唔可以再改。
        ui.info_card(
            "🔒 模擬設定（已鎖定）",
            [
                ("初始資金", "HK$1,000,000"),
                ("再平衡", "每日（收市檢查）"),
                ("手續費", "0%（不計交易成本）"),
                ("交易觸發", "BOLL + 葛蘭碧訊號"),
                ("2025 回測頻率", "可改為每小時"),
            ],
        )

        st.divider()
        if st.session_state.get("assessment_done"):
            if st.button("📝 重新填寫風險問卷"):
                reset_assessment()
                st.rerun()

        st.caption("📌 示範流程：先提交問卷 → 看推薦組合 → 切到「投資記錄」看模擬持倉與交易明細。")

    return SidebarConfig(
        start=du.DEFAULT_START,
        end=du.DEFAULT_END,
        force_mock=force_mock,
        use_ml=use_ml,
        rebalance_freq="D",  # 2026-11-11 使用者鎖定：每日再平衡
        fee_rate=0.0,  # V2: 使用者要求，唔計手續費
        initial_capital=1_000_000.0,  # 2026-11-11 使用者鎖定：HK$1,000,000
    )


# ---------------------------------------------------------------------------
# 數據來源提示
# ---------------------------------------------------------------------------
def render_data_source_banner(data: du.MarketData) -> None:
    if data.is_simulated:
        st.warning(
            "⚠️ **目前顯示的是模擬數據（Simulated / Mock Data），不是真實市場價格。** "
            "所有圖表、權重與指標僅用於驗證程式邏輯，不能解讀為任何真實回報。"
        )
    elif data.source == "json":
        st.success("✅ 數據來源：`data/train_prices_2020_2024.json`"
                   "（由 `download_data.py` 用 yfinance 下載，2020-01-01 → 2024-12-31，"
                   "已調整股息與拆股）。")
    else:
        st.success("✅ 數據來源：yfinance 日線收盤價（auto_adjust=True，已調整股息與拆股）。")

    for message in data.messages:
        st.caption(f"• {message}")


# ---------------------------------------------------------------------------
# 1) 問卷
# ---------------------------------------------------------------------------
# 橫向 radio 用短標籤，避免 8 題長選項佔滿版面；完整選項文字仍保留在
# risk_profile.QUESTIONS（分數與驗收腳本都依賴它），這裡只做顯示層映射。
QUESTION_SHORT_LABELS: dict[str, str] = {
    "資本保障：旨在保障本金，爭取穩定但較低的回報": "資本保障",
    "收益：旨在收取定期收益（利息／股息），本金輕微波動可接受": "定期收益",
    "平衡增長：旨在平衡收益與增長，中等波動可接受": "平衡增長",
    "進取型增長：旨在透過投資以爭取最高總回報，投資可能包括槓桿及複雜／非傳統產品": "進取增長",
    "少於 1 年": "<1 年",
    "1 – 3 年": "1–3 年",
    "3 – 5 年": "3–5 年",
    "5 年以上": "5 年以上",
    "1 年或以下": "≤1 年",
    "3 年或以下": "≤3 年",
    "5 年或以下": "≤5 年",
    "10 年或以下": "≤10 年",
    "10% 或以下": "≤10%",
    "10% 至 20%": "10–20%",
    "20% 至 30%": "20–30%",
    "超過 30%": ">30%",
    "少於 3 個月": "<3 月",
    "3 至 <6 個月": "3–6 月",
    "6 至 <12 個月": "6–12 月",
    "12 個月或以上": "≥12 月",
    "完全沒有投資經驗": "無經驗",
    "少於 2 年，主要買過基金或定期存款": "<2 年",
    "2 – 5 年，自己選股或買賣 ETF": "2–5 年",
    "5 年以上，熟悉股票、ETF、債券等多種資產": "5 年以上經驗",
    "最多只能接受 5% 的下跌": "≤5%",
    "最多能接受 15% 的下跌": "≤15%",
    "最多能接受 30% 的下跌": "≤30%",
    "30% 以上的下跌也可以接受": ">30%",
    "立即全部賣出，避免繼續虧損": "全部賣出",
    "賣出一部分，降低風險": "部分賣出",
    "繼續持有，觀察一段時間": "繼續持有",
    "趁低加碼買入": "加碼買入",
}


def _question_short_options(question: rp.Question) -> list[str]:
    """把完整選項文字轉成橫向 radio 用的短標籤。"""
    return [QUESTION_SHORT_LABELS.get(label, label) for label, _ in question.options]


def _question_score_map(question: rp.Question) -> dict[str, int]:
    """短標籤 -> 分數（分數仍以 risk_profile.QUESTIONS 為唯一真實來源）。"""
    return {QUESTION_SHORT_LABELS.get(label, label): score for label, score in question.options}


def render_questionnaire() -> None:
    st.subheader("🧭 風險承受能力問卷")
    st.markdown(
        "請回答以下 8 題（投資目標、投資期限、最長投資年期、收入分配百分比、緊急備用資金、"
        "投資經驗、可接受最大回撤、短期下跌 15% 的反應）。"
        "系統會按總分把你分為 **保守 / 平穩 / 激進** 三檔，再據此選擇 Markowitz 的目標函數與單資產上限。"
    )
    st.caption("未提交問卷前，不會顯示任何推薦組合結果。")

    with st.form("risk_questionnaire"):
        # 兩題一行 + 橫向 radio + 問題卡片：把原本 8 條長垂直表單壓縮成 4 行。
        for row_start in range(0, len(rp.QUESTIONS), 2):
            columns = st.columns(2, gap="medium")
            row = range(row_start, min(row_start + 2, len(rp.QUESTIONS)))
            for column, question_index in zip(columns, row):
                question = rp.QUESTIONS[question_index]
                with column, st.container(border=True):
                    ui.question_label(question_index + 1, question.text)
                    st.radio(
                        f"Q{question_index + 1}",
                        options=_question_short_options(question),
                        index=None,
                        key=f"q_{question.key}",
                        horizontal=True,
                        label_visibility="collapsed",
                        help=question.help,
                    )

        submitted = st.form_submit_button("提交問卷並生成推薦組合", type="primary")

    # V2: 唔顯示分數 / 分數區間。分數只係內部用嚟分檔，唔想用家由分數
    # 反推邊個分數區間對應邊個風險等級。
    st.caption("分檔由系統內部決定，只會顯示結果風險等級，唔會顯示分數或分數區間。")

    if not submitted:
        return

    selections: dict[str, int | None] = {}
    for question in rp.QUESTIONS:
        selected = st.session_state.get(f"q_{question.key}")
        selections[question.key] = (
            None if selected is None else _question_score_map(question).get(selected)
        )

    unanswered = [
        index
        for index, question in enumerate(rp.QUESTIONS, start=1)
        if selections[question.key] is None
    ]
    if unanswered:
        st.error("請先回答所有題目再提交。未作答：" + "、".join(f"Q{index}" for index in unanswered))
        return

    score = rp.total_score({k: v for k, v in selections.items() if v is not None})
    profile = rp.classify(score)
    st.session_state["risk_score"] = score
    st.session_state["risk_profile_key"] = profile.key
    st.session_state["assessment_done"] = True
    st.rerun()


# ---------------------------------------------------------------------------
# 2) 推薦組合結果頁
# ---------------------------------------------------------------------------
def render_ml_section(
    predictions: ml.MLPredictions,
    history_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    profile: rp.RiskProfile,
) -> None:
    """ML 預測收益增強區塊：收益對比、RMSE、fallback、組合差異。"""
    st.markdown("#### 🤖 ML 預測收益增強（RandomForest）")
    st.caption(
        "特徵：lag returns 1/2/3/5/10/20、MA5/MA20 比率、20 日滾動波動、RSI14；"
        "target：未來 5 日收益（shift(-5)）；模型：RandomForestRegressor"
        f"(n_estimators={ml.N_ESTIMATORS}, max_depth={ml.MAX_DEPTH}, "
        f"random_state={ml.RANDOM_STATE})；按時間 80/20 切分訓練／測試（不 shuffle）；"
        f"年化換算：pred_5d × {du.TRADING_DAYS}/{predictions.horizon} = ×{ml.ANNUALISE_FACTOR:.0f}。"
    )

    if predictions.has_fallback:
        st.warning(
            f"⚠️ **Fallback**：以下 {len(predictions.fallback)} 隻股票樣本不足或訓練失敗，"
            "已回退到歷史年化平均收益（表格中 ML 年化預測 = 歷史值）："
            + "、".join(predictions.fallback)
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("測試集 RMSE（5 日收益尺度）", f"{predictions.mean_rmse:.2%}" if np.isfinite(predictions.mean_rmse) else "N/A")
    c2.metric("測試集平均 R²", f"{predictions.mean_r2:.3f}" if np.isfinite(predictions.mean_r2) else "N/A")
    c3.metric("使用 RF 的標的數", f"{len(predictions.used_ml)} / {len(predictions.detail)}")

    st.markdown("**ML 年化預期收益 vs 歷史年化收益**")
    table = ml.compare_with_history(predictions.annual_returns, history_returns)
    st.dataframe(
        table.style.format(
            {
                "歷史年化收益": "{:.2%}",
                "ML 年化預測": "{:.2%}",
                "差異（ML − 歷史）": "{:+.2%}",
            },
            na_rep="—",
        ).background_gradient(subset=["差異（ML − 歷史）"], cmap="RdYlGn"),
        height=390,
    )
    fig = pcharts.ml_vs_history_chart(history_returns, predictions.annual_returns)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "「差異」= ML 年化預測 − 歷史年化收益。5 日預測已截尾到 ±1.2%"
        "（年化 ±60%），原始預測見診斷表「ML 5 日預測（原始）」欄；"
        "把 5 日預測乘以 50 倍年化，會同時把模型的估計誤差放大 50 倍。"
    )

    with st.expander("🔬 每隻股票的預測診斷（5 日收益尺度）"):
        st.dataframe(
            predictions.detail.style.format(
                {
                    "ML 5 日預測": "{:.2%}",
                    "ML 年化預測": "{:.2%}",
                    "測試集 RMSE (5 日)": "{:.2%}",
                    "測試集 R²": "{:.3f}",
                },
                na_rep="—",
            ),
            height=400,
        )
        st.caption(
            "RMSE 的單位是「5 日收益」（例如 4.22% 代表平均預測誤差約 4.2 個百分點）；"
            "R² 接近 0 或為負，代表模型在測試集上不比「直接猜平均值」好——這是日線特徵預測"
            "短期收益的常見結果，也是本原型要誠實呈現的重點。"
        )

    with st.expander("📊 特徵重要性（所有股票的平均）"):
        importance = ml.feature_importance_table(predictions)
        st.dataframe(
            importance.style.format({"平均特徵重要性": "{:.3f}"}, na_rep="—"),
            hide_index=True,
        )
        st.caption("特徵重要性高只代表模型「用了它」，不代表它真的能預測未來收益。")

    st.markdown(f"**同一風險等級（{profile.name}）下：歷史收益版 vs ML 收益版**")
    comparison = ml.portfolio_comparison(
        history_returns,
        predictions.annual_returns,
        cov_matrix,
        profile.objective,
        profile.max_weight,
    )
    st.dataframe(
        comparison.style.format(
            {
                "預期年化收益": "{:.2%}",
                "年化波動": "{:.2%}",
                "Sharpe": "{:.2f}",
                "最大單一權重": "{:.1%}",
            }
        ),
        hide_index=True,
    )

    weights_comparison = ml.weights_comparison(
        history_returns,
        predictions.annual_returns,
        cov_matrix,
        profile.objective,
        profile.max_weight,
    )
    st.markdown("**權重差異**")
    st.dataframe(
        weights_comparison.style.format(
            {
                "歷史收益版權重": "{:.2%}",
                "ML 收益版權重": "{:.2%}",
                "差異（百分點）": "{:+.2f}",
            },
            na_rep="—",
        ),
        height=340,
    )

    st.warning(
        "⚠️ **ML 僅作課程原型**：日線技術特徵對 5 日收益的解釋力通常極低（測試集 R² 常接近 0 或為負），"
        "5 日預測 × 50 的年化近似會同時放大噪聲；同一模型在不同時間窗口可能給出方向相反的預測。"
        "ML 版組合的「預期收益」只是模型輸出，不代表能實現的回報，**不構成任何投資建議**。"
    )


def render_result(
    returns: pd.DataFrame,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    ml_predictions: ml.MLPredictions | None = None,
) -> None:
    # V2: 分數只係內部用，唔顯示。用家只會見到風險等級、目標函數同單資產上限。
    profile = rp.profile_from_key(st.session_state["risk_profile_key"])
    using_ml = ml_predictions is not None
    expected_returns = ml_predictions.annual_returns if using_ml else mean_returns

    st.subheader("🎯 你的風險等級與推薦組合")

    if using_ml:
        st.info(
            "🤖 目前使用 **ML 預測收益（RandomForest）** 作為 Markowitz 的 expected returns；"
            "協方差矩陣仍用歷史日收益率估計。取消側邊欄勾選即可切回歷史平均收益版本。"
        )

    col1, col2, col3 = st.columns([1, 2.5, 1])
    col1.metric("風險等級", profile.name.split("（")[0])
    col2.metric("目標函數", po.OBJECTIVE_LABELS.get(profile.objective, profile.objective))
    col3.metric("單資產上限", f"{profile.max_weight:.0%}")

    st.success(f"**{profile.name}｜{profile.headline}**")
    st.markdown(profile.strategy)
    st.caption(f"⚑ {profile.risk_note}")

    result = po.optimize_portfolio(
        expected_returns,
        cov_matrix,
        objective=profile.objective,
        max_weight=profile.max_weight,
        risk_free=du.RISK_FREE_RATE,
    )
    for note in result.notes:
        st.warning(note)

    performance = result.performance
    mdd = po.portfolio_max_drawdown(returns, result.weights)
    sharpe_text = f"{performance['sharpe']:.2f}" if np.isfinite(performance["sharpe"]) else "N/A"

    st.markdown("#### 組合指標")
    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("預期年化收益", f"{performance['annual_return']:.2%}")
        m2.metric("年化波動", f"{performance['annual_volatility']:.2%}")
        m3.metric("Sharpe", sharpe_text)
        m4.metric("樣本內最大回撤", f"{mdd:.2%}")
        st.caption(
            ("「預期年化收益」= 各資產 **ML 預測年化收益** × 推薦權重；" if using_ml
             else "「預期年化收益」= 各資產歷史年化平均收益 × 推薦權重；")
            + f"Sharpe = (預期收益 − 無風險利率 {du.RISK_FREE_RATE:.0%}) ÷ 年化波動；"
            "「樣本內最大回撤」= 以固定權重回溯同一段歷史價格的最大淨值跌幅，屬樣本內數字。"
        )

    st.divider()
    left, right = st.columns([1.15, 1.0])
    with left:
        with st.container(border=True):
            st.markdown("#### 推薦權重表")
            table = po.weights_table(result.weights, expected_returns, cov_matrix)
            st.dataframe(
                table.style.format({"權重": "{:.2%}", "年化預期收益": "{:.2%}", "年化波動": "{:.2%}"}),
                height=360,
            )
            st.caption(
                f"權重合計 = {result.weights.sum():.6f}（約束：和 = 1、不做空、單資產 ≤ "
                f"{result.effective_max_weight:.0%}）；表中只列出權重 > 0.01% 的標的。"
            )
    with right:
        with st.container(border=True):
            st.markdown("#### 權重分佈")
            fig = pcharts.weight_pie_chart(
                result.weights, title=f"Recommended weights — {profile.key} profile"
            )
            st.pyplot(fig)
            plt.close(fig)

    if using_ml:
        st.divider()
        render_ml_section(ml_predictions, mean_returns, cov_matrix, profile)

    st.divider()
    with st.container(border=True):
        st.markdown("#### 有效前沿（Efficient Frontier）")
        scatter = po.random_portfolios(
            expected_returns,
            cov_matrix,
            n_samples=4000,
            max_weight=result.effective_max_weight,
            risk_free=du.RISK_FREE_RATE,
        )
        envelope = po.efficient_frontier_envelope(scatter)
        markers = po.frontier_markers(
            expected_returns,
            cov_matrix,
            max_weight=result.effective_max_weight,
            recommended_objective=profile.objective,
            risk_free=du.RISK_FREE_RATE,
            recommended_result=result,
        )
        fig = pcharts.efficient_frontier_chart(
            scatter,
            markers,
            envelope,
            title=(
                "Efficient frontier approximation — "
                f"{len(scatter)} random portfolios, single-asset cap {result.effective_max_weight:.0%}"
            ),
        )
        st.pyplot(fig)
        plt.close(fig)
    st.caption(
        "散點 = 用 Dirichlet 抽樣生成的隨機權重組合（全部滿足權重和 = 1、不做空、單資產上限）；"
        "虛線 = 每個波動分箱中收益最高的組合連成的近似有效前沿；"
        "紅點 = 你的推薦組合，藍點／綠點分別是同一約束下的最小方差點與最大 Sharpe 點"
        "（若你的等級是平穩型，紅點會與綠點重合）。"
    )

    with st.expander("🔢 三個關鍵點的權重對照"):
        marker_rows = []
        for marker in markers:
            weights = marker["weight"]
            marker_rows.append(
                {
                    "組合": marker.get("label_zh", marker["label"]),
                    "年化預期收益": marker["annual_return"],
                    "年化波動": marker["annual_volatility"],
                    "Sharpe": marker["sharpe"],
                    "最大單一權重": float(weights.max()),
                    "持有檔數": int((weights > 1e-4).sum()),
                }
            )
        st.dataframe(
            pd.DataFrame(marker_rows).style.format(
                {
                    "年化預期收益": "{:.2%}",
                    "年化波動": "{:.2%}",
                    "Sharpe": "{:.3f}",
                    "最大單一權重": "{:.1%}",
                }
            ),
            hide_index=True,
        )

    st.divider()
    with st.container(border=True):
        st.markdown("#### 樣本內固定權重組合累計曲線")
        curves = po.comparison_curve_set(returns, result.weights)
        nav = po.cumulative_curve(returns, result.weights)
        fig = pcharts.cumulative_curve_chart(
            curves,
            title="In-sample cumulative value — recommended vs equal weight (start = 100)",
            note="Fixed weights over the whole sample; NOT a walk-forward backtest",
        )
        st.pyplot(fig)
        plt.close(fig)
        st.warning(BACKTEST_NOTE)

        fig = pcharts.drawdown_chart(nav)
        st.pyplot(fig)
        plt.close(fig)

        equal_weights = np.full(returns.shape[1], 1.0 / returns.shape[1])
        equal_mdd = po.portfolio_max_drawdown(returns, equal_weights)
        final_nav = float(nav.iloc[-1])
        equal_nav = float(curves["Equal weight 1/N"].iloc[-1])
        st.caption(
            f"回撤曲線的最低點即為「樣本內最大回撤」：{mdd:.2%}；同期等權重基準為 {equal_mdd:.2%}。"
            f" 期末淨值：推薦組合 {final_nav:.1f}（累計 {final_nav / 100 - 1:+.1%}）、"
            f"等權重基準 {equal_nav:.1f}（累計 {equal_nav / 100 - 1:+.1%}）；"
            f"樣本 {len(returns)} 個交易日（約 {len(returns) / du.TRADING_DAYS:.1f} 年）。"
        )

    with st.expander("🔍 優化細節與約束檢查"):
        checks = po.validate_weights(result.weights.to_numpy(dtype=float), profile.max_weight)
        st.write(
            {
                "objective": result.objective,
                "solver": "scipy.optimize.minimize / SLSQP",
                "success": result.success,
                "message": result.message,
                "最大單一權重": round(checks["max_weight_observed"], 6),
                "權重上限": round(checks["cap"], 6),
                "權重合計": round(checks["sum"], 10),
                "約束全部滿足": checks["all_ok"],
            }
        )
        st.caption(
            "求解器參數：SLSQP、maxiter=500、ftol=1e-12；起點為等權重；"
            "求解後再做一次投影，確保權重回落到 {w ≥ 0, Σw = 1, w ≤ 上限} 的可行域內。"
        )

    st.info(
        "💡 想比較不同風險等級？按側邊欄的「重新填寫風險問卷」，用不同答案再提交一次，"
        "即可看到 min_variance / max_sharpe / max_return 三種目標下的權重差異。"
    )


# ---------------------------------------------------------------------------
# 3) 投資記錄：模擬持倉與交易明細
# ---------------------------------------------------------------------------
def _trade_row_background(row):
    """交易記錄表行底色：BUY 綠底、SELL 紅底（用家 2026-11-12 要求）。
    用喺 st.dataframe 嘅 Styler.apply（axis=1），row 係改咗中文表頭之後嘅行，
    「方向」欄係 BUY／SELL。淺底色 + 深色字，淺色 Streamlit 主題都睇得清楚。"""
    side = str(row.get("方向", "")).upper()
    if side == "BUY":
        return ["background-color: #c8e6c9; color: #1b5e20"] * len(row)
    if side == "SELL":
        return ["background-color: #ffcdd2; color: #7f0000"] * len(row)
    return [""] * len(row)


def render_2025_backtest(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    ml_predictions: ml.MLPredictions | None,
    config: SidebarConfig,
) -> None:
    """2025 年樣本外回測 tab：回測區間固定 2025-01-01 → 2025-12-31。

    點解要獨立一個 tab：舊版「投資記錄」tab 嘅回測只係用訓練期價格
    (2020-01-01 → 2024-12-31，實際 2021-07-07 → 2024-12-31) 跑，
    所以喺嗰度將交易記錄篩選日期改做 2025 年，一定係「沒有符合篩選條件
    的交易記錄」—— 唔係篩選壞咗，係嗰個回測入面根本冇 2025 年嘅交易。
    呢個 tab 先至係真正跑 2025 年：權重由訓練期計出，成個 2025 年都唔變，
    再平衡頻率可以揀每日（每個交易日收市）或者每小時（每個小時 bar 都檢查一次）；
    買賣由 BOLL + 葛蘭碧八大法則訊號觸發（BUY / ADD 買到目標權重，SELL 清倉，
    HOLD 唔郁），半手規則已經刪除。2025 年價格只用嚟成交、計市值同決定買賣股數，
    唔會用嚟重新計權重。
    """
    st.subheader("📅 2025 年樣本外回測")
    st.caption(
        "回測區間已鎖定 **2025-01-01 → 2025-12-31**，**用小時數據** "
        "（每交易日約 7 個小時 bar）。"
        "權重由訓練期日線 (2020-01-01 → 2024-12-31) 計出，成個 2025 年都唔變；"
        "買賣由 **BOLL 布林線 + 葛蘭碧八大法則** 訊號觸發（已加量能確認與市場狀態路由）："
        "STRONG_BUY 買到目標權重 × 1.15、BUY／ADD 買到目標權重、SELL **減碼 50%**、HOLD 唔郁。"
        "**訊號會滯後一日執行**（t 日收市計出、t+1 日先落單），避免用當日收市價喺日內偷跑；"
        "同一隻股票同一個交易日只執行一次動作。"
        "訊號本身就係觸發條件，半手規則已經刪除；"
        "2025 年數據絕對唔用嚟訓練，亦唔會用嚟重新計權重。"
        "小時線已用日線調整價校正股息，否則回報會低估約 6 個百分點。"
        "假設全部資金買股票（唔主動揸現金）。"
    )
    freq_label = st.radio(
        "再平衡頻率",
        ["每日", "每小時"],
        index=0,
        horizontal=True,
        key="bt2025_freq",
        help="每日：每個交易日收市 (15:30) 檢查一次訊號。每小時：每個小時 bar 都檢查一次，"
        "但同一隻股票同一個交易日只會執行一次動作（訊號係日線級，唔會重複減碼）。",
    )
    freq = "H" if freq_label == "每小時" else "D"
    if freq == "H":
        st.caption("每小時再平衡：每個小時 bar 都檢查一次訊號，有買賣訊號先落單，唔係每小時都一定有交易。")
    else:
        st.caption("每日再平衡：每個交易日收市 (15:30) 檢查一次訊號，有買賣訊號先落單。")
    if not st.session_state.get("assessment_done"):
        st.info("📋 請先在「🎯 風險問卷與推薦組合」提交風險問卷，系統會用你的風險等級跑 2025 年回測。")
        return

    profile = rp.profile_from_key(st.session_state["risk_profile_key"])
    using_ml = ml_predictions is not None
    expected_returns = ml_predictions.annual_returns if using_ml else mean_returns
    result_opt = po.optimize_portfolio(
        expected_returns, cov_matrix, objective=profile.objective,
        max_weight=profile.max_weight, risk_free=du.RISK_FREE_RATE,
    )
    try:
        # V2: 2025 年回測用小時線 (data/test_prices_2025_hourly.json，1,710 個小時 bar)，
        # 訓練繼續用日線。小時線係 yfinance 1h raw 價，用日線調整價逐日校正股息（見 data_utils）。
        test_data = du.load_test_hourly_prices(force_mock=config.force_mock)
        test_prices = test_data.prices
    except Exception as exc:  # noqa: BLE001
        st.error(f"讀取 2025 年小時數據失敗：{exc}。請先跑 `python download_data.py`。")
        return
    if test_prices.empty:
        st.error("2025 年價格數據為空，請先跑 `python download_data.py`。")
        return
    st.caption(f"小時數據：{len(test_prices)} 個小時 bar，{test_data.start} → {test_data.end}。")

    # 買賣訊號（BOLL + 葛蘭碧）：用成段歷史計指標，切返 2025 年嗰段；半手規則已經刪除。
    trade_actions = _cached_trade_actions_2025(config.force_mock)
    result = _cached_2025_backtest(
        result_opt.weights, test_prices,
        initial_capital=config.initial_capital, fee_rate=config.fee_rate,
        rebalance_freq=freq,
        trade_actions=trade_actions,
    )
    metrics = result.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("期初資金", f"{metrics['initial_capital']:,.0f} HKD")
    c2.metric("期末總市值", f"{metrics['final_value']:,.0f} HKD")
    c3.metric("2025 累計收益", f"{metrics['total_return']:+.2%}")
    c4.metric("最大回撤", f"{metrics['max_drawdown']:.2%}")
    c5, c6 = st.columns(2)
    c5.metric("回測 Sharpe (rf=3%)", f"{metrics['sharpe']:.2f}" if metrics.get("sharpe") == metrics.get("sharpe") else "N/A")
    c6.metric("回測年化波動", f"{metrics['annualized_volatility']:.2%}" if metrics.get("annualized_volatility") == metrics.get("annualized_volatility") else "N/A")
    st.caption(
        f"回測區間 {metrics['start_date']} → {metrics['end_date']}（{metrics['trading_days']} 個交易日），"
        f"{metrics['rebalance_count']} 次再平衡，交易 {metrics['trade_count']} 筆"
        f"（買 {metrics['buy_count']} / 賣 {metrics['sell_count']}），手續費 {metrics['total_fees']:,.2f} HKD。"
        "數字係整手再平衡版本：買賣以手為單位 (例如 1 手匯豐約 HK$47,000，佔組合約 47%)，所以實際權重同目標權重嘅偏差可以係幾個百分點，同 `backtest_2025.py` 嘅分數權重版會有明顯差異。"
    )

    ui.section("每日組合累計回報 vs 恆生指數（2025 年）", "樣本外區間")
    try:
        hsi = du.load_hsi_prices()
        fig = pcharts.portfolio_vs_hsi_chart(result.daily_portfolio, hsi)
        st.pyplot(fig)
        plt.close(fig)
        port_ret = metrics["total_return"]
        hsi_ret = float(hsi.iloc[-1] / hsi.iloc[0] - 1.0)
        diff_pp = (port_ret - hsi_ret) * 100
        if diff_pp >= 0:
            verdict = f"2025 年全年：組合 {port_ret:+.2%}，恆指 {hsi_ret:+.2%}，**組合跑贏恆指 {diff_pp:.1f} 個百分點**。"
        else:
            verdict = f"2025 年全年：組合 {port_ret:+.2%}，恆指 {hsi_ret:+.2%}，**恆指跑贏組合 {abs(diff_pp):.1f} 個百分點**。"
        st.caption(
            verdict + "兩條線都由 2025 年 1 月 2 日 0% 起計。Y 軸唔係死板噉由 0% 開始，"
            "因為 2025 年 4 月組合同恆指都跌穿過 0%，鎖死 0% 會將嗰段跌幅裁走。恆指數據嚟自 yfinance ^HSI"
            "（2025-01-02 收 19,623.32 → 2025-12-31 收 25,630.54），已存喺 data/hsi_2025.json。"
        )

        # --- 動畫版組合 vs 恆指：撳 ▶ 播放，逐日畫出全年走勢；拖 Streamlit 日期 slider 可以跳去任何一日 ---
        st.markdown("#### 🎬 每日組合累計回報 vs 恆生指數（2025 年動畫）")
        # 每日收市日期（交易日先有，唔係日曆日）；slider 預設第一日（2025-01-02），圖一開只係起點，
        # 撳 ▶ 先會由頭播到尾——預設最後一日嗰陣，圖已經喺尾格，撳 ▶（由而家嗰格繼續）會即刻完，睇落似播唔到
        anim_dates = pd.to_datetime(
            result.daily_portfolio.groupby(result.daily_portfolio.index.date).last().index
        )
        sel_date = st.select_slider(
            "📅 日期（拖去任何一日，圖會畫到嗰日為止）",
            options=[d.date() for d in anim_dates],
            value=anim_dates[0].date(),
            format_func=lambda d: d.strftime("%Y-%m-%d"),
            key="vs_hsi_anim_date",
        )
        initial_idx = int(anim_dates.get_indexer([pd.to_datetime(sel_date)])[0])
        anim_fig = pcharts.portfolio_vs_hsi_animated(
            result.daily_portfolio, hsi, initial_index=initial_idx
        )
        st.plotly_chart(anim_fig, width="stretch")
        st.caption(
            "圖一開只係 2025 年 1 月 2 日（起點），撳右上角 **▶ 播放** 就會由頭播到 2025 年 12 月 31 日，"
            "逐日畫出組合同恆指嘅累計回報，全年播完約 10 秒。撳 **⏸ 暫停** 停低之後再撳 ▶ 會由暫停嗰日繼續，"
            "唔會跳返去頭；想由頭播就撳 **↺ 由頭播**。播完之後撳 ▶ 唔會郁（已經喺尾格），要撳 ↺ 由頭播先會重播。"
            "拖上面條日期 slider 可以跳去任何一日睇嗰日嘅走勢，標題會顯示嗰日嘅組合／恆指回報。X 軸（全年）同 Y 軸固定，"
            "播嗰陣條線唔會跳。想一次過睇全年走勢，請睇上面嗰張靜態圖。"
        )
    except Exception as exc:  # noqa: BLE001 - 恆指攞唔到就退返舊嘅 HKD 圖
        st.warning(f"恆指數據載入失敗（{type(exc).__name__}: {exc}），暫時只顯示組合市值。")
        fig = pcharts.portfolio_value_chart(result.daily_portfolio)
        st.pyplot(fig)
        plt.close(fig)

    # --- 2025 年交易記錄：篩選日期預設就係 2025 年，呢度一定有交易睇 ---
    ui.section("交易記錄（2025 年）", "可按日期 / 資產 / 方向篩選")
    trades = result.trade_records.copy()
    # 手續費欄唔要（2026-11-12 用家要求）：而家手續費係 $0，成欄都係 0.00，冇資訊。
    # 喺呢度 drop 埋，交易記錄表同 CSV 下載都唔會有呢欄。
    trades = trades.drop(columns=["fee"], errors="ignore")
    # 買賣原因（2026-11-12 新增）：每單交易對返嗰日（已滯後）嘅訊號原因，
    # 顯示喺交易記錄表「觸發訊號」欄（用家決定唔使撳 B／S，表入面列出原因就夠）。
    # 注意：result.trade_records 係快取咗嘅物件，上面已經 .copy()，唔可以直接改佢。
    if not trades.empty:
        _trade_reasons_2025 = _cached_trade_reasons_2025(config.force_mock)
        _detail = []
        for _d, _t in zip(trades["date"], trades["ticker"]):
            _day = pd.Timestamp(_d).normalize()
            _detail.append(
                str(_trade_reasons_2025.loc[_day, _t])
                if _day in _trade_reasons_2025.index and _t in _trade_reasons_2025.columns
                else ""
            )
        trades["detail"] = _detail
    if trades.empty:
        st.info("2025 年回測期間沒有產生任何交易。")
    else:
        freq_text = {"D": "每個交易日收市（15:30）", "H": "每個小時 bar（10:30／11:30／12:00／14:00／15:00／16:00）",
                     "M": "每月最後一個交易日", "Q": "每季最後一個交易日"}.get(freq, "每個再平衡日")
        st.caption(
            f"{freq_text}將持倉拉返去訓練期權重。下面可以按日期、資產、方向篩選，預設就係成個 2025 年。"
            "留意：買賣由 BOLL + 葛蘭碧訊號觸發，冇訊號嗰日唔會有交易記錄，唔係每個再平衡日都有交易。"
        )
        start_default = pd.to_datetime(metrics["start_date"]).date()
        end_default = pd.to_datetime(metrics["end_date"]).date()
        f1, f2, f3, f4 = st.columns([1.0, 1.0, 1.5, 1.0])
        with f1:
            start_filter = st.date_input("開始日期", value=start_default, key="trade2025_start_filter")
        with f2:
            end_filter = st.date_input("結束日期", value=end_default, key="trade2025_end_filter")
        with f3:
            ticker_filter = st.multiselect(
                "資產", options=list(test_prices.columns), default=[],
                key="trade2025_ticker_filter",
                format_func=lambda x: f"{x} {du.ASSET_UNIVERSE.get(x, '')}".strip(),
                placeholder="全部資產",
            )
        with f4:
            side_filter = st.multiselect(
                "方向", options=["BUY", "SELL"], default=[],
                key="trade2025_side_filter", placeholder="全部方向",
            )
        filtered = bt.filter_trades(
            trades, start=start_filter.isoformat(), end=end_filter.isoformat(),
            tickers=ticker_filter or None, sides=side_filter or None,
        )
        if filtered.empty:
            st.info("沒有符合篩選條件的交易記錄。")
        else:
            st.dataframe(
                filtered.rename(columns=bt.trade_display_columns())
                .style.format(
                    {"價格": "{:,.2f}", "股數": "{:,.0f}", "成交金額": "{:,.2f}"}
                )
                .apply(_trade_row_background, axis=1),
                hide_index=True,
            )
        st.download_button(
            "⬇️ 2025 年交易記錄 CSV（trade_records_2025.csv）",
            data=trades.to_csv(index=False).encode("utf-8-sig"),
            file_name="trade_records_2025.csv",
            mime="text/csv",
        )

    # --- K 線圖 + 買賣點（只顯示 2025-01-01 → 2025-12-31）---
    st.subheader("📈 K 線圖 + 買賣點（2025 年）")
    st.caption(
        "富途式互動 K 線，只顯示 **2025-01-01 → 2025-12-31**。升 = 紅色，跌 = 綠色；"
        "買入嗰支蠟燭下面有綠色 **B**，賣出嗰支蠟燭上面有紅色 **S**，滑鼠移到 B／S 會顯示嗰單交易嘅股數同成交價。"
        "買賣原因可以喺上面「交易記錄」表嘅「觸發訊號」欄睇到，例如「上穿 MA250」。"
        "均線、MACD、BOLL 可以喺下面逐條勾嚟睇。週期有**小時K**／日K／周K／月K／季K／年K（小時K 每日 6 支，2025 年先有；預設係日K）。"
    )
    # 股票下拉按代碼升序排列（0005 → 6055），唔再將有交易嘅股票放前面（2026-11-12 用家要求）。
    # 只列出 2025 年有交易嘅股票（冇買賣過嘅唔列出嚟；如果一單交易都冇，就列出全部）。
    _traded = set(trades["ticker"]) if not trades.empty else set()
    k_options = sorted(t for t in test_prices.columns if t in _traded) or sorted(test_prices.columns)
    kc1, kc2 = st.columns([1, 1])
    with kc1:
        k25_ticker = st.selectbox(
            "股票",
            options=k_options,
            index=0,
            format_func=lambda c: f"{c} {du.ASSET_UNIVERSE.get(c, '')}",
            key="kline2025_ticker",
        )
    with kc2:
        k25_freq = st.radio(
            "週期", options=["小時K", "日K", "周K", "月K", "季K", "年K"], index=1, horizontal=True, key="kline2025_freq",
        )
    k25_mas = st.multiselect(
        "均線（勾邊條睇邊條）",
        options=["MA5", "MA10", "MA20", "MA30", "MA60", "MA120", "MA250"],
        default=["MA5", "MA10", "MA20"],
        key="kline2025_ma",
    )
    kb1, kb2 = st.columns(2)
    with kb1:
        k25_boll = st.checkbox("BOLL (20, 2σ)", value=False, key="kline2025_boll")
    with kb2:
        k25_macd = st.checkbox("MACD (12, 26, 9)", value=False, key="kline2025_macd")
    try:
        if k25_freq == "小時K":
            ohlc25_res = _load_ohlc_hourly(k25_ticker, config.force_mock)
        else:
            ohlc25 = _load_ohlc(k25_ticker, config.force_mock)
            ohlc25_res = du.resample_ohlc(ohlc25, {"日K": "D", "周K": "W", "月K": "ME", "季K": "QE", "年K": "YE"}[k25_freq])
        st.plotly_chart(
            eda.kline_figure(
                ohlc25_res, k25_ticker, freq_label=k25_freq,
                name=du.ASSET_UNIVERSE.get(k25_ticker, ""),
                mas=tuple(k25_mas), show_boll=k25_boll, show_macd=k25_macd,
                trades=trades, display_from="2025-01-01", display_to="2025-12-31",
            ),
            width="stretch",
        )
        disp25 = ohlc25_res[(ohlc25_res.index >= "2025-01-01") & (ohlc25_res.index < "2026-01-01")]
        n_candles = len(disp25)
        n_bs = int((trades["ticker"] == k25_ticker).sum()) if not trades.empty else 0
        if k25_freq == "小時K":
            st.caption(
                f"{k25_freq}共 {n_candles} 支蠟燭（2025-01-02 10:30 → 2025-12-31 12:00），{k25_ticker} 喺 2025 年有 {n_bs} 單交易。"
                "每隻股票每日 6 支（10:30／11:30／12:00／14:00／15:00／16:00），最後一支係收市價；"
                "均線／BOLL／MACD 用 2025 年小時線計（MA250 要 250 支小時線，約 42 個交易日先出得到）。"
                "B／S 標記喺真正成交嗰支蠟燭（每小時再平衡多數係朝早第一支，每日再平衡係收市嗰支），唔係一律放喺收市嗰支。"
            )
        else:
            st.caption(
                f"{k25_freq}共 {n_candles} 支蠟燭（2025-01-01 → 2025-12-31），{k25_ticker} 喺 2025 年有 {n_bs} 單交易。"
                "均線／BOLL／MACD 用 2020 年起嘅成段歷史計，日K 嘅 MA250 都出得到；圖本身只顯示 2025 年。"
                "月K／年K 嘅長均線要多過現有數據先出得到（例如月K MA250 要 250 個月），出唔到唔係壞咗。"
            )
        # --- K 線圖動畫 + 買賣點（同上面同一隻股票、同一個週期）---
        st.markdown("#### 🎬 K 線圖動畫 + 買賣點（2025 年）")
        anim_frame_dates = eda.kline_frame_dates(ohlc25_res, display_from="2025-01-01", display_to="2025-12-31")
        if len(anim_frame_dates) == 1:
            st.caption("年K 只有一支蠟燭，動畫唔使播；撳 ▶ 都只會顯示呢一支。")
        sel_anim_date = st.select_slider(
            "📅 日期（拖去任何一日，K 線會畫到嗰日為止，B／S 標記會喺交易嗰日出現）",
            options=anim_frame_dates,
            value=anim_frame_dates[0],
            format_func=lambda d: d.strftime("%Y-%m-%d"),
            key=f"kline2025_anim_date_{k25_ticker}_{k25_freq}",
        )
        anim_initial = anim_frame_dates.index(sel_anim_date)
        st.plotly_chart(
            eda.kline_animated(
                ohlc25_res, k25_ticker, freq_label=k25_freq,
                name=du.ASSET_UNIVERSE.get(k25_ticker, ""),
                trades=trades, display_from="2025-01-01", display_to="2025-12-31",
                initial_index=anim_initial,
            ),
            width="stretch",
        )
        st.caption(
            "圖一開只係 2025 年 1 月 2 日（起點），撳右上角 **▶ 播放** 就會由頭播到尾，蠟燭逐格畫出，"
            "B（買入）／S（賣出）標記會喺交易嗰格出現；撳 **⏸ 暫停** 停低之後再撳 ▶ 會由暫停嗰日繼續，唔會跳返去頭；"
            "想由頭播就撳 **↺ 由頭播**。播完之後撳 ▶ 唔會郁（已經喺尾格），要撳 ↺ 由頭播先會重播。"
            "拖上面條日期 slider 可以跳去任何一日睇嗰日嘅 K 線同買賣點。"
            "小時K 動畫以週為步進（每日一格檔案太大，播起嚟會好慢），每格一次過出嗰星期 6 支×5 日嘅小時蠟燭。"
            "均線／BOLL／MACD／成交量請睇上面嗰張靜態圖。"
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"讀取 {k25_ticker} 嘅 K 線數據失敗：{exc}。請檢查網絡後重試。")

    # --- 買賣熱力圖（2025 年）：邊隻股票、邊日買／賣，一眼睇晒 ---
    st.subheader("🗓️ 買賣熱力圖（2025 年）")
    st.caption(
        "每行一隻股票（淨係列出 2025 年有交易嘅股票，按代碼升序），每格一日"
        "（2025-01-01 → 2025-12-31，淨係交易日）。綠色 = 買入，紅色 = 賣出，深灰 = 嗰日冇交易。"
        "滑鼠移到邊格就會顯示嗰單交易嘅股數、成交價同原因（觸發訊號）。"
    )
    if trades.empty:
        st.info("2025 年回測期間沒有產生任何交易。")
    else:
        # 注意：test_prices 係小時線（1,710 bar），index 有重複日期；heatmap 只要 246 個交易日。
        heat_fig = eda.trade_heatmap_figure(
            trades, pd.to_datetime(test_prices.index).normalize().unique(), names=du.ASSET_UNIVERSE,
        )
        st.plotly_chart(heat_fig, width="stretch")


def render_investment_records(prices: pd.DataFrame, profile: rp.RiskProfile, config: SidebarConfig) -> None:
    """滾動再平衡回測的持倉、交易明細與每日市值。"""
    st.subheader("📋 模擬持倉與交易明細")
    st.caption(
        "⚠️ 呢個 tab 嘅回測只覆蓋訓練期（2020-01-01 → 2024-12-31，實際由 2021-07-07 開始），"
        "所以喺下面將交易記錄篩選到 2025 年會顯示「沒有符合篩選條件的交易記錄」—— 唔係壞咗，"
        "係呢個回測入面根本冇 2025 年交易。想睇 2025 年回測，請去「📅 2025 年樣本外回測」tab。"
    )
    st.caption(
        f"以 {config.initial_capital:,.0f} HKD 起始資金、**{bt.FREQ_LABELS[config.rebalance_freq]}再平衡**、"
        f"單邊交易成本 **{config.fee_rate:.2%}** 模擬你的風險等級（{profile.name}）組合。"
        "每個再平衡日只用「當日及之前」的價格重新估計 μ 與 Σ 並優化權重，成交價為當日 Close。"
    )

    try:
        result = load_backtest(
            prices,
            profile.key,
            config.rebalance_freq,
            config.fee_rate,
            config.initial_capital,
        )
    except ValueError as exc:
        st.error(f"無法執行回測：{exc}")
        return

    if result.is_empty:
        st.warning("回測結果為空，請調整日期區間或再平衡設定。")
        return

    metrics = result.metrics

    # --- 匯總指標 ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("期初資金", f"{metrics['initial_capital']:,.0f} HKD")
    c2.metric("期末總市值", f"{metrics['final_value']:,.0f} HKD")
    c3.metric("累計收益", f"{metrics['total_return']:+.2%}")
    c4.metric("年化收益（幾何）", f"{metrics['annualized_return']:+.2%}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("最大回撤", f"{metrics['max_drawdown']:.2%}")
    c6.metric("交易次數", f"{metrics['trade_count']}（買 {metrics['buy_count']} / 賣 {metrics['sell_count']}）")
    c7.metric("累計手續費", f"{metrics['total_fees']:,.2f} HKD")
    c8.metric("累計換手率（單邊）", f"{metrics['turnover_ratio']:.2%}")

    # IMPROVED: 回測摘要加風險調整後指標 (原版只有收益 / 回撤)。
    _sh = metrics.get("sharpe")
    _vo = metrics.get("annualized_volatility")
    c9, c10 = st.columns(2)
    c9.metric(
        "回測 Sharpe (rf=3%)",
        f"{_sh:.2f}" if _sh is not None and _sh == _sh else "N/A",
    )
    c10.metric(
        "回測年化波動",
        f"{_vo:.2%}" if _vo is not None and _vo == _vo else "N/A",
    )

    st.caption(
        f"回測區間 {metrics['start_date']} → {metrics['end_date']}（{metrics['trading_days']} 個交易日），"
        f"共 {metrics['rebalance_count']} 次再平衡。"
        f"手續費佔期初資金 {metrics['fee_drag']:.2%}；"
        f"累計換手率 = 買賣成交金額合計 ÷ 2 ÷ 平均組合市值。"
    )
    if metrics.get("warmup_days", 0) > 0:
        st.caption(
            f"⏳ 前 {metrics['warmup_days']} 個交易日為暖機期（累積 {bt.BacktestConfig().min_history} "
            "個交易日歷史後才首次建倉），期間組合為 100% 現金。"
        )
    if metrics.get("solver_failures", 0) > 0:
        st.caption(
            f"ℹ️ 有 {metrics['solver_failures']} 次再平衡的 SLSQP 未完全收斂，"
            "已用可行性投影後的權重下單（權重仍滿足和 = 1、不做空、單資產上限）。"
        )

    # --- 最新持倉 ---
    st.markdown(f"#### 最新持倉（{metrics['end_date']}）")
    holdings = result.holdings
    if holdings.empty:
        st.info("回測結束時沒有持倉。")
    else:
        holdings_view = holdings.rename(
            columns={
                "ticker": "代碼",
                "name": "名稱",
                "shares": "股數",
                "price": "價格 (HKD)",
                "market_value": "持倉市值 (HKD)",
                "weight": "權重",
            }
        )
        st.dataframe(
            holdings_view.style.format(
                {
                    "股數": "{:,.0f}",
                    "價格 (HKD)": "{:,.2f}",
                    "持倉市值 (HKD)": "{:,.0f}",
                    "權重": "{:.2%}",
                }
            ),
            hide_index=True,
            height=min(240, 40 + 36 * len(holdings_view)),
        )
        cash_weight = metrics["final_cash"] / metrics["final_value"] if metrics["final_value"] else 0.0
        st.caption(
            f"現金 {metrics['final_cash']:,.2f} HKD（佔 {cash_weight:.2%}）；"
            f"持倉市值合計 {metrics['final_holdings_value']:,.0f} HKD。"
            "持股為整手（唔可以買碎股），因此實際權重與目標權重嘅偏差可以係幾個百分點（例如 1 手匯豐約佔 HK$100,000 組合 47%）；手續費為 0。"
        )

    # --- 每日組合市值 ---
    with st.container(border=True):
        st.markdown("#### 每日組合市值")
        fig = pcharts.portfolio_value_chart(result.daily_portfolio)
        st.pyplot(fig)
        plt.close(fig)

    with st.container(border=True):
        st.markdown("#### 資產配置變化（每日權重）")
        fig = pcharts.allocation_area_chart(result.daily_portfolio)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("權重在相鄰兩次再平衡之間會隨價格漂移，再平衡日會被拉回目標權重——鋸齒狀就是再平衡的痕跡。")

    # --- 交易記錄 ---
    ui.section("交易記錄", "可按日期 / 資產 / 方向篩選")
    trades = result.trade_records
    if trades.empty:
        st.info("回測期間沒有產生任何交易。")
    else:
        start_default = pd.to_datetime(metrics["start_date"]).date()
        end_default = pd.to_datetime(metrics["end_date"]).date()
        f1, f2, f3, f4 = st.columns([1.0, 1.0, 1.5, 1.0])
        with f1:
            start_filter = st.date_input("開始日期", value=start_default, key="trade_start_filter")
        with f2:
            end_filter = st.date_input("結束日期", value=end_default, key="trade_end_filter")
        with f3:
            ticker_filter = st.multiselect(
                "資產",
                options=list(prices.columns),
                default=[],
                key="trade_ticker_filter",
                format_func=lambda t: f"{t} {du.ASSET_UNIVERSE.get(t, '')}".strip(),
                placeholder="全部資產",
            )
        with f4:
            side_filter = st.multiselect(
                "方向",
                options=["BUY", "SELL"],
                default=[],
                key="trade_side_filter",
                placeholder="全部方向",
            )

        filtered = bt.filter_trades(
            trades,
            start=start_filter.isoformat(),
            end=end_filter.isoformat(),
            tickers=ticker_filter or None,
            sides=side_filter or None,
        )

        if filtered.empty:
            st.info("沒有符合篩選條件的交易記錄。")
        else:
            display = filtered.rename(columns=bt.trade_display_columns())
            display["日期"] = pd.to_datetime(display["日期"]).dt.strftime("%Y-%m-%d")
            st.dataframe(
                display.style.format(
                    {"價格": "{:,.3f}", "股數": "{:,.0f}", "成交金額": "{:,.2f}", "手續費": "{:,.2f}"}
                ),
                hide_index=True,
                height=420,
            )
            subtotal = float(filtered["amount"].sum())
            sub_fee = float(filtered["fee"].sum())
            st.caption(
                f"符合條件 {len(filtered)} 筆（全部 {len(trades)} 筆）；"
                f"成交金額合計 {subtotal:,.2f} HKD、手續費 {sub_fee:,.2f} HKD。"
                "表格按日期由新到舊排列。"
            )

        # --- 下載 ---
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button(
                "⬇️ 交易記錄 CSV（trade_records.csv）",
                data=trades.to_csv(index=False).encode("utf-8-sig"),
                file_name="trade_records.csv",
                mime="text/csv",
            )
        with d2:
            st.download_button(
                "⬇️ 每日組合市值 CSV（daily_portfolio.csv）",
                data=result.daily_portfolio.to_csv(index_label="date").encode("utf-8-sig"),
                file_name="daily_portfolio.csv",
                mime="text/csv",
            )
        with d3:
            st.download_button(
                "⬇️ 每日持倉明細 CSV（daily_holdings.csv）",
                data=result.daily_holdings.to_csv(index=False).encode("utf-8-sig"),
                file_name="daily_holdings.csv",
                mime="text/csv",
            )

    with st.expander("📊 每日組合市值明細（前 20 行）"):
        preview_columns = ["cash", "holdings_value", "total_value"] + [
            column for column in result.daily_portfolio.columns if column.endswith("_weight")
        ]
        st.dataframe(
            result.daily_portfolio[preview_columns].head(20).style.format(
                {
                    "cash": "{:,.2f}",
                    "holdings_value": "{:,.0f}",
                    "total_value": "{:,.0f}",
                    **{column: "{:.2%}" for column in preview_columns if column.endswith("_weight")},
                }
            ),
            height=320,
        )
        st.caption("完整數據請用上面的「每日組合市值 CSV」下載（欄位：date + cash + 各資產市值 + 各資產權重）。")

    with st.expander("🔁 再平衡紀錄（每次的目標權重與換手）"):
        st.dataframe(
            result.rebalance_log.style.format(
                {
                    "portfolio_value_before": "{:,.0f}",
                    "traded_amount": "{:,.0f}",
                    "fee": "{:,.2f}",
                    "turnover": "{:.2%}",
                    "cash_after": "{:,.2f}",
                    "max_weight": "{:.0%}",
                }
            ),
            hide_index=True,
            height=360,
        )

    st.warning(
        "⚠️ **這是簡化的模擬持倉**：以收盤價全額成交、無滑價、無最低佣金與印花稅，"
        "整手交易會令權重偏離目標（例如 1 手匯豐約 HK$47,000，佔 HK$100,000 組合約 47%）。數字僅用於課程示範，不代表真實交易結果，也不構成投資建議。"
    )


# ---------------------------------------------------------------------------
# 4) 數據與 EDA（階段 1 成果，保留在同一個 dashboard 內）
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_ohlc(ticker: str, force_mock: bool) -> pd.DataFrame:
    """讀本地日K OHLC 快取（data/ohlc_<ticker>.json），冇檔先至由富途下載並存檔；有 cache，唔會每次撳都重新下載。"""
    return du.load_ohlc_cached(ticker, start=du.TRAIN_START, end=du.TEST_END, force_mock=force_mock)


@st.cache_data(show_spinner=False)
def _load_ohlc_hourly(ticker: str, force_mock: bool) -> pd.DataFrame:
    """讀本地小時線 OHLC 快取（data/ohlc_hourly_<ticker>.json），冇檔先至由富途下載並存檔；有 cache，唔會每次撳都重新下載。"""
    return du.load_ohlc_hourly_cached(ticker, start=du.TEST_START, end=du.TEST_END, force_mock=force_mock)


def render_eda(prices: pd.DataFrame, data: du.MarketData) -> None:
    returns = du.daily_returns(prices)
    ann_return = du.annualized_mean_returns(returns)
    ann_vol = du.annualized_volatility(returns)
    ann_cov = du.annualized_covariance(returns)
    overview = du.dataset_overview(prices)

    col1, col2, col3 = st.columns(3)
    col1.metric("樣本交易日", f"{overview['n_days']:,}")
    col2.metric("納入資產數目", f"{overview['n_assets']}")
    col3.metric("對齊後樣本區間", f"{overview['start']} → {overview['end']}")

    with st.expander("📄 查看清洗後的價格數據（最近 10 個交易日）", expanded=False):
        st.dataframe(prices.tail(10).round(3), height=320)
        st.caption(
            "清洗流程：只保留資產池標的 → 轉數值並清除 inf 與非正價格 → 剔除全空標的 → "
            "日期去重並升序 → 前向填充（處理停牌／單日缺漏） → 刪除仍有缺失的行 → "
            "按固定順序排列欄位。"
        )
        st.download_button(
            "⬇️ 下載清洗後價格 CSV",
            data=prices.to_csv(index=True).encode("utf-8-sig"),
            file_name=f"hk_prices_clean_{overview['start']}_{overview['end']}.csv",
            mime="text/csv",
        )
        st.download_button(
            "⬇️ 下載清洗後價格 JSON",
            data=du.prices_to_json(prices, source=data.source).encode("utf-8"),
            file_name=f"hk_prices_clean_{overview['start']}_{overview['end']}.json",
            mime="application/json",
            help="同一份清洗後價格，JSON 格式，方便離線重用 / 交功課時話俾老師知數據來源。",
        )

    with st.container(border=True):
        st.subheader("1️⃣ 歸一化價格走勢")
        st.caption("把每隻股票的首個交易日都設為 100，用同一把尺比較不同價位股票的相對表現。")
        fig = eda.normalized_price_chart(prices, simulated=data.is_simulated)
        st.pyplot(fig)
        plt.close(fig)

    with st.container(border=True):
        st.subheader("2️⃣ 年化收益與年化波動")
        st.caption(
            f"年化收益 = 日收益率算術平均 × {du.TRADING_DAYS}；年化波動 = 日收益率標準差 × √{du.TRADING_DAYS}；"
            f"年化協方差矩陣 = 日協方差矩陣 × {du.TRADING_DAYS}（Markowitz 的輸入）。"
        )
        table = du.summary_table(prices, risk_free=du.RISK_FREE_RATE)
        sharpe_col = f"Sharpe (rf={du.RISK_FREE_RATE:.0%})"
        st.dataframe(
            table.style.format(
                {
                    "年化平均收益": "{:.2%}",
                    "年化波動": "{:.2%}",
                    sharpe_col: "{:.2f}",
                    "樣本內累計收益": "{:.2%}",
                    "樣本內 CAGR": "{:.2%}",
                    "樣本內最大回撤": "{:.2%}",
                }
            ).background_gradient(subset=["年化波動"], cmap="Oranges"),
            height=420,
        )
        fig = eda.risk_return_chart(ann_return, ann_vol, simulated=data.is_simulated)
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("🔢 查看年化協方差矩陣（Markowitz 輸入）"):
            st.dataframe(ann_cov.round(6), height=340)
            st.caption("協方差矩陣為對稱矩陣，對角線為各股票的年化變異數。")

    with st.container(border=True):
        st.subheader("3️⃣ 日收益率相關性熱力圖")
        st.caption(
            "相關性越接近 1（深綠）代表兩隻股票同漲同跌，分散效果越弱；"
            "越接近 0 或負值（偏紅）代表分散效果越好。"
        )
        fig = eda.correlation_heatmap(returns, simulated=data.is_simulated)
        st.pyplot(fig)
        plt.close(fig)

        corr = du.correlation_matrix(returns)
        mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
        pairs = corr.where(mask).stack().sort_values()
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**相關性最高的 3 對（分散效果最差）**")
            st.dataframe(pairs.tail(3)[::-1].rename("相關係數").to_frame().style.format("{:.3f}"))
        with col_right:
            st.markdown("**相關性最低的 3 對（分散效果最好）**")
            st.dataframe(pairs.head(3).rename("相關係數").to_frame().style.format("{:.3f}"))

        st.markdown("**附加：日收益率分佈（檢查極端值／厚尾）**")
        fig = eda.return_distribution_chart(returns)
        st.pyplot(fig)
        plt.close(fig)

    # --- K 線圖（富途式互動圖）：日K / 月K / 年K，滑鼠移到邊支蠟燭就顯示嗰個週期嘅開／高／低／收／成交量 ---
    st.subheader("4️⃣ K 線圖（日K / 周K / 月K / 季K / 年K）")
    st.caption(
        "似富途牛牛嘅互動 K 線：升 = 紅色，跌 = 綠色。滑鼠移到邊支蠟燭，"
        "就會自動顯示嗰日／嗰月／嗰年嘅開、高、低、收同成交量；X 軸只顯示交易日（跳過星期六／日同假期）。"
        "用滑鼠拖曳可以放大睇某段時間，雙擊還原。"
        "OHLC 數據同收盤價一樣來自 yfinance（auto_adjust=True，已調整股息與拆股）。"
    )
    k_col1, k_col2 = st.columns([1, 1])
    with k_col1:
        k_ticker = st.selectbox(
            "股票",
            options=sorted(prices.columns),
            index=0,  # 預設選代碼最小嗰隻（0005.HK 匯豐控股）
            format_func=lambda c: f"{c} {du.ASSET_UNIVERSE.get(c, '')}",
            key="kline_ticker",
        )
    with k_col2:
        k_freq = st.radio(
            "週期",
            options=["日K", "周K", "月K", "季K", "年K"],
            index=0, horizontal=True, key="kline_freq",
        )
    k_mas = st.multiselect(
        "均線（勾邊條睇邊條）",
        options=["MA5", "MA10", "MA20", "MA30", "MA60", "MA120", "MA250"],
        default=["MA5", "MA10", "MA20"],
        key="kline_ma",
    )
    kb1, kb2 = st.columns(2)
    with kb1:
        k_boll = st.checkbox("BOLL (20, 2σ)", value=False, key="kline_boll")
    with kb2:
        k_macd = st.checkbox("MACD (12, 26, 9)", value=False, key="kline_macd")
    try:
        ohlc = _load_ohlc(k_ticker, data.is_simulated)
        ohlc_res = du.resample_ohlc(ohlc, {"日K": "D", "周K": "W", "月K": "ME", "季K": "QE", "年K": "YE"}[k_freq])
        st.plotly_chart(
            eda.kline_figure(
                ohlc_res, k_ticker, freq_label=k_freq,
                name=du.ASSET_UNIVERSE.get(k_ticker, ""),
                mas=tuple(k_mas), show_boll=k_boll, show_macd=k_macd,
            ),
            width="stretch",
        )
        st.caption(
            f"{k_freq}共 {len(ohlc_res)} 支蠟燭，{ohlc_res.index[0].date()} → {ohlc_res.index[-1].date()}。"
            "月K 由當月每日 K 線合成（開 = 月初第一個開市價，高／低 = 月內最高／最低，收 = 月底最後收市價）；年K 同理。"
        )
    except Exception as exc:  # noqa: BLE001
        st.error(f"讀取 {k_ticker} 嘅 K 線數據失敗：{exc}。請檢查網絡後重試。")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def render_signals(prices: pd.DataFrame, config: SidebarConfig) -> None:
    """買賣訊號 tab：BOLL + 葛蘭碧買賣規則（2025 年回測真係用呢套落單）+
    三層跟蹤框架 + 舊評分表（只供參考，唔會影響交易）。

    買賣規則（2026-11-11 使用者定，`trade_rules.py`）：半手規則已經刪除，
    買賣由 BOLL 布林線穿越 + 葛蘭碧八大法則觸發，MACD 金叉／死叉做確認
    （代替 TRIX）。BUY / ADD 買到目標權重，SELL 清倉，HOLD 唔郁；
    整手同檔位價照舊。目標權重仍然由訓練期計出，成個 2025 年都唔變。

    三層框架（`regime.py`）同舊評分制（總分 -3..+3）只做追蹤顯示，
    唔會影響交易。詳細數字見 README「買賣規則」一節。
    """
    st.subheader("📶 技術訊號追蹤")
    st.caption(
        "**買賣規則（2025 年回測用呢套落單）**：BOLL 布林線 + 葛蘭碧八大法則，"
        "MACD 金叉／死叉做確認。BUY／ADD 買到目標權重，SELL 清倉，HOLD 唔郁；"
        "半手規則已經刪除。三層框架同舊評分表只供參考，唔會影響交易。"
    )
    try:
        test_data = du.load_test_prices(force_mock=config.force_mock)
        full = pd.concat([prices, test_data.prices])
    except Exception as exc:  # noqa: BLE001
        st.warning(f"讀取 2025 年日線數據失敗，只顯示訓練期訊號：{exc}")
        full = prices
    if full.empty:
        st.error("價格數據為空，請先跑 `python download_data.py`。")
        return
    st.caption(f"日線數據：{len(full)} 行，{full.index[0].date()} → {full.index[-1].date()}。")
    st.markdown("**買賣規則：最新 BOLL + 葛蘭碧動作（2025 年回測用呢套）**")
    trade_latest = tr.latest_trade_rules(full, volume=du.load_locked_volume(force_mock=config.force_mock))
    with st.container(border=True):
        st.dataframe(
            trade_latest.style.format({"close": "{:.2f}", "BOLL_upper": "{:.2f}", "BOLL_mid": "{:.2f}", "BOLL_lower": "{:.2f}", "%B": "{:.2f}", "MA20": "{:.2f}", "DIF": "{:.2f}", "DEA": "{:.2f}"}),
            width="stretch",
        )
        st.caption(
            "BOLL：收市價穿越上軌 + MACD 低位金叉 = BUY（突破買入）；穿越下軌 = BUY（超賣）；"
            "由下向上穿越中線 = ADD；由上向下穿越中線 = SELL。"
            "葛蘭碧（多條 MA 版）：MA5／MA10／MA20／MA60／MA120／MA250 各自用八大法則出訊號，"
            "再多數票合併——買入票（BUY + ADD）多過賣出票而且 >= 3 張就 BUY（ADD 票多過純 BUY 票就 ADD），"
            "賣出票多過買入票而且 >= 3 張就 SELL，其他情況 HOLD。"
            "趨勢閘：隻股票處於多頭模式（bull）嗰日，SELL 訊號改為 HOLD（唔好同趨勢對抗）。"
            "兩邊衝突就 HOLD；有 MACD 金叉確認嘅突破買入優先，壓過葛蘭碧賣出。"
        )

    st.markdown("**三層跟蹤框架：最新模式與動作（只供參考）**")
    regime_latest = rg.latest_regime(full)
    with st.container(border=True):
        st.dataframe(
            regime_latest.style.format({"收市價": "{:.2f}", "BOLL %B": "{:.2f}", "MACD DIF": "{:.2f}"}),
            width="stretch",
        )
        st.caption(
            "框架驗證（HK$1,000,000、每日再平衡、整手、$0 手續費；無過濾 vs 有框架）："
            "2025 年保守 +31.13% → +45.34%、平穩 +34.91% → +41.84%、進取 +41.04% → +42.91%；"
            "2022 年保守 +6.19% → +8.18%、平穩 -25.33% → -11.41%、進取 -44.72% → +0.60%。"
            "6 個組合全部改善，但手續費 0.1% 之下進取型 2025 年（+1.87pp → -3.61pp）"
            "同保守型 2022 年（+1.98pp → -1.76pp）會轉負——升市改善對手續費敏感，"
            "跌市保護就穩陣（進取型 2022 年 0.1% 手續費下仍然 +41.83pp）。"
        )

    st.markdown("**舊評分制（總分 -3 至 +3，僅供對照）**")
    latest = sg.latest_signals(full)
    with st.container(border=True):
        st.dataframe(
            latest.style.format({"收市價": "{:.2f}", "%B": "{:.2f}"}),
            width="stretch",
        )

    st.markdown("**每日總分走勢（-3 至 +3）**")
    scores = sg.panel_scores(full)
    with st.container(border=True):
        tickers = st.multiselect(
            "選擇股票", list(scores.columns), default=list(scores.columns), key="signal_tickers",
        )
        if tickers:
            st.line_chart(scores[tickers])
        st.caption(
            "驗證結果（HK$1,000,000、每日再平衡、整手、$0 手續費；無過濾 vs 有趨勢過濾）："
            "2025 年保守 +31.13% → +26.35%、平穩 +34.91% → +19.91%、進取 +41.04% → +9.37%；"
            "2022 年保守 +6.19% → +10.19%、平穩 -25.33% → -42.63%、進取 -44.72% → -48.29%。"
            "6 個組合入面過濾只幫到 1 個（2022 年保守型），其餘 5 個全部變差，交易單數多 5–8 倍。"
        )


def main() -> None:
    st.title("📊 港股 Robo-Advisor & Portfolio Optimisation Dashboard")
    st.caption("風險問卷 → 風險等級 → Markowitz 推薦組合 → 模擬持倉與交易明細（可選 ML 預測收益增強）")

    cfg = render_sidebar()

    if cfg.start >= cfg.end:
        st.error("起始日期必須早於結束日期，請在左側側邊欄調整。")
        st.stop()

    data = load_market_data(cfg.start, cfg.end, cfg.force_mock)
    prices = data.prices

    if prices.empty:
        st.error("清洗後沒有任何有效數據，請調整日期區間或勾選「強制使用模擬數據」。")
        st.stop()
    if prices.shape[1] < 2:
        st.error("有效標的少於 2 隻，無法計算組合效果，請調整日期區間。")
        st.stop()

    render_data_source_banner(data)

    returns = du.daily_returns(prices)
    mean_returns = du.annualized_mean_returns(returns)
    cov_matrix = du.annualized_covariance(returns)

    # IMPROVED: 原版一開頁、未填問卷就已經訓練 10 個 RandomForest
    # (每隻 120 棵樹)，每次改側邊欄都要重跑。改為只在已提交問卷後先訓練。
    ml_predictions = (
        load_ml_predictions(prices)
        if cfg.use_ml and st.session_state.get("assessment_done")
        else None
    )

    tab_portfolio, tab_records, tab_2025, tab_eda, tab_signals = st.tabs(
        ["🎯 風險問卷與推薦組合", "📋 投資記錄", "📅 2025 年樣本外回測", "📊 數據與 EDA", "📶 技術訊號"]
    )

    with tab_portfolio:
        if st.session_state.get("assessment_done"):
            render_result(returns, mean_returns, cov_matrix, ml_predictions)
        else:
            render_questionnaire()
            if ml_predictions is not None:
                st.info("🤖 已勾選 ML 增強，提交問卷後會在推薦組合下方顯示 ML 預測收益的對比分析。")

    with tab_records:
        if not st.session_state.get("assessment_done"):
            st.info(
                "📋 請先在「🎯 風險問卷與推薦組合」提交風險問卷。"
                "系統會依你的風險等級模擬每月／每季再平衡的持倉、交易明細與每日組合市值。"
            )
        else:
            profile = rp.profile_from_key(st.session_state["risk_profile_key"])
            render_investment_records(prices, profile, cfg)

    with tab_2025:
        render_2025_backtest(mean_returns, cov_matrix, ml_predictions, cfg)

    with tab_eda:
        render_eda(prices, data)

    with tab_signals:
        render_signals(prices, cfg)

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
