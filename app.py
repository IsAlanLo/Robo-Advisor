"""港股 Robo-Advisor & Portfolio Optimisation Dashboard
階段 1：數據與 EDA（Streamlit 入口）

運行：
    streamlit run app.py

本階段只交付「數據層 + EDA 頁」。
風險問卷與推薦組合頁屬於階段 2，ML 增強屬於階段 3；
在問卷提交前不會顯示任何組合結果（目前尚未有組合結果）。
"""

from __future__ import annotations

import datetime as dt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import data_utils as du
import eda_charts as charts

DISCLAIMER = (
    "⚠️ **免責聲明**：本應用程式為課程原型（course prototype），僅用於技術示範與學術討論，"
    "**不構成任何投資建議、投資要約或買賣推薦**。所有價格、收益率與模型輸出均可能延遲、"
    "不完整或包含誤差；歷史數據與機器學習預測不代表未來表現。任何實際投資決策及其風險"
    "應由使用者自行判斷並承擔，如有需要請諮詢持牌專業人士。"
)

st.set_page_config(
    page_title="港股 Robo-Advisor | 階段 1 數據與 EDA",
    page_icon="📊",
    layout="wide",
)


# ---------------------------------------------------------------------------
# 數據載入（帶快取，避免每次 rerun 都重新下載）
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="正在下載並清洗港股日線數據…", ttl=3600)
def load_market_data(start: str, end: str, force_mock: bool) -> du.MarketData:
    return du.fetch_market_data(start=start, end=end, force_mock=force_mock)


# ---------------------------------------------------------------------------
# 側邊欄
# ---------------------------------------------------------------------------
def render_sidebar() -> tuple[str, str, bool]:
    with st.sidebar:
        st.header("⚙️ 數據設定")

        start_date = st.date_input(
            "起始日期",
            value=dt.date(2021, 1, 1),
            min_value=dt.date(2010, 1, 1),
            max_value=dt.date.today(),
            help="課程要求至少由 2021-01-01 開始。",
        )
        end_date = st.date_input(
            "結束日期",
            value=dt.date.today(),
            min_value=dt.date(2010, 1, 4),
            max_value=dt.date.today(),
        )

        force_mock = st.checkbox(
            "強制使用模擬數據（Mock）",
            value=False,
            help="勾選後完全不下載網絡數據，改用固定隨機種子（seed=42）生成的模擬價格，"
            "方便離線示範或做可復現測試。",
        )

        if st.button("🔄 清除快取並重新下載"):
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.caption(
            "🔜 階段 2：在側邊欄加入風險問卷與推薦組合頁（Markowitz 有效前沿）。\n\n"
            "🔜 階段 3：在側邊欄加入「使用 ML 預測收益增強 Markowitz」勾選項。"
        )

    return start_date.isoformat(), end_date.isoformat(), force_mock


# ---------------------------------------------------------------------------
# 數據來源提示
# ---------------------------------------------------------------------------
def render_data_source_banner(data: du.MarketData) -> None:
    if data.is_simulated:
        st.warning(
            "⚠️ **目前顯示的是模擬數據（Simulated / Mock Data），不是真實市場價格。** "
            "所有圖表與統計僅用於驗證程式邏輯，不能解讀為任何真實回報。"
        )
    else:
        st.success("✅ 數據來源：yfinance 日線收盤價（`auto_adjust=True`，已調整股息與拆股）。")

    for message in data.messages:
        st.caption(f"• {message}")

    if data.missing_tickers:
        st.info(
            "本次成功納入分析的標的共 **{}** 隻（資產池共 {} 隻）。".format(
                len(data.prices.columns), len(du.TICKERS)
            )
        )


# ---------------------------------------------------------------------------
# EDA 區塊
# ---------------------------------------------------------------------------
def render_overview(prices: pd.DataFrame, data: du.MarketData) -> None:
    overview = du.dataset_overview(prices)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("樣本交易日", f"{overview['n_days']:,}")
    col2.metric("納入資產數目", f"{overview['n_assets']}")
    col3.metric("對齊後樣本區間", f"{overview['start']} → {overview['end']}")
    col4.metric("數據來源", "模擬數據（Mock）" if data.is_simulated else "yfinance")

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


def render_price_trend(prices: pd.DataFrame, simulated: bool) -> None:
    st.subheader("1️⃣ 歸一化價格走勢")
    st.caption(
        "把每隻股票的首個交易日都設為 100，用同一把尺比較不同價位股票的相對表現；"
        "虛線為基準線 100。"
    )
    fig = charts.normalized_price_chart(prices, simulated=simulated)
    st.pyplot(fig)
    plt.close(fig)


def render_risk_return(prices: pd.DataFrame, simulated: bool) -> None:
    returns = du.daily_returns(prices)
    ann_return = du.annualized_mean_returns(returns)
    ann_vol = du.annualized_volatility(returns)
    ann_cov = du.annualized_covariance(returns)

    st.subheader("2️⃣ 年化收益與年化波動")
    st.caption(
        f"年化收益 = 日收益率算術平均 × {du.TRADING_DAYS}；年化波動 = 日收益率標準差 × √{du.TRADING_DAYS}；"
        f"年化協方差矩陣 = 日協方差矩陣 × {du.TRADING_DAYS}（階段 2 的 Markowitz 輸入）。"
    )

    table = du.summary_table(prices, risk_free=du.RISK_FREE_RATE)
    sharpe_col = f"Sharpe (rf={du.RISK_FREE_RATE:.0%})"
    styled = table.style.format(
        {
            "年化平均收益": "{:.2%}",
            "年化波動": "{:.2%}",
            sharpe_col: "{:.2f}",
            "樣本內累計收益": "{:.2%}",
            "樣本內 CAGR": "{:.2%}",
            "樣本內最大回撤": "{:.2%}",
        }
    ).background_gradient(subset=["年化波動"], cmap="Oranges")

    st.dataframe(styled, height=420)

    fig = charts.risk_return_chart(ann_return, ann_vol, simulated=simulated)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("🔢 查看年化協方差矩陣（Markowitz 輸入）"):
        st.dataframe(ann_cov.round(6), height=340)
        st.caption("協方差矩陣為對稱矩陣，對角線為各股票的年化變異數。")


def render_correlation(prices: pd.DataFrame, simulated: bool) -> None:
    returns = du.daily_returns(prices)
    corr = du.correlation_matrix(returns)

    st.subheader("3️⃣ 日收益率相關性熱力圖")
    st.caption(
        "相關性越接近 1（深綠）代表兩隻股票同漲同跌，分散效果越弱；"
        "越接近 0 或負值（偏紅）代表分散效果越好。"
    )

    fig = charts.correlation_heatmap(returns, simulated=simulated)
    st.pyplot(fig)
    plt.close(fig)

    mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
    pairs = corr.where(mask).stack().sort_values()
    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**相關性最高的 3 對（分散效果最差）**")
        st.dataframe(
            pairs.tail(3)[::-1].rename("相關係數").to_frame().style.format("{:.3f}")
        )
    with col_right:
        st.markdown("**相關性最低的 3 對（分散效果最好）**")
        st.dataframe(pairs.head(3).rename("相關係數").to_frame().style.format("{:.3f}"))

    st.markdown("**附加：日收益率分佈（檢查極端值／厚尾）**")
    fig = charts.return_distribution_chart(returns)
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("📊 港股 Robo-Advisor & Portfolio Optimisation Dashboard")
    st.caption("階段 1：數據下載、清洗與探索性數據分析（EDA）")

    start, end, force_mock = render_sidebar()

    if start >= end:
        st.error("起始日期必須早於結束日期，請在左側側邊欄調整。")
        st.stop()

    data = load_market_data(start, end, force_mock)
    prices = data.prices

    if prices.empty:
        st.error("清洗後沒有任何有效數據，請調整日期區間或勾選「強制使用模擬數據」。")
        st.stop()

    if prices.shape[1] < 2:
        st.error("有效標的少於 2 隻，無法計算相關性與組合分散效果，請調整日期區間。")
        st.stop()

    render_data_source_banner(data)

    st.info(
        "📋 **流程說明**：正式版本會在首頁先顯示「風險承受能力問卷」（5 題），"
        "未提交問卷前不顯示任何組合結果。問卷與推薦組合頁在**階段 2** 接入，"
        "本階段（階段 1）只展示市場數據與 EDA。"
    )

    st.divider()
    render_overview(prices, data)
    st.divider()
    render_price_trend(prices, data.is_simulated)
    st.divider()
    render_risk_return(prices, data.is_simulated)
    st.divider()
    render_correlation(prices, data.is_simulated)

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
