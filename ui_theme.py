"""UI 主題：全域 CSS 注入與輕量組件。

設計原則
--------
* 只注入**靜態** CSS 字串；所有動態文字都經 `html.escape()` 轉義，
  避免 `unsafe_allow_html=True` 造成 XSS（本模組不接受使用者自由輸入）。
* 樣式針對 Streamlit 的 `data-testid` / `data-baseweb` 選擇器，不依賴內部 class 名稱，
  升級 Streamlit 時較不易失效。
* 視覺語言：金融科技藍（#1E3A8A / #2563EB）+ 淺灰白背景（#F8FAFC）+ 白色卡片 + 柔和陰影。
"""

from __future__ import annotations

from html import escape
from typing import Sequence

import streamlit as st

CSS = """
<style>
/* ==========================================================================
   1. 隱藏預設 UI（右上角功能表 / Deploy / footer）
   ========================================================================== */
#MainMenu,
footer,
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"],
.stDeployButton {
    display: none !important;
    visibility: hidden !important;
}

/* ==========================================================================
   2. 主容器留白：收緊頂部空白，讓標題更緊湊
   ========================================================================== */
[data-testid="stAppViewBlockContainer"],
[data-testid="stMainBlockContainer"],
.block-container {
    padding-top: 2.1rem !important;
    padding-bottom: 3.5rem !important;
    max-width: 1400px;
}
[data-testid="stAppViewContainer"] > section:nth-child(1) > div {
    padding-top: 0 !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
}

h1 {
    margin-top: 0 !important;
    padding-top: 0 !important;
    font-weight: 750 !important;
    letter-spacing: -0.02em !important;
    color: #0F172A !important;
}
h1 + div[data-testid="stCaptionContainer"] {
    margin-top: -0.35rem;
}
[data-testid="stHeadingWithActionElements"] {
    margin-bottom: 0.15rem;
}
h2, h3, h4 {
    letter-spacing: -0.01em;
    color: #0F172A;
}

/* ==========================================================================
   3. 指標卡 st.metric：白底、圓角、淺邊框、柔和陰影（金融儀表盤感）
   ========================================================================== */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.85rem 1rem 0.9rem 1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04),
                0 14px 28px -22px rgba(15, 23, 42, 0.45);
    transition: box-shadow 0.18s ease, transform 0.18s ease, border-color 0.18s ease;
    height: 100%;
}
[data-testid="stMetric"]:hover {
    border-color: #BFDBFE;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06),
                0 20px 34px -24px rgba(30, 58, 138, 0.55);
    transform: translateY(-1px);
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: #64748B !important;
    letter-spacing: 0.01em;
}
[data-testid="stMetricValue"] {
    font-size: 1.42rem !important;
    font-weight: 680 !important;
    color: #0F172A !important;
    line-height: 1.25 !important;
}
[data-testid="stMetricDelta"] {
    font-size: 0.8rem !important;
}
[data-testid="stMetricDelta"] svg {
    display: none;
}

/* ==========================================================================
   4. Tabs：膠囊式導航，選中項高亮 + 底線
   ========================================================================== */
[data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.3rem 0.35rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    flex-wrap: wrap;
}
[data-baseweb="tab"] {
    position: relative;
    height: 2.35rem;
    padding: 0 0.95rem;
    border-radius: 10px;
    background: transparent;
    color: #475569;
    font-size: 0.88rem;
    font-weight: 500;
    transition: background 0.15s ease, color 0.15s ease;
}
[data-baseweb="tab"]:hover {
    background: #F1F5F9;
    color: #1E3A8A;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: #EFF6FF;
    color: #1E3A8A;
    font-weight: 680;
}
[data-baseweb="tab"][aria-selected="true"]::after {
    content: "";
    position: absolute;
    left: 16%;
    right: 16%;
    bottom: 0.22rem;
    height: 2px;
    border-radius: 2px;
    background: #2563EB;
}
[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"] {
    display: none !important;
}
[data-testid="stTabs"] [data-baseweb="tab-panel"] {
    padding-top: 1.1rem;
}

/* ==========================================================================
   5. st.container(border=True)：柔和圓角 + 陰影
   ========================================================================== */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04),
                0 18px 36px -30px rgba(15, 23, 42, 0.45);
    padding: 0.15rem 0.35rem;
    transition: box-shadow 0.18s ease, border-color 0.18s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #DBEAFE !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05),
                0 22px 40px -30px rgba(30, 58, 138, 0.45);
}

/* ==========================================================================
   6. 表單 / 圖表 / 表格 / 按鈕
   ========================================================================== */
[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 18px;
    padding: 1rem 1.15rem 1.25rem 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04),
                0 20px 40px -34px rgba(15, 23, 42, 0.5);
}
[data-testid="stPlotlyChart"] {
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
}
[data-testid="stTable"] {
    border-radius: 12px;
    overflow: hidden;
}
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button,
[data-testid="stBaseButton-secondary"] {
    border-radius: 10px !important;
    border: 1px solid #CBD5E1 !important;
    font-weight: 600 !important;
    transition: all 0.15s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stBaseButton-secondary"]:hover {
    border-color: #93C5FD !important;
    color: #1E3A8A !important;
    background: #F8FAFC !important;
}
[data-testid="stFormSubmitButton"] > button,
[data-testid="stBaseButton-primary"] {
    background: #1E3A8A !important;
    border: none !important;
    color: #FFFFFF !important;
    box-shadow: 0 8px 18px -12px rgba(30, 58, 138, 0.9);
}
[data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stBaseButton-primary"]:hover {
    background: #1D4ED8 !important;
    color: #FFFFFF !important;
}

/* ==========================================================================
   7. 側邊欄
   ========================================================================== */
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}
[data-testid="stSidebar"] h2 {
    font-size: 1rem !important;
    font-weight: 700 !important;
    color: #0F172A;
}
[data-testid="stSidebar"] hr {
    margin: 0.6rem 0;
    border-color: #E2E8F0;
}

/* ==========================================================================
   8. 自訂小組件（由 ui_theme.py 產生）
   ========================================================================== */
.ui-info-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.6rem 0.75rem;
    margin: 0.15rem 0 0.55rem 0;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.ui-info-card .ui-title {
    display: flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.78rem;
    font-weight: 700;
    color: #1E3A8A;
    letter-spacing: 0.02em;
    margin-bottom: 0.3rem;
}
.ui-info-card .ui-row {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.79rem;
    line-height: 1.75;
    color: #64748B;
}
.ui-info-card .ui-row b {
    color: #0F172A;
    font-weight: 600;
    text-align: right;
}
.ui-chip {
    display: inline-block;
    padding: 0.08rem 0.45rem;
    border-radius: 999px;
    background: #EFF6FF;
    color: #1E3A8A;
    font-size: 0.72rem;
    font-weight: 650;
}
.ui-section {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    margin: 0.1rem 0 0.55rem 0;
}
.ui-section .ui-section-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.01em;
}
.ui-section .ui-section-sub {
    font-size: 0.78rem;
    color: #64748B;
}
.ui-question {
    font-size: 0.9rem;
    font-weight: 650;
    color: #0F172A;
    line-height: 1.45;
    margin-bottom: 0.35rem;
}
.ui-question .ui-q-index {
    color: #2563EB;
    font-weight: 700;
    margin-right: 0.3rem;
}
</style>
"""


def inject_css() -> None:
    """注入全域 CSS（每個 rerun 都會執行，Streamlit 會做去重）。"""
    st.markdown(CSS, unsafe_allow_html=True)


def info_card(title: str, rows: Sequence[tuple[str, str]]) -> None:
    """側邊欄用的輕量資訊卡，取代大面積高亮的 `st.info`。

    Parameters
    ----------
    title : str
        卡片標題（可含 emoji），例如 "🔒 日期已鎖定"。
    rows : Sequence[tuple[str, str]]
        (標籤, 數值) 的序列，逐行顯示。
    """
    body = "".join(
        f'<div class="ui-row"><span>{escape(str(label))}</span>'
        f"<b>{escape(str(value))}</b></div>"
        for label, value in rows
    )
    st.markdown(
        f'<div class="ui-info-card"><div class="ui-title">{escape(title)}</div>{body}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    """緊湊的小節標題（取代 `st.markdown("#### ...")` 的粗糙間距）。"""
    sub = f'<span class="ui-section-sub">{escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<div class="ui-section"><span class="ui-section-title">{escape(title)}</span>{sub}</div>',
        unsafe_allow_html=True,
    )


def question_label(index: int, text: str) -> None:
    """問卷題號 + 題目（比 radio 的 label 更緊湊、可控）。"""
    st.markdown(
        f'<div class="ui-question"><span class="ui-q-index">Q{index}</span>{escape(text)}</div>',
        unsafe_allow_html=True,
    )


def chip(text: str) -> str:
    """回傳一段 inline HTML chip（給 caption 內混排用）。"""
    return f'<span class="ui-chip">{escape(text)}</span>'
