"""UI 主題：港股 Robo-Advisor 儀表板，提供黑色 / 白色兩套（使用者喺側邊欄揀）。

設計原則
--------
* 單一來源：顏色 token 定義喺 `THEMES`，CSS、matplotlib、Plotly、Streamlit 原生主題
  （`use_theme()` 喺執行期改 theme.*）全部由佢衍生。`.streamlit/config.toml` 只係首次載入嘅預設（黑色）。
* 取向（impeccable：Operate 模式）：呢個係做嘢嘅工具，標準控件同清楚層級優先；
  視覺只借字體（IBM Plex Sans + Noto Sans TC）、色板、密度，同一個招牌細節——
  「綠升紅跌」貫穿 K 線、KPI 升跌同組合回報（見 app.kpis 嘅 delta_color="normal"；2026-11-18 起移除「紅升綠跌」）。
* 唔做：眉標（eyebrow）、卡中卡、粗色左邊框、彩色光暈陰影、裝飾性漸變 / 模糊、
  emoji 充當圖示（用 Streamlit 嘅 :material/...: 圖示）、monospace 扮「技術感」（數字用 tabular-nums）。
* 對比度：所有文字 token 喺 bg / surface / surface2 上 ≥ 4.5:1（兩套主題都驗過）。
* 只注入**靜態** CSS；所有動態文字都經 `html.escape()` 轉義，
  避免 `unsafe_allow_html=True` 造成 XSS（本模組不接受使用者自由輸入）。
"""

from __future__ import annotations

from html import escape
from typing import Sequence

import streamlit as st

# ---------------------------------------------------------------------------
# 設計 token
# ---------------------------------------------------------------------------
THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "base": "dark",
        "bg": "#0B0E14",
        "surface": "#11161F",
        "surface2": "#161C27",
        "raised": "#1B2230",
        "border": "#252E3D",
        "border_soft": "#1A2130",
        "sidebar": "#0E121A",
        "text": "#E7ECF3",
        "muted": "#9AA5B6",
        "faint": "#808B9D",
        "accent": "#5B97FF",
        "accent_soft": "rgba(91, 151, 255, 0.14)",
        "accent_strong": "rgba(91, 151, 255, 0.32)",
        "on_accent": "#0B0E14",
        "gold": "#F2B84B",
        "gold_soft": "rgba(242, 184, 75, 0.10)",
        "down": "#2BB3A3",
        "nav": "rgba(11, 14, 20, 0.88)",
        "buy_row": "background-color: rgba(67, 160, 71, 0.18); color: #9BE59F",
        "sell_row": "background-color: rgba(229, 57, 53, 0.18); color: #FFA4A1",
    },
    "light": {
        "base": "light",
        "bg": "#F5F7FA",
        "surface": "#FFFFFF",
        "surface2": "#F3F6FA",
        "raised": "#EAEFF5",
        "border": "#D9E0EA",
        "border_soft": "#E6EBF2",
        "sidebar": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#4F5B6E",
        "faint": "#5F6B7E",
        "accent": "#1F5BCC",
        "accent_soft": "rgba(31, 91, 204, 0.08)",
        "accent_strong": "rgba(31, 91, 204, 0.22)",
        "on_accent": "#FFFFFF",
        "gold": "#8A5A0B",
        "gold_soft": "rgba(138, 90, 11, 0.07)",
        "down": "#0B7A70",
        "nav": "rgba(255, 255, 255, 0.9)",
        "buy_row": "background-color: #E3F4E4; color: #1B5E20",
        "sell_row": "background-color: #FDE4E4; color: #8E1C1C",
    },
}
# 側邊欄選項 → 主題 key（radio 選項支援 Material 圖示）
MODES = {":material/light_mode: 白色": "light", ":material/dark_mode: 黑色": "dark"}  # 開關列：白左黑右
DEFAULT_MODE_LABEL = ":material/dark_mode: 黑色"

# 圖表分類色（與 config.toml 的 chartCategoricalColors 一致）
PALETTE = [
    "#4C8DFF", "#F2B84B", "#2DD4BF", "#F472B6", "#A78BFA",
    "#FB923C", "#60A5FA", "#A3E635", "#F87171", "#94A3B8",
]

FONT_STACK = "'IBM Plex Sans', 'Noto Sans TC', 'Microsoft JhengHei', sans-serif"

CSS_TEMPLATE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500&family=Noto+Sans+TC:wght@400;500;700&display=swap');

:root {
    --bg: %(bg)s;
    --surface: %(surface)s;
    --surface2: %(surface2)s;
    --raised: %(raised)s;
    --border: %(border)s;
    --border-soft: %(border_soft)s;
    --text: %(text)s;
    --muted: %(muted)s;
    --faint: %(faint)s;
    --accent: %(accent)s;
    --accent-soft: %(accent_soft)s;
    --accent-strong: %(accent_strong)s;
    --on-accent: %(on_accent)s;
    --gold: %(gold)s;
    --gold-soft: %(gold_soft)s;
    --down: %(down)s;
    --nav: %(nav)s;
    --font: 'IBM Plex Sans', 'Noto Sans TC', 'Microsoft JhengHei', sans-serif;
}

/* ==========================================================================
   1. 骨架：隱藏預設 UI、字體、瀏覽器表面（選取、焦點、捲軸、游標）
   ========================================================================== */
#MainMenu, footer,
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"],
.stDeployButton { display: none !important; }

html, body, [data-testid="stApp"], [data-testid="stApp"] button,
[data-testid="stApp"] input, [data-testid="stApp"] textarea { font-family: var(--font); }
[data-testid="stApp"] { background: var(--bg); caret-color: var(--accent); }
::selection { background: var(--accent-strong); color: var(--text); }
* { scrollbar-width: thin; scrollbar-color: var(--border) transparent; }
:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }

[data-testid="stMainBlockContainer"], .block-container {
    padding-top: 4.4rem !important;
    padding-bottom: 3rem !important;
    max-width: 1360px;
}
h1, h2, h3, h4 { color: var(--text); letter-spacing: -0.01em; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
hr { border-color: var(--border-soft) !important; }

/* ==========================================================================
   2. 頂部導航（st.navigation position="top"）
   ========================================================================== */
[data-testid="stHeader"] {
    background: var(--nav) !important;
    backdrop-filter: blur(8px);  /* 內容喺 sticky 導航下面捲過：有實際用途嘅模糊 */
    border-bottom: 1px solid var(--border-soft);
}
[data-testid="stTopNavLink"] {
    border-radius: 8px !important;
    padding: 0.3rem 0.75rem !important;
    color: var(--muted) !important;
    font-weight: 500;
    transition: background-color 0.15s ease-out, color 0.15s ease-out;
}
[data-testid="stTopNavLink"]:hover { background: var(--surface2) !important; color: var(--text) !important; }
[data-testid="stHeader"] [data-testid="stTopNavLink"][aria-current="page"] {
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
    font-weight: 600;
}

/* ==========================================================================
   3. 頁頭：h1 + 說明 + 狀態 chips（唔係卡片，冇眉標）；流程步驟條
   ========================================================================== */
.ui-page-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem 2rem;
    flex-wrap: wrap;
    margin: 0.4rem 0 1rem;
}
h1.ui-page-title {
    font-size: 1.65rem !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    letter-spacing: -0.02em;
    margin: 0 !important;
    padding: 0 !important;
}
.ui-page-sub {
    margin: 0.35rem 0 0 !important;
    max-width: 68ch;
    font-size: 0.9rem !important;
    line-height: 1.6;
    color: var(--muted);
}
.ui-page-sub b { color: var(--text); font-weight: 600; }
.ui-pills { display: flex; gap: 0.35rem; flex-wrap: wrap; }
.ui-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    font-size: 0.75rem;
    color: var(--muted);
    white-space: nowrap;
}
.ui-pill b { color: var(--text); font-weight: 600; font-variant-numeric: tabular-nums; }
.ui-pill .ui-dot { width: 6px; height: 6px; border-radius: 50%%; background: var(--faint); }
.ui-pill.ok .ui-dot { background: var(--down); }
.ui-pill.warn .ui-dot { background: var(--gold); }
.ui-pill.info .ui-dot { background: var(--accent); }

/* 流程步驟條（ui.stepper）：每步係 st.page_link，包喺 st-key-step_<狀態>_<i> 入面。
   序號由 CSS counter 畫；頁面本身嘅 icon 隱藏；步與步之間嘅橫線係 wrapper 嘅 ::before。 */
.st-key-stepper { counter-reset: ui-step; gap: 0.2rem 0 !important; align-items: center; }
.st-key-stepper > [data-testid="stLayoutWrapper"] { display: flex; flex-direction: row; align-items: center; flex: 0 0 auto; }
.st-key-stepper > [data-testid="stLayoutWrapper"]:not(:first-child)::before {
    content: "";
    flex: none;
    width: 1.75rem; height: 1px;
    margin: 0 0.2rem;
    background: var(--border);
}
.st-key-stepper [data-testid="stPageLink"] a {
    border: 0;
    border-radius: 999px;
    background: transparent;
    padding: 0.25rem 0.7rem 0.25rem 0.3rem;
    gap: 0.45rem;
    transition: background-color 0.15s ease-out;
}
.st-key-stepper [data-testid="stPageLink"] a:hover { background: var(--surface2); }
.st-key-stepper [data-testid="stPageLink"] a > span:has(> [data-testid="stIconMaterial"]) { display: none; }
.st-key-stepper [data-testid="stPageLink"] a::before {
    counter-increment: ui-step;
    content: counter(ui-step);
    flex: none;
    width: 1.4rem; height: 1.4rem; border-radius: 50%%;
    display: grid; place-items: center;
    font-size: 0.72rem; font-weight: 600; font-variant-numeric: tabular-nums;
    border: 1px solid var(--border); background: var(--surface); color: var(--muted);
}
.st-key-stepper [data-testid="stPageLink"] a p { font-size: 0.82rem; font-weight: 400; color: var(--muted); white-space: nowrap; }
.st-key-stepper [data-testid="stPageLink"] a:hover p { color: var(--text); }
.st-key-stepper [class*="st-key-step_done_"] a::before {
    content: "✓";
    background: var(--accent-soft); border-color: transparent; color: var(--accent);
}
.st-key-stepper [class*="st-key-step_current_"] a::before { background: var(--accent); border-color: var(--accent); color: var(--on-accent); }
.st-key-stepper [class*="st-key-step_current_"] a p { color: var(--text); font-weight: 600; }

/* ==========================================================================
   4. 區塊標題、KPI
   ========================================================================== */
h2.ui-section-title {
    font-size: 1.05rem !important;
    font-weight: 650 !important;
    line-height: 1.35 !important;
    margin: 0.9rem 0 0.4rem !important;
    padding: 0 !important;
}
h2.ui-section-title .ui-section-sub { margin-left: 0.6rem; font-size: 0.8rem; font-weight: 400; color: var(--muted); letter-spacing: 0; }
/* Streamlit 喺 markdown 容器加 -1rem 下邊距；自訂區塊唔要，否則同下一個元素重疊 */
[data-testid="stMarkdownContainer"]:has(> .ui-side-label, > .ui-info-card, > .ui-page-head, > .ui-empty, > .ui-brand) { margin-bottom: 0 !important; }

[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    height: 100%%;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    color: var(--muted) !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.45rem !important;
    font-weight: 600 !important;
    color: var(--text) !important;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.01em;
}
[data-testid="stMetricDelta"] { font-size: 0.8rem !important; font-variant-numeric: tabular-nums; }
[data-testid="stMetricDelta"] svg { display: none; }
/* KPI 一樣高（app.kpis 包嘅 keyed container）：同一行卡片填滿欄高；
   組入面有升跌行（kpis_d_*）就每張卡都預留嗰行，所以唔同行之間都一樣高 */
[class*="st-key-kpis_"] [data-testid="stColumn"] { display: flex; flex-direction: column; }
[class*="st-key-kpis_"] [data-testid="stColumn"] > [data-testid="stVerticalBlock"] { flex: 1 1 auto; }
[class*="st-key-kpis_"] [data-testid="stElementContainer"]:has(> [data-testid="stMetric"]) {
    flex: 1 1 auto; display: flex; flex-direction: column;
}
[class*="st-key-kpis_"] [data-testid="stMetric"] { flex: 1 1 auto; }
[class*="st-key-kpis_d"] [data-testid="stMetric"] { min-height: 7.1rem; }
/* 卡片入面唔再疊卡片：keyed card（st-key-card_*）內嘅 KPI 變平 */
[class*="st-key-card_"] [data-testid="stMetric"] { background: transparent; border: none; padding: 0.2rem 0; }

/* ==========================================================================
   5. 表單、問卷、展開欄、提示框、空狀態
   ========================================================================== */
[data-testid="stForm"] { border: none !important; padding: 0 !important; background: transparent; }
[data-testid="stExpander"] details { border: 1px solid var(--border-soft) !important; border-radius: 10px !important; }
[data-testid="stExpander"] summary p { font-size: 0.86rem; font-weight: 500; }
[data-testid="stExpander"] summary:hover p { color: var(--accent); }
[data-testid="stAlert"] > div { border-radius: 10px; }

.ui-question { font-size: 0.92rem; font-weight: 600; color: var(--text); line-height: 1.5; margin-bottom: 0.45rem; }
/* 問卷卡一樣高：題目預留兩行（選項列對齊），卡片填滿欄高（同一行兩張一樣高） */
[class*="st-key-qcard_"] .ui-question { min-height: 3em; }
[data-testid="stColumn"]:has([class*="st-key-qcard_"]) { display: flex; flex-direction: column; }
[data-testid="stColumn"]:has([class*="st-key-qcard_"]) > [data-testid="stVerticalBlock"],
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-qcard_"]),
[class*="st-key-qcard_"] { flex: 1 1 auto; }
.ui-question .ui-q-index { color: var(--accent); font-weight: 700; margin-right: 0.4rem; font-variant-numeric: tabular-nums; }

[data-testid="stRadio"] [role="radiogroup"] { gap: 0.35rem; }
[data-testid="stRadioOption"] {
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.2rem 0.75rem 0.2rem 0.5rem;
    background: var(--surface);
    margin-right: 0 !important;
    transition: border-color 0.12s ease-out, background-color 0.12s ease-out;
}
[data-testid="stRadioOption"]:hover { border-color: var(--accent); }
[data-testid="stRadioOption"]:has(input:checked) {
    border-color: var(--accent);
    background: var(--accent-soft);
}

[class*="st-key-note_"] { background: var(--accent-soft); border-radius: 10px; padding: 0.65rem 0.9rem; }
[class*="st-key-note_caution"] { background: var(--gold-soft); }
/* Streamlit 嘅 markdown 容器有 -1rem 下邊距，會令最後一行凸出提示框底色 */
[class*="st-key-note_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
[class*="st-key-note_"] p, [class*="st-key-note_"] li { font-size: 0.84rem; color: var(--muted); line-height: 1.65; margin: 0; }
[class*="st-key-note_"] strong { color: var(--text); }
[class*="st-key-note_info"] [data-testid="stIconMaterial"] { color: var(--accent); }
[class*="st-key-note_caution"] [data-testid="stIconMaterial"] { color: var(--gold); }

/* 虛線框喺 keyed container 度（ui.empty_state），CTA 按鈕先可以放入框入面 */
.st-key-empty_state {
    align-items: center;
    gap: 1.1rem !important;
    padding: 2.4rem 1.5rem 2rem;
    border: 1px dashed var(--border);
    border-radius: 14px;
}
.ui-empty { text-align: center; }
.ui-empty .ui-empty-title { font-size: 1.1rem; font-weight: 650; color: var(--text); }
.ui-empty .ui-empty-body { font-size: 0.88rem; color: var(--muted); margin-top: 0.35rem; }

/* ==========================================================================
   6. 按鈕、頁面連結、圖表、表格
   ========================================================================== */
.stButton > button, .stDownloadButton > button, [data-testid="stBaseButton-secondary"] {
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
    color: var(--text) !important;
    font-weight: 500 !important;
    transition: border-color 0.15s ease-out, background-color 0.15s ease-out;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stBaseButton-secondary"]:hover {
    border-color: var(--accent) !important;
    background: var(--surface2) !important;
}
.stButton > [data-testid="stBaseButton-tertiary"] { border: none !important; background: transparent !important; color: var(--muted) !important; }
.stButton > [data-testid="stBaseButton-tertiary"]:hover { color: var(--accent) !important; }
[data-testid="stFormSubmitButton"] > button,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    color: var(--on-accent) !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.4rem !important;
}
[data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover { filter: brightness(1.1); }

[data-testid="stPageLink"] a {
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface);
    padding: 0.45rem 0.9rem;
}
[data-testid="stPageLink"] a:hover { border-color: var(--accent); background: var(--accent-soft); }
[data-testid="stPageLink"] a p { font-weight: 600; }

[data-testid="stImage"] img, [data-testid="stPyplot"] img { border-radius: 10px; }
[data-testid="stPlotlyChart"] { border-radius: 10px; overflow: hidden; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border-radius: 10px; overflow: hidden; }

/* ==========================================================================
   7. 側邊欄、頁腳
   ========================================================================== */
[data-testid="stSidebar"] { border-right: 1px solid var(--border-soft); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
/* 側邊欄頂：Streamlit 預設留一條 60px + 16px 嘅空行淨係放收合掣（«）。
   將嗰行壓到 0 高，收合掣浮喺品牌列右邊，品牌就貼返頂。 */
[data-testid="stSidebarHeader"] {
    position: relative;
    z-index: 2;
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}
[data-testid="stSidebarHeader"] [data-testid="stLogoSpacer"] { display: none; }
[data-testid="stSidebarHeader"] [data-testid="stSidebarCollapseButton"] { position: absolute; top: 1.2rem; right: 0; }
[data-testid="stSidebarUserContent"] { padding-top: 1rem; }
/* 側邊欄開關列：一行排晒、每格等闊。Streamlit 預設 flex-wrap + 按字長分闊，
   三格放唔落 300px 側邊欄時第三格會跌落第二行。 */
[data-testid="stSidebar"] [data-testid="stButtonGroup"] [role="radiogroup"]:has(> button[data-variant="segmented_control"]) {
    flex-wrap: nowrap;
}
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
    flex: 1 1 0;
    min-width: 0;
    padding-left: 0.4rem;
    padding-right: 0.4rem;
}
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-variant="segmented_control"] p {
    overflow: hidden;
    text-overflow: ellipsis;
}
.ui-side-label { font-size: 0.75rem; font-weight: 600; color: var(--faint); margin: 0.6rem 0 0; }
.ui-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.1rem 0 0.8rem;
    border-bottom: 1px solid var(--border-soft);
}
.ui-brand .ui-logo {
    width: 34px; height: 34px;
    border-radius: 8px;
    display: grid;
    place-items: center;
    background: var(--accent);
    color: var(--on-accent);
    font-weight: 700;
    font-size: 0.82rem;
    letter-spacing: 0.02em;
}
.ui-brand .ui-brand-name { font-weight: 650; font-size: 0.98rem; color: var(--text); line-height: 1.2; }
.ui-brand .ui-brand-sub { font-size: 0.74rem; color: var(--muted); }

/* 定義列表式資訊（唔加框，避免卡中卡） */
.ui-info-card { margin: 0.1rem 0 0.5rem; }
.ui-info-card .ui-title { font-size: 0.8rem; font-weight: 600; color: var(--text); margin-bottom: 0.15rem; }
.ui-info-card .ui-row {
    display: flex;
    justify-content: space-between;
    gap: 0.75rem;
    font-size: 0.8rem;
    line-height: 1.85;
    color: var(--muted);
    border-top: 1px solid var(--border-soft);
}
.ui-info-card .ui-row b { color: var(--text); font-weight: 500; text-align: right; font-variant-numeric: tabular-nums; }

.ui-footer {
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border-soft);
    max-width: 90ch;
    font-size: 0.78rem;
    line-height: 1.7;
    color: var(--faint);
}
.ui-footer b { color: var(--muted); }
/* 頁腳貼底：內容區最少一個視窗高，頁腳用 margin-top:auto 推到底。
   轉頁／重新計算嗰陣內容暫時清空，頁腳留喺底，唔會彈上頁頭下面。 */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { min-height: calc(100vh - 8rem); }  /* 7.4rem 上下 padding + 少少餘量，短頁唔會多咗條捲軸 */
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(.ui-footer) { margin-top: auto; }
</style>
"""


def use_theme(mode: str) -> bool:
    """令 Streamlit 原生主題（輸入框、表格、彈出選單…）跟 `mode`。回傳 True = 有改動，呼叫方要 st.rerun()。

    原生主題喺每次 script run 開始時連 NewSession 訊息送去前端，所以改完要 rerun 先生效；
    session_state 會保留（唔會清走問卷答案）。
    ponytail: Streamlit 冇公開 API 喺執行期換主題，呢度用內部 `streamlit.config.set_option`，
    而且係全伺服器共用設定——多個分頁揀唔同主題時，每次 run 會自動校正一次（多一次 rerun）。
    升級 Streamlit 後如果失效，退路係 config.toml 嘅 [theme.light] / [theme.dark] + 原生設定選單。
    """
    from streamlit import config as st_config

    t = THEMES[mode]
    wanted = {
        "theme.base": t["base"],
        "theme.primaryColor": t["accent"],
        "theme.backgroundColor": t["bg"],
        "theme.secondaryBackgroundColor": t["surface2"],
        "theme.textColor": t["text"],
        "theme.borderColor": t["border"],
        "theme.sidebar.backgroundColor": t["sidebar"],
        "theme.sidebar.secondaryBackgroundColor": t["surface2"],
        "theme.sidebar.borderColor": t["border_soft"],
    }
    changed = False
    for key, value in wanted.items():
        if st_config.get_option(key) != value:
            st_config.set_option(key, value, "<ui_theme.use_theme>")
            changed = True
    return changed


def inject_css(mode: str = "dark") -> None:
    """注入全域 CSS + 圖表主題（每個 rerun 都會執行，Streamlit 會做去重）。"""
    st.session_state["_ui_note_seq"] = 0
    st.markdown(CSS_TEMPLATE % THEMES[mode], unsafe_allow_html=True)
    apply_chart_theme(mode)


def apply_chart_theme(mode: str = "dark") -> None:
    """matplotlib rcParams + Plotly 預設模板跟主題，令所有圖表同頁面一致。

    ponytail: 用全域 rcParams / pio.templates.default，唔使逐個圖表函數改樣式；
    個別函數寫死嘅語義色（例如 K 線紅綠、買賣點）仍然優先。全域狀態 = 多個分頁同時
    用唔同主題渲染時理論上會互相影響；單機課程原型可接受。
    """
    import matplotlib as mpl
    from cycler import cycler

    t = THEMES[mode]
    mpl.rcParams.update({
        "figure.facecolor": t["surface"],
        "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
        "axes.edgecolor": t["border"],
        "axes.labelcolor": t["muted"],
        "axes.titlecolor": t["text"],
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.prop_cycle": cycler(color=PALETTE),
        "grid.color": t["border"],
        "grid.alpha": 0.6,
        "grid.linewidth": 0.6,
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "text.color": t["text"],
        "legend.labelcolor": t["muted"],
        "legend.frameon": False,
        "font.family": "sans-serif",
        # 跨平台中英字體後備鏈（Windows / macOS / Linux）
        "font.sans-serif": [
            "IBM Plex Sans", "Microsoft JhengHei", "PingFang TC",
            "Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans TC", "DejaVu Sans",
        ],
        "font.size": 9,
        "axes.unicode_minus": False,  # 中文字型冇 U+2212 減號，唔關會顯示成方格
    })

    import plotly.graph_objects as go
    import plotly.io as pio

    name = f"terminal_{mode}"
    if name not in pio.templates:
        pio.templates[name] = go.layout.Template(
            layout=dict(
                paper_bgcolor=t["surface"],
                plot_bgcolor=t["surface"],
                font=dict(family=FONT_STACK, color=t["muted"]),
                title=dict(font=dict(color=t["text"])),
                colorway=PALETTE,
                hoverlabel=dict(bgcolor=t["raised"], bordercolor=t["border"], font=dict(color=t["text"])),
                xaxis=dict(gridcolor=t["border_soft"], zeroline=False),
                yaxis=dict(gridcolor=t["border_soft"], zeroline=False),
            )
        )
    pio.templates.default = ("plotly_dark" if mode == "dark" else "plotly_white") + "+" + name


# ---------------------------------------------------------------------------
# 組件
# ---------------------------------------------------------------------------
_ALLOWED_PILL_KINDS = frozenset({"ok", "warn", "info"})


def page_head(title: str, subtitle_html: str, pills: Sequence[tuple[str, str, str]]) -> None:
    """頁頭：h1 標題 + 說明 + 狀態 chips。pills = (狀態 ok/warn/info, 標籤, 數值)。

    subtitle_html 由呼叫方寫死（非使用者輸入）。冇眉標：標題自己夠份量。
    """
    pill_html = "".join(
        f'<span class="ui-pill {kind if kind in _ALLOWED_PILL_KINDS else "info"}">'
        f'<span class="ui-dot"></span>{escape(label)} <b>{escape(value)}</b></span>'
        for kind, label, value in pills
    )
    st.markdown(
        f'<div class="ui-page-head"><div><h1 class="ui-page-title">{escape(title)}</h1>'
        f'<p class="ui-page-sub">{subtitle_html}</p></div>'
        f'<div class="ui-pills">{pill_html}</div></div>',
        unsafe_allow_html=True,
    )


def sidebar_brand(name: str, sub: str, mark: str = "HK") -> None:
    st.markdown(
        f'<div class="ui-brand"><div class="ui-logo">{escape(mark)}</div>'
        f'<div><div class="ui-brand-name">{escape(name)}</div>'
        f'<div class="ui-brand-sub">{escape(sub)}</div></div></div>',
        unsafe_allow_html=True,
    )


def stepper(steps: Sequence[tuple[str, object]], current: int, done: int) -> None:
    """流程步驟條，每步都撳得：steps = (標籤, st.Page)。current = 而家嗰步（0 起計），done = 已完成步數。

    用 st.page_link 而唔係裸 <a href>：裸連結會成頁重新載入、開新 session，問卷答案就冇晒。
    page_link 冇 key，所以每步包一個 keyed container，CSS 靠 st-key-step_<狀態>_<i> 上樣式；
    序號／✓ 由 CSS counter 畫（page_link 嘅 label 放唔到 HTML）。
    """
    with st.container(key="stepper", horizontal=True, gap=None, vertical_alignment="center"):
        for i, (label, page) in enumerate(steps):
            state = "current" if i == current else ("done" if i < done else "todo")
            with st.container(key=f"step_{state}_{i}", width="content"):
                st.page_link(page, label=label)


def note(text: str, kind: str = "info") -> None:
    """低調提示（取代常駐嘅 st.warning / st.info，避免警告疲勞）。kind = info / caution。

    text 係 Markdown（呼叫方寫死，唔係使用者輸入）。用 keyed container，CSS 靠 st-key-note_* class 上樣式；
    圖示用 Material Symbols，唔用 emoji。
    """
    import hashlib

    safe_kind = "caution" if kind == "caution" else "info"
    icon = ":material/warning:" if safe_kind == "caution" else ":material/info:"
    counter = st.session_state.get("_ui_note_seq", 0) + 1
    st.session_state["_ui_note_seq"] = counter
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).hexdigest()
    with st.container(key=f"note_{safe_kind}_{digest}_{counter}"):
        st.markdown(f"{icon} {text}")


def empty_state(title: str, body: str, cta: tuple[object, str] | None = None) -> None:
    """未完成前置步驟時嘅空狀態。cta = (st.Page, 按鈕文字)：CTA 畫喺虛線框入面、置中。

    一頁最多一個空狀態（key 固定）。
    """
    with st.container(key="empty_state", horizontal_alignment="center"):
        st.markdown(
            f'<div class="ui-empty"><div class="ui-empty-title">{escape(title)}</div>'
            f'<div class="ui-empty-body">{escape(body)}</div></div>',
            unsafe_allow_html=True,
        )
        if cta is not None:
            page, label = cta
            st.page_link(page, label=label, icon=":material/arrow_forward:")


def side_label(text: str) -> None:
    """側邊欄小節標籤（取代 st.header，避免 Streamlit 標題容器高度塌陷）。"""
    st.markdown(f'<div class="ui-side-label">{escape(text)}</div>', unsafe_allow_html=True)


def footer(html_text: str) -> None:
    """頁腳免責聲明（html_text 由呼叫方寫死）。"""
    st.markdown(f'<div class="ui-footer">{html_text}</div>', unsafe_allow_html=True)


def info_card(title: str, rows: Sequence[tuple[str, str]]) -> None:
    """定義列表式資訊（標題 + 標籤 / 數值行）；冇框，放喺卡片入面都唔會變卡中卡。"""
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
    """區塊標題（h2，頁面 h1 之下）。"""
    sub = f'<span class="ui-section-sub">{escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<h2 class="ui-section-title">{escape(title)}{sub}</h2>',
        unsafe_allow_html=True,
    )


def question_label(index: int, text: str) -> None:
    """問卷題號 + 題目（題號有資訊：未作答提示會用 Q1…Q8）。"""
    st.markdown(
        f'<div class="ui-question"><span class="ui-q-index">Q{index}</span>{escape(text)}</div>',
        unsafe_allow_html=True,
    )
