"""港股 Robo-Advisor & Portfolio Optimisation Dashboard
階段 3：風險問卷 → 風險等級 → Markowitz 推薦組合（可選 ML 增強）

運行：
    streamlit run app.py

頁面結構（st.navigation 頂部導航，只會執行目前嗰頁）
--------------------------------------------------------
投資流程（頁頂有步驟條，每頁底有「下一步」連結）：
1. 風險評估：8 題問卷；提交後自動跳去推薦組合。
2. 推薦組合：風險等級、Markowitz 權重、有效前沿、樣本內曲線（可選 ML 增強）。
3. 歷史回測：訓練期（2021–2024）滾動再平衡模擬持倉與交易明細。
4. 2025 實戰回測：固定權重 + BOLL／葛蘭碧訊號，對比恆指，K 線買賣點。
研究工具（唔使先做問卷）：
5. 市場數據：清洗後價格、EDA、K 線。
6. 技術訊號：最新買賣規則動作、三層框架、舊評分制。
未完成問卷時，2–4 頁顯示空狀態 + 去問卷嘅連結。頁面底部固定免責聲明。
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
import volatility as vb

# ML 模式（2026-11-16）：OFF / 收益預測 / 波動率預測。label → 內部 key。
ML_MODE_OFF = "關閉"
ML_MODE_RETURN = "收益預測"
ML_MODE_VOL = "波動率預測"
ML_MODES: dict[str, str] = {ML_MODE_OFF: "off", ML_MODE_RETURN: "return", ML_MODE_VOL: "vol"}

DISCLAIMER = (
    "<b>免責聲明</b>：本應用程式為課程原型（course prototype），僅用於技術示範與學術討論，"
    "<b>不構成任何投資建議、投資要約或買賣推薦</b>。所有價格、收益率與模型輸出均可能延遲、"
    "不完整或包含誤差；歷史數據、樣本內回測與機器學習預測均不代表未來表現。任何實際投資"
    "決策及其風險應由使用者自行判斷並承擔，如有需要請諮詢持牌專業人士。"
)

BACKTEST_NOTE = (
    "**這不是嚴格的 walk-forward 回測**：推薦權重是用「整個樣本期」的歷史數據優化出來的，"
    "再套回同一段歷史價格，存在樣本內前視偏誤（look-ahead bias），實際表現通常會比此曲線差。"
    "此圖只用作說明組合的風險特徵，不能當作未來回報的預測。"
)

st.set_page_config(
    page_title="港股 Robo-Advisor | 階段 3 ML 增強",
    page_icon=":material/donut_large:",
    layout="wide",
)

# 全域主題：黑色 / 白色由側邊欄「介面主題」揀（key="ui_mode"，上一次 run 嘅值喺 session_state）。
# 原生主題改咗要 rerun 一次先生效（見 ui_theme.use_theme）。
# segmented_control 撳返已揀嗰格會變 None：widget 未建立之前將佢還原做上一個選擇，開關列永遠有一邊亮住。
if st.session_state.get("ui_mode") not in ui.MODES:
    st.session_state["ui_mode"] = st.session_state.get("_ui_mode_last", ui.DEFAULT_MODE_LABEL)
st.session_state["_ui_mode_last"] = st.session_state["ui_mode"]
UI_MODE = ui.MODES[st.session_state["ui_mode"]]
if ui.use_theme(UI_MODE):
    st.rerun()
ui.inject_css(UI_MODE)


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


@st.cache_data(show_spinner="正在做波動率 walk-forward 評估…")
def load_vol_forecast(prices: pd.DataFrame) -> "vb.VolForecastResult":
    """快取波動率預測（HAR + RF 對照，10 隻 × walk-forward 約 3–6 秒）。"""
    return vb.predict_volatility(prices, include_rf=True)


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
def _cached_2025_backtest(
    weights, test_prices, initial_capital, fee_rate, rebalance_freq,
    trade_actions=None, max_weight: float | None = None,
):
    """快取 2025 年固定權重回測結果：結果只由（權重、測試價、本金、手續費、再平衡頻率、買賣訊號）決定，
    拖動畫面日期 slider 嗰陣唔使重跑回測，個 slider 先至唔會 lag。
    2026-11-11 起用訊號交易（BOLL + 葛蘭碧）：BUY / ADD 買到目標權重，SELL 減碼 50%，HOLD 唔郁；
    半手規則已經刪除，訊號本身就係觸發條件。

    2026-11-16：新增 `max_weight`（STRONG_BUY 嘅 1.15 倍超配封頂喺風險等級上限之內——
    之前會撞穿，實測保守型 15% 上限去過 17.3%）；手續費固定 $0（使用者決定移除）。
    """
    return bt.run_fixed_weight_rebalance_backtest(
        test_prices, weights,
        initial_capital=initial_capital, fee_rate=fee_rate,
        rebalance_freq=rebalance_freq,
        trade_actions=trade_actions,
        max_weight=max_weight,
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
    ml_mode: str = "off"       # "off" / "return" / "vol"


# ---------------------------------------------------------------------------
# 頁面骨架：頁面註冊表、共用數據、頁頭、空狀態、下一步
# ---------------------------------------------------------------------------
FLOW_STEPS = ["風險評估", "推薦組合", "歷史回測", "2025 實戰回測"]
PAGES: dict[str, st.Page] = {}  # main() 每次 run 重新填：key → st.Page
CTX: dict = {}                  # main() 每次 run 重新填：cfg / data / prices / returns / mean_returns / cov_matrix
MA_OPTIONS = ["MA5", "MA10", "MA20", "MA30", "MA60", "MA120", "MA250"]


def page_header(title: str, subtitle_html: str, step: int | None = None) -> None:
    """每頁頂部：標題 + 全域狀態 pills；投資流程頁再加步驟條。subtitle_html 由呼叫方寫死。"""
    cfg, data, prices = CTX["cfg"], CTX["data"], CTX["prices"]
    profile_key = st.session_state.get("risk_profile_key")
    source_label = {"json": "本地 JSON（yfinance）", "yfinance": "yfinance 即時"}.get(data.source, "模擬數據")
    ui.page_head(
        title,
        subtitle_html,
        [
            ("warn" if data.is_simulated else "ok", "數據", source_label),
            ("info", "訓練期", f"{cfg.start[:4]}–{cfg.end[:4]}"),
            ("info", "標的", str(prices.shape[1])),
            ("ok" if cfg.use_ml else "warn", "ML", "ON" if cfg.use_ml else "OFF"),
            ("ok" if profile_key else "warn", "風險等級",
             rp.profile_from_key(profile_key).name.split("（")[0] if profile_key else "未評估"),
            ("info", "漲跌色", "紅升綠跌"),
        ],
    )
    if step is not None:
        ui.stepper(FLOW_STEPS, current=step, done=1 if st.session_state.get("assessment_done") else 0)
    render_data_source_banner(data)


def require_profile(what: str) -> rp.RiskProfile | None:
    """流程頁嘅前置條件：未做問卷就顯示空狀態 + 去問卷嘅連結。"""
    if st.session_state.get("assessment_done"):
        return rp.profile_from_key(st.session_state["risk_profile_key"])
    ui.empty_state("先完成風險評估", f"{what}要用你嘅風險等級計算。8 條問題，大約 1 分鐘。")
    _, mid, _ = st.columns([1, 1, 1])
    mid.page_link(PAGES["assess"], label="開始風險評估", icon=":material/arrow_forward:", width="stretch")
    return None


def next_step(key: str, label: str) -> None:
    st.divider()
    st.page_link(PAGES[key], label=label, icon=":material/arrow_forward:")


def kpis(items: list[tuple], per_row: int = 4) -> None:
    """一排排 st.metric；item = (label, value)、(label, value, delta) 或 (label, value, delta, delta_color)。

    升跌色預設 "inverse"：港股慣例紅升綠跌，同 K 線圖一致（呢個 dashboard 嘅招牌細節）。
    卡片一樣高：包喺 keyed container（kpis_d_* = 組入面有升跌行，所有卡都預留嗰行；kpis_n_* = 冇），
    CSS 見 ui_theme「KPI 一樣高」。
    """
    has_delta = any(len(item) > 2 and item[2] is not None for item in items)
    # 2026-11-16 修：舊版 key 只由「標籤組合」hash 出嚟，同一頁如果出現兩組相同標籤
    # （例如推薦組合頁一次過畫「ML off」同「HAR vol」兩個版本）就會撞
    # `StreamlitDuplicateElementKey` 而整個頁面爆掉。加一個每次 run 遞增的序號，
    # 保證同一 run 內 key 唯一（同一 run 內 element 本來就唔應該重用 key）。
    if "kpis_seq" not in st.session_state:
        st.session_state["kpis_seq"] = 0
    st.session_state["kpis_seq"] += 1
    key = (f"kpis_{'d' if has_delta else 'n'}_"
           f"{abs(hash(tuple(str(item[0]) for item in items))) % 10**10}_"
           f"{st.session_state['kpis_seq']}")
    with st.container(key=key):
        for i in range(0, len(items), per_row):
            cols = st.columns(per_row)
            for col, item in zip(cols, items[i:i + per_row]):
                label, value, delta, color = (*item, *(None, "inverse")[len(item) - 2:])
                col.metric(label, value, delta, delta_color=color)


def get_ml_predictions() -> ml.MLPredictions | None:
    """只有揀「收益預測」而且已提交問卷先訓練（RF 要幾秒；有快取）。"""
    if CTX["cfg"].use_ml and st.session_state.get("assessment_done"):
        return load_ml_predictions(CTX["prices"])
    return None


def get_vol_forecast() -> "vb.VolForecastResult | None":
    """波動率預測（HAR-RV）。揀「波動率預測」模式先跑（walk-forward 評估要幾秒，有快取）。"""
    if CTX["cfg"].ml_mode == "vol":
        return load_vol_forecast(CTX["prices"])
    return None


def render_trade_table(
    trades: pd.DataFrame,
    *,
    key: str,
    tickers: list[str],
    start: str,
    end: str,
    date_only: bool,
    style_rows: bool,
) -> None:
    """交易記錄：日期 / 資產 / 方向篩選 + 表格 + 小計（歷史回測同 2025 回測共用）。"""
    f1, f2, f3, f4 = st.columns([1.0, 1.0, 1.5, 1.0])
    start_filter = f1.date_input("開始日期", value=pd.to_datetime(start).date(), key=f"{key}_start_filter")
    end_filter = f2.date_input("結束日期", value=pd.to_datetime(end).date(), key=f"{key}_end_filter")
    ticker_filter = f3.multiselect(
        "資產", options=tickers, default=[], key=f"{key}_ticker_filter",
        format_func=lambda t: f"{t} {du.ASSET_UNIVERSE.get(t, '')}".strip(), placeholder="全部資產",
    )
    side_filter = f4.multiselect("方向", options=["BUY", "SELL"], default=[], key=f"{key}_side_filter",
                                 placeholder="全部方向")
    filtered = bt.filter_trades(
        trades, start=start_filter.isoformat(), end=end_filter.isoformat(),
        tickers=ticker_filter or None, sides=side_filter or None,
    )
    if filtered.empty:
        st.info("沒有符合篩選條件的交易記錄。")
        return
    display = filtered.rename(columns=bt.trade_display_columns())
    if date_only:
        display["日期"] = pd.to_datetime(display["日期"]).dt.strftime("%Y-%m-%d")
    formats = {"價格": "{:,.3f}" if date_only else "{:,.2f}", "股數": "{:,.0f}", "成交金額": "{:,.2f}", "手續費": "{:,.2f}"}
    styler = display.style.format({k: v for k, v in formats.items() if k in display.columns})
    if style_rows:
        styler = styler.apply(_trade_row_background, axis=1)
    st.dataframe(styler, hide_index=True, height=420)
    fee_text = f"、手續費 {float(filtered['fee'].sum()):,.2f} HKD" if "fee" in filtered.columns else ""
    st.caption(
        f"符合條件 {len(filtered)} 筆（全部 {len(trades)} 筆）；"
        f"成交金額合計 {float(filtered['amount'].sum()):,.2f} HKD{fee_text}。"
    )


def kline_controls(prefix: str, tickers: list[str], periods: list[str], default_period: str):
    """K 線圖控制列（市場數據頁同 2025 回測頁共用）。回傳 (股票, 週期, 均線, BOLL, MACD)。"""
    c1, c2 = st.columns([1, 1.5])
    ticker = c1.selectbox("股票", options=tickers, index=0, key=f"{prefix}_ticker",
                          format_func=lambda c: f"{c} {du.ASSET_UNIVERSE.get(c, '')}")
    with c2:
        freq = st.segmented_control("週期", periods, default=default_period, key=f"{prefix}_freq") or default_period
    c3, c4, c5 = st.columns([3, 1, 1], vertical_alignment="bottom")
    with c3:
        mas = st.pills("均線", MA_OPTIONS, selection_mode="multi", default=["MA5", "MA10", "MA20"], key=f"{prefix}_ma")
    boll = c4.toggle("BOLL (20, 2σ)", value=False, key=f"{prefix}_boll")
    macd = c5.toggle("MACD (12, 26, 9)", value=False, key=f"{prefix}_macd")
    return ticker, freq, tuple(mas or ()), boll, macd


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
        ui.sidebar_brand("HK Robo-Advisor", "COM3115 · FinTech Project")
        st.segmented_control("介面主題", list(ui.MODES), key="ui_mode", width="stretch")

        ui.side_label("數據與模型")
        force_mock = st.checkbox(
            "強制使用模擬數據（Mock）",
            value=False,
            help="勾選後完全不下載網絡數據，改用固定隨機種子（seed=42）生成的模擬價格。",
        )
        # 2026-11-16：ML 由「單一 checkbox」改為三個模式。
        # 收益預測版保留（誠實報告 R² −0.07），新增波動率預測版（walk-forward R² +0.04，勝 naive）。
        ml_mode_label = st.segmented_control(
            "ML 模式",
            list(ML_MODES),
            default=st.session_state.get("_ml_mode_last", ML_MODE_OFF),
            key="ml_mode",
            width="stretch",
            help="OFF：只用歷史平均收益。\n"
                 "收益預測：RandomForest 預測未來 5 日收益（×50 年化）當 μ——實測樣本外 R² −0.07。\n"
                 "波動率預測：HAR-RV 預測未來 5 日波動，重組協方差矩陣——walk-forward R² +0.04（勝 naive）。",
        ) or st.session_state.get("_ml_mode_last", ML_MODE_OFF)
        st.session_state["_ml_mode_last"] = ml_mode_label
        ml_mode = ML_MODES[ml_mode_label]
        use_ml = ml_mode == "return"
        if ml_mode == "return":
            st.caption(":material/warning: 收益 ML 樣本外 R² 為負（−0.07），只作對照，不建議用來落單。")
        elif ml_mode == "vol":
            st.caption(":material/check_circle: 波動率 ML 有真實樣本外預測力（R² +0.04，QLIKE 勝 naive 8/10）。")

        if st.session_state.get("assessment_done"):
            profile = rp.profile_from_key(st.session_state["risk_profile_key"])
            ui.side_label("我的風險等級")
            ui.info_card(
                profile.name,
                [
                    ("目標函數", po.OBJECTIVE_LABELS.get(profile.objective, profile.objective)),
                    ("單資產上限", f"{profile.max_weight:.0%}"),
                ],
            )
            if st.button("重新填寫風險問卷", icon=":material/restart_alt:", width="stretch"):
                reset_assessment()
                st.switch_page(PAGES["assess"])

        # V2: 日期 / 資金 / 再平衡已鎖定（2026-11-11 使用者鎖定），只顯示唔可以改，所以收埋喺 expander。
        # 訓練期 2020-01-01 → 2024-12-31，2025 年只作測試（見 backtest_2025.py）。
        ui.side_label("模擬假設")
        with st.expander("已鎖定嘅設定", icon=":material/lock:"):
            ui.info_card(
                "數據期間",
                [
                    ("起始日期", du.DEFAULT_START),
                    ("結束日期", du.DEFAULT_END),
                    ("2025 年數據", "只作樣本外測試"),
                ],
            )
            ui.info_card(
                "交易模擬",
                [
                    ("初始資金", "HK$1,000,000"),
                    ("再平衡", "每日（收市檢查）"),
                    ("手續費", "$0（唔計交易成本）"),
                    ("交易觸發", "BOLL + 葛蘭碧訊號"),
                    ("2025 回測成交時點", "開市首個小時 bar（每交易日最多一次）"),
                ],
            )

        if st.button("清除快取並重新下載", icon=":material/refresh:", width="stretch", type="tertiary"):
            st.cache_data.clear()
            st.rerun()

    return SidebarConfig(
        start=du.DEFAULT_START,
        end=du.DEFAULT_END,
        force_mock=force_mock,
        use_ml=use_ml,
        ml_mode=ml_mode,
        rebalance_freq="D",  # 2026-11-11 使用者鎖定：每日再平衡
        fee_rate=0.0,  # 2026-11-16 使用者決定：唔計手續費
        initial_capital=1_000_000.0,  # 2026-11-11 使用者鎖定：HK$1,000,000
    )


# ---------------------------------------------------------------------------
# 數據來源提示
# ---------------------------------------------------------------------------
def render_data_source_banner(data: du.MarketData) -> None:
    if data.is_simulated:
        st.warning(
            "**目前顯示的是模擬數據（Simulated / Mock Data），不是真實市場價格。** "
            "所有圖表、權重與指標僅用於驗證程式邏輯，不能解讀為任何真實回報。",
            icon=":material/warning:",
        )
    if data.source != "json":  # JSON 嘅來源說明放喺「市場數據」頁；其他來源可能帶警告，照顯示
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
    with st.form("risk_questionnaire"):
        # 兩題一行 + 橫向 radio + 問題卡片：把原本 8 條長垂直表單壓縮成 4 行。
        for row_start in range(0, len(rp.QUESTIONS), 2):
            columns = st.columns(2, gap="medium")
            row = range(row_start, min(row_start + 2, len(rp.QUESTIONS)))
            for column, question_index in zip(columns, row):
                question = rp.QUESTIONS[question_index]
                with column, st.container(border=True, key=f"qcard_{question_index + 1}"):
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

        submitted = st.form_submit_button("提交問卷並生成推薦組合", type="primary", icon=":material/check:")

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
    st.switch_page(PAGES["portfolio"])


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
    ui.section("ML 預測收益增強", "RandomForest")
    st.caption(
        "特徵：lag returns 1/2/3/5/10/20、MA5/MA20 比率、20 日滾動波動、RSI14；"
        "target：未來 5 日收益（shift(-5)）；模型：RandomForestRegressor"
        f"(n_estimators={ml.N_ESTIMATORS}, max_depth={ml.MAX_DEPTH}, "
        f"random_state={ml.RANDOM_STATE})；按時間 80/20 切分訓練／測試（不 shuffle）；"
        f"年化換算：pred_5d × {du.TRADING_DAYS}/{predictions.horizon} = ×{ml.ANNUALISE_FACTOR:.0f}。"
    )

    if predictions.has_fallback:
        st.warning(
            f"**Fallback**：以下 {len(predictions.fallback)} 隻股票樣本不足或訓練失敗，"
            "已回退到歷史年化平均收益（表格中 ML 年化預測 = 歷史值）："
            + "、".join(predictions.fallback),
            icon=":material/warning:",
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

    with st.expander("每隻股票的預測診斷（5 日收益尺度）", icon=":material/biotech:"):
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

    with st.expander("特徵重要性（所有股票的平均）", icon=":material/bar_chart:"):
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

    ui.note(
        "**ML 僅作課程原型**：日線技術特徵對 5 日收益的解釋力通常極低（測試集 R² 常接近 0 或為負），"
        "5 日預測 × 50 的年化近似會同時放大噪聲；同一模型在不同時間窗口可能給出方向相反的預測。"
        "ML 版組合的「預期收益」只是模型輸出，不代表能實現的回報，**不構成任何投資建議**。",
        "caution",
    )


def render_result(
    returns: pd.DataFrame,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    ml_predictions: ml.MLPredictions | None = None,
    vol_forecast: "vb.VolForecastResult | None" = None,
) -> None:
    # V2: 分數只係內部用，唔顯示。用家只會見到風險等級、目標函數同單資產上限。
    profile = rp.profile_from_key(st.session_state["risk_profile_key"])
    using_ml = ml_predictions is not None
    expected_returns = ml_predictions.annual_returns if using_ml else mean_returns

    # 2026-11-16：波動率 ML 模式——只換 Σ（相關性保留歷史，波動用 HAR 預測值），
    # μ 仍用歷史平均。這樣「改動可歸因」：回報差完全來自風險估計，唔會同收益預測混在一起。
    used_cov = cov_matrix
    if vol_forecast is not None:
        used_cov = vb.covariance_from_vol(cov_matrix, vol_forecast.forecast)

    result = po.optimize_portfolio(
        expected_returns,
        used_cov,
        objective=profile.objective,
        max_weight=profile.max_weight,
        risk_free=du.RISK_FREE_RATE,
    )
    performance = result.performance
    mdd = po.portfolio_max_drawdown(returns, result.weights)
    sharpe_text = f"{performance['sharpe']:.2f}" if np.isfinite(performance["sharpe"]) else "N/A"

    # --- 風險等級卡 ---
    with st.container(border=True):
        left, right = st.columns([2.3, 1], vertical_alignment="center")
        with left:
            ui.section(profile.name, "你的風險等級")
            st.markdown(f"**{profile.headline}**")
            st.markdown(profile.strategy)
            st.caption(f":material/flag: {profile.risk_note}")
        with right:
            ui.info_card(
                "優化設定",
                [
                    ("目標函數", po.OBJECTIVE_LABELS.get(profile.objective, profile.objective)),
                    ("單資產上限", f"{profile.max_weight:.0%}"),
                    ("收益估計", "ML（RandomForest）" if using_ml else "歷史年化平均"),
                    ("風險估計", "HAR 預測波動（ML）" if vol_forecast is not None else "歷史協方差"),
                ],
            )

    if using_ml:
        ui.note(
            "目前使用 **ML 預測收益（RandomForest）** 作為 Markowitz 的 expected returns；"
            "協方差矩陣仍用歷史日收益率估計。取消側邊欄勾選即可切回歷史平均收益版本。"
        )
    if vol_forecast is not None:
        _pf = vb.portfolio_forecast_vol(result.weights, used_cov)
        ui.note(
            f"目前使用 **HAR-RV 預測波動**重組協方差矩陣（Σ = D R D，R 用歷史相關性、"
            f"D 用未來 5 日波動預測）。組合預測年化波動 **{_pf:.2%}**，"
            f"歷史協方差版本係 {performance['annual_volatility']:.2%}。\n\n"
            f"walk-forward 樣本外：HAR 平均 R² {vol_forecast.oos_mean_r2:+.3f}"
            f"（naive {vol_forecast.oos_mean_r2_naive:+.3f}），"
            f"QLIKE 勝 naive {vol_forecast.beats_naive_count}/{vol_forecast.n_tickers} 隻。"
            f"μ 冇改——仍然係歷史平均，所以回報差異完全來自風險估計。"
        )
    for note in result.notes:
        st.warning(note)

    # --- 組合指標 ---
    ui.section("組合指標", "樣本內 · 2020–2024")
    kpis([
        ("預期年化收益", f"{performance['annual_return']:.2%}"),
        ("年化波動", f"{performance['annual_volatility']:.2%}"),
        ("Sharpe", sharpe_text),
        ("樣本內最大回撤", f"{mdd:.2%}"),
    ])
    st.caption(
        ("「預期年化收益」= 各資產 **ML 預測年化收益** × 推薦權重；" if using_ml
         else "「預期年化收益」= 各資產歷史年化平均收益 × 推薦權重；")
        + f"Sharpe = (預期收益 − 無風險利率 {du.RISK_FREE_RATE:.0%}) ÷ 年化波動；"
        "「樣本內最大回撤」= 以固定權重回溯同一段歷史價格的最大淨值跌幅，屬樣本內數字。"
    )

    # --- 權重 ---
    left, right = st.columns([1.15, 1.0])
    with left, st.container(border=True):
        held = int((result.weights > 1e-4).sum())
        ui.section("推薦權重", f"{held} 隻持倉")
        table = po.weights_table(result.weights, expected_returns, cov_matrix)
        st.dataframe(
            table.style.format({"權重": "{:.2%}", "年化預期收益": "{:.2%}", "年化波動": "{:.2%}"}),
            height=360,
        )
        st.caption(
            f"權重合計 = {result.weights.sum():.6f}（約束：和 = 1、不做空、單資產 ≤ "
            f"{result.effective_max_weight:.0%}）；表中只列出權重 > 0.01% 的標的。"
        )
    with right, st.container(border=True):
        ui.section("權重分佈")
        fig = pcharts.weight_pie_chart(
            result.weights, title=f"Recommended weights — {profile.key} profile"
        )
        st.pyplot(fig)
        plt.close(fig)

    if using_ml:
        with st.container(border=True, key="card_ml"):
            render_ml_section(ml_predictions, mean_returns, cov_matrix, profile)

    # --- 有效前沿 ---
    with st.container(border=True):
        ui.section("有效前沿", "Efficient Frontier")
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

        with st.expander("三個關鍵點的權重對照", icon=":material/table_chart:"):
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

    # --- 樣本內累計曲線 ---
    with st.container(border=True):
        ui.section("樣本內累計曲線", "固定權重 · 非 walk-forward")
        curves = po.comparison_curve_set(returns, result.weights)
        nav = po.cumulative_curve(returns, result.weights)
        fig = pcharts.cumulative_curve_chart(
            curves,
            title="In-sample cumulative value — recommended vs equal weight (start = 100)",
            note="Fixed weights over the whole sample; NOT a walk-forward backtest",
        )
        st.pyplot(fig)
        plt.close(fig)
        ui.note(BACKTEST_NOTE, "caution")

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

    with st.expander("優化細節與約束檢查", icon=":material/tune:"):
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


# ---------------------------------------------------------------------------
# 3) 投資記錄：模擬持倉與交易明細
# ---------------------------------------------------------------------------
def _trade_row_background(row):
    """交易記錄表行底色：BUY 綠底、SELL 紅底（用家 2026-11-12 要求）。
    用喺 st.dataframe 嘅 Styler.apply（axis=1），row 係改咗中文表頭之後嘅行，
    「方向」欄係 BUY／SELL。底色 / 字色跟介面主題（ui_theme.THEMES 嘅 buy_row / sell_row）。"""
    side = str(row.get("方向", "")).upper()
    if side == "BUY":
        return [ui.THEMES[UI_MODE]["buy_row"]] * len(row)
    if side == "SELL":
        return [ui.THEMES[UI_MODE]["sell_row"]] * len(row)
    return [""] * len(row)


def render_2025_backtest(
    profile: rp.RiskProfile,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    ml_predictions: ml.MLPredictions | None,
    config: SidebarConfig,
) -> None:
    """2025 年樣本外回測頁：回測區間固定 2025-01-01 → 2025-12-31。

    點解要獨立一頁：「歷史回測」頁嘅回測只係用訓練期價格
    (2020-01-01 → 2024-12-31，實際 2021-07-07 → 2024-12-31) 跑，冇 2025 年交易。
    呢頁先至係真正跑 2025 年：權重由訓練期計出，成個 2025 年都唔變，
    再平衡頻率可以揀每日（每個交易日收市）或者每小時（每個小時 bar 都檢查一次）；
    買賣由 BOLL + 葛蘭碧八大法則訊號觸發。2025 年價格只用嚟成交、計市值同決定買賣股數，
    唔會用嚟重新計權重。
    """
    freq_label = st.segmented_control(
        "再平衡頻率",
        ["每日", "每小時"],
        default="每日",
        key="bt2025_freq",
        help="每日：每個交易日收市 (15:30) 檢查一次訊號。每小時：每個小時 bar 都檢查一次，"
        "但同一隻股票同一個交易日只會執行一次動作（訊號係日線級，唔會重複減碼）。",
    ) or "每日"
    freq = "H" if freq_label == "每小時" else "D"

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

    # 買賣訊號（BOLL + 葛蘭碧）：用成段歷史計指標，切返 2025 年嗰段；半手規則已經刪除。
    trade_actions = _cached_trade_actions_2025(config.force_mock)
    # 2026-11-16：STRONG_BUY 嘅 1.15 倍超配封頂喺風險等級上限之內（之前會撞穿）。
    result = _cached_2025_backtest(
        result_opt.weights, test_prices,
        initial_capital=config.initial_capital, fee_rate=config.fee_rate,
        rebalance_freq=freq,
        trade_actions=trade_actions,
        max_weight=profile.max_weight,
    )
    # 對照組（2026-11-16 新增）：等權重 1/N，同一組成本假設。沒有這個基準，
    # 「跑贏恆指」看起來像選股能力，其實 2025 年 1/N 有 +50.7%，多數風險等級都跑輸它。
    _n = len(test_prices.columns)
    _eq_weights = pd.Series([1.0 / _n] * _n, index=test_prices.columns)
    result_1n = _cached_2025_backtest(
        _eq_weights, test_prices,
        initial_capital=config.initial_capital, fee_rate=config.fee_rate,
        rebalance_freq=freq,
        trade_actions=None,          # 1/N 基準用固定權重再平衡，唔用訊號
        max_weight=None,
    )
    eq_ret = float(result_1n.metrics["total_return"])
    metrics = result.metrics
    try:
        hsi = du.load_hsi_prices()
        hsi_ret = float(hsi.iloc[-1] / hsi.iloc[0] - 1.0)
    except Exception as exc:  # noqa: BLE001 - 恆指攞唔到就退返舊嘅 HKD 圖
        hsi, hsi_ret = None, None
        hsi_error = f"{type(exc).__name__}: {exc}"
    # 恆指總回報代理（2800.HK 調整價）：^HSI 係價格指數、組合係含息價，直接比會高估組合 4–5pp。
    try:
        hsi_tr = du.load_hsi_total_prices()
        hsi_tr_ret = float(hsi_tr.iloc[-1] / hsi_tr.iloc[0] - 1.0)
    except Exception:  # noqa: BLE001
        hsi_tr, hsi_tr_ret = None, None

    sharpe = metrics.get("sharpe")
    vol = metrics.get("annualized_volatility")
    vol_text = f"{vol:.2%}" if vol is not None and vol == vol else "N/A"
    port_ret = metrics["total_return"]
    kpis([
        ("期末總市值", f"{metrics['final_value']:,.0f} HKD", f"{port_ret:+.2%}"),
        ("對比恆指（價格）", f"{(port_ret - hsi_ret) * 100:+.1f} pp" if hsi_ret is not None else "N/A",
         f"^HSI {hsi_ret:+.2%}" if hsi_ret is not None else None, "off"),
        ("對比恆指（總回報）", f"{(port_ret - hsi_tr_ret) * 100:+.1f} pp" if hsi_tr_ret is not None else "N/A",
         f"2800.HK {hsi_tr_ret:+.2%}" if hsi_tr_ret is not None else None, "off"),
        ("對比等權重 1/N", f"{(port_ret - eq_ret) * 100:+.1f} pp", f"1/N {eq_ret:+.2%}", "off"),
        ("最大回撤", f"{metrics['max_drawdown']:.2%}"),
        ("回測 Sharpe (rf=3%)", f"{sharpe:.2f}" if sharpe is not None and sharpe == sharpe else "N/A"),
    ])
    st.caption(
        f"期初資金 {metrics['initial_capital']:,.0f} HKD；"
        f"回測區間 {metrics['start_date']} → {metrics['end_date']}（{metrics['trading_days']} 個交易日），"
        f"{metrics['rebalance_count']} 次再平衡，交易 {metrics['trade_count']} 筆"
        f"（買 {metrics['buy_count']} / 賣 {metrics['sell_count']}），"
        f"手續費 {metrics['total_fees']:,.2f} HKD（$0 假設，見下）；"
        f"年化波動 {vol_text}。"
    )
    st.warning(
        "**手續費設定為 $0，數字會高估真實回報。**這是刻意的簡化假設（組別決定）。",
        icon=":material/payments:",
    )
    if hsi_tr_ret is not None and hsi_ret is not None:
        st.caption(
            f"兩個恆指基準：**^HSI {hsi_ret:+.2%}** 係價格指數（唔計股息），"
            f"**2800.HK 調整價 {hsi_tr_ret:+.2%}** 係總回報代理（含股息再投資，同本組合嘅 auto_adjust 價格可比）。"
            f"兩者差 {abs(hsi_tr_ret - hsi_ret) * 100:.1f}pp 就係恆指成分股股息率——"
            f"用價格指數比較會白送組合嗰 4–5pp。"
            f"等權重 1/N 基準（唔用訊號）係 {eq_ret:+.2%}；組合 {port_ret:+.2%}，"
            f"{'跑贏' if port_ret >= eq_ret else '跑輸'} 1/N {abs(port_ret - eq_ret) * 100:.1f}pp。"
        )

    with st.expander("回測規則與假設", icon=":material/menu_book:"):
        st.markdown(
            "回測區間已鎖定 **2025-01-01 → 2025-12-31**，**用小時數據** "
            "（每交易日約 7 個小時 bar）。"
            "權重由訓練期日線 (2020-01-01 → 2024-12-31) 計出，成個 2025 年都唔變；"
            "買賣由 **BOLL 布林線 + 葛蘭碧八大法則** 訊號觸發（已加量能確認與市場狀態路由）："
            "STRONG_BUY 買到目標權重 × 1.15（**但唔會超過風險等級嘅單一資產上限**）、"
            "BUY／ADD 買到目標權重、SELL **減碼 50%**、HOLD 唔郁。"
            "**訊號會滯後一日執行**（t 日收市計出、t+1 日先落單），避免用當日收市價喺日內偷跑；"
            "同一隻股票同一個交易日只執行一次動作。"
            "訊號本身就係觸發條件，半手規則已經刪除；"
            "2025 年數據絕對唔用嚟訓練，亦唔會用嚟重新計權重。"
            "小時線已用日線調整價校正股息，否則回報會低估約 6 個百分點。"
            "假設全部資金買股票（唔主動揸現金）。"
        )
        # 2026-11-16：文案修正。舊版寫「每個小時 bar 都檢查一次」，實際量測 142 筆交易裡面
        # 133 筆喺開市第一個小時 bar（UTC 01:00 = HK 09:30）成交，得 1 筆喺 05:00——
        # 因為 executed_day 去重 + 訊號係日線級，每個交易日實際只會成交一次。
        # 所以「每小時」真正嘅分別係「成交時點」（開市 vs 收市），唔係「檢查頻率」。
        st.caption(
            "**每小時模式**：訊號仍然係日線級，每個交易日只會執行一次，成交時點係開市第一個小時 bar"
            "（HK 09:30）。實測 2025 年 142 筆交易有 133 筆喺 09:30 成交。與「每日」嘅分別純粹係成交時點"
            "（開市 vs 收市 15:30），唔係檢查頻率——亦因此兩個模式回報只差 0.5–1.7pp。"
            if freq == "H" else
            "**每日模式**：每個交易日收市（15:30）檢查一次訊號，有訊號先落單。"
        )
        st.caption(f"小時數據：{len(test_prices)} 個小時 bar，{test_data.start} → {test_data.end}。")
        st.caption(
            "數字係整手再平衡版本：買賣以手為單位 (例如 1 手匯豐約 HK$47,000，佔組合約 47%)，"
            "所以實際權重同目標權重嘅偏差可以係幾個百分點，同 `backtest_2025.py` 嘅分數權重版會有明顯差異。"
        )

    # --- 組合 vs 恆指 ---
    with st.container(border=True):
        ui.section("組合 vs 恆生指數", "2025 年 · 由 0% 起計")
        if hsi is None:
            st.warning(f"恆指數據載入失敗（{hsi_error}），暫時只顯示組合市值。")
            fig = pcharts.portfolio_value_chart(result.daily_portfolio)
            st.pyplot(fig)
            plt.close(fig)
        else:
            view = st.segmented_control(
                "檢視", ["全年走勢", "逐日動畫"], default="全年走勢", key="vs_hsi_view",
                label_visibility="collapsed",
            ) or "全年走勢"
            if view == "全年走勢":
                fig = pcharts.portfolio_vs_hsi_chart(result.daily_portfolio, hsi)
                st.pyplot(fig)
                plt.close(fig)
            else:
                # 每日收市日期（交易日先有，唔係日曆日）；slider 預設第一日（2025-01-02），圖一開只係起點，
                # 撳 ▶ 先會由頭播到尾
                anim_dates = pd.to_datetime(
                    result.daily_portfolio.groupby(result.daily_portfolio.index.date).last().index
                )
                sel_date = st.select_slider(
                    "日期（圖會畫到嗰日為止）",
                    options=[d.date() for d in anim_dates],
                    value=anim_dates[0].date(),
                    format_func=lambda d: d.strftime("%Y-%m-%d"),
                    key="vs_hsi_anim_date",
                )
                initial_idx = int(anim_dates.get_indexer([pd.to_datetime(sel_date)])[0])
                st.plotly_chart(
                    pcharts.portfolio_vs_hsi_animated(result.daily_portfolio, hsi, initial_index=initial_idx),
                    width="stretch",
                )
                st.caption("撳右上角 ▶ 播放／⏸ 暫停（再撳 ▶ 由暫停嗰日繼續）／↺ 由頭播；全年播完約 10 秒。")
            diff_pp = (port_ret - hsi_ret) * 100
            verdict = (
                f"**組合跑贏恆指 {diff_pp:.1f} 個百分點**" if diff_pp >= 0
                else f"**恆指跑贏組合 {abs(diff_pp):.1f} 個百分點**"
            )
            st.caption(
                f"2025 年全年：組合 {port_ret:+.2%}，恆指 {hsi_ret:+.2%}，{verdict}。"
                "Y 軸唔鎖死 0%，因為 2025 年 4 月組合同恆指都跌穿過 0%。恆指數據嚟自 yfinance ^HSI"
                "（2025-01-02 收 19,623.32 → 2025-12-31 收 25,630.54），已存喺 data/hsi_2025.json。"
            )

    # --- 交易記錄 ---
    trades = result.trade_records.copy()
    # 手續費欄：費率鎖定 0，成欄都係 0.00，冇資訊，所以隱藏。
    if float(trades["fee"].sum() if not trades.empty else 0.0) == 0.0:
        trades = trades.drop(columns=["fee"], errors="ignore")
    else:
        trades["fee"] = trades["fee"].round(2)
    # 買賣原因（2026-11-12 新增）：每單交易對返嗰日（已滯後）嘅訊號原因，顯示喺「觸發訊號」欄。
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
    with st.container(border=True):
        ui.section("交易記錄", f"{len(trades)} 筆 · 可篩選")
        if trades.empty:
            st.info("2025 年回測期間沒有產生任何交易。")
        else:
            st.caption("買賣由 BOLL + 葛蘭碧訊號觸發，冇訊號嗰日唔會有交易記錄；「觸發訊號」欄係嗰單交易嘅原因。")
            render_trade_table(
                trades, key="trade2025", tickers=list(test_prices.columns),
                start=metrics["start_date"], end=metrics["end_date"], date_only=False, style_rows=True,
            )
            st.download_button(
                "2025 年交易記錄 CSV",
                data=trades.to_csv(index=False).encode("utf-8-sig"),
                file_name="trade_records_2025.csv",
                mime="text/csv",
                icon=":material/download:",
            )

    # --- K 線圖 + 買賣點（只顯示 2025-01-01 → 2025-12-31）---
    with st.container(border=True):
        ui.section("K 線圖 + 買賣點", "2025 年")
        # 股票下拉按代碼升序；只列出 2025 年有交易嘅股票（一單交易都冇就列出全部）。
        _traded = set(trades["ticker"]) if not trades.empty else set()
        k_options = sorted(t for t in test_prices.columns if t in _traded) or sorted(test_prices.columns)
        k25_ticker, k25_freq, k25_mas, k25_boll, k25_macd = kline_controls(
            "kline2025", k_options, ["小時K", "日K", "周K", "月K", "季K", "年K"], "日K",
        )
        try:
            if k25_freq == "小時K":
                ohlc25_res = _load_ohlc_hourly(k25_ticker, config.force_mock)
            else:
                ohlc25 = _load_ohlc(k25_ticker, config.force_mock)
                ohlc25_res = du.resample_ohlc(ohlc25, {"日K": "D", "周K": "W", "月K": "ME", "季K": "QE", "年K": "YE"}[k25_freq])
            k_view = st.segmented_control(
                "檢視", ["靜態圖", "逐日動畫"], default="靜態圖", key="kline2025_view",
                label_visibility="collapsed",
            ) or "靜態圖"
            n_bs = int((trades["ticker"] == k25_ticker).sum()) if not trades.empty else 0
            if k_view == "靜態圖":
                st.plotly_chart(
                    eda.kline_figure(
                        ohlc25_res, k25_ticker, freq_label=k25_freq,
                        name=du.ASSET_UNIVERSE.get(k25_ticker, ""),
                        mas=k25_mas, show_boll=k25_boll, show_macd=k25_macd,
                        trades=trades, display_from="2025-01-01", display_to="2025-12-31",
                    ),
                    width="stretch",
                )
                disp25 = ohlc25_res[(ohlc25_res.index >= "2025-01-01") & (ohlc25_res.index < "2026-01-01")]
                st.caption(
                    f"{k25_freq}共 {len(disp25)} 支蠟燭，{k25_ticker} 喺 2025 年有 {n_bs} 單交易。"
                    "升 = 紅、跌 = 綠；B = 買入、S = 賣出（滑鼠移上去睇股數同成交價）。"
                )
            else:
                anim_frame_dates = eda.kline_frame_dates(ohlc25_res, display_from="2025-01-01", display_to="2025-12-31")
                sel_anim_date = st.select_slider(
                    "日期（K 線會畫到嗰日為止）",
                    options=anim_frame_dates,
                    value=anim_frame_dates[0],
                    format_func=lambda d: d.strftime("%Y-%m-%d"),
                    key=f"kline2025_anim_date_{k25_ticker}_{k25_freq}",
                )
                st.plotly_chart(
                    eda.kline_animated(
                        ohlc25_res, k25_ticker, freq_label=k25_freq,
                        name=du.ASSET_UNIVERSE.get(k25_ticker, ""),
                        trades=trades, display_from="2025-01-01", display_to="2025-12-31",
                        initial_index=anim_frame_dates.index(sel_anim_date),
                    ),
                    width="stretch",
                )
                st.caption(
                    "撳 ▶ 播放／⏸ 暫停／↺ 由頭播；B／S 會喺交易嗰格出現。"
                    + ("年K 只有一支蠟燭，動畫唔使播。" if len(anim_frame_dates) == 1 else "")
                    + ("小時K 動畫以週為步進。" if k25_freq == "小時K" else "")
                )
            with st.expander("圖表說明", icon=":material/info:"):
                if k25_freq == "小時K":
                    st.caption(
                        "每隻股票每日 6 支（10:30／11:30／12:00／14:00／15:00／16:00），最後一支係收市價；"
                        "均線／BOLL／MACD 用 2025 年小時線計（MA250 要 250 支小時線，約 42 個交易日先出得到）。"
                        "B／S 標記喺真正成交嗰支蠟燭（每小時再平衡多數係朝早第一支，每日再平衡係收市嗰支）。"
                    )
                else:
                    st.caption(
                        "均線／BOLL／MACD 用 2020 年起嘅成段歷史計，日K 嘅 MA250 都出得到；圖本身只顯示 2025 年。"
                        "月K／年K 嘅長均線要多過現有數據先出得到（例如月K MA250 要 250 個月），出唔到唔係壞咗。"
                    )
                st.caption(
                    "小時K 動畫以週為步進（每日一格檔案太大，播起嚟會好慢），每格一次過出嗰星期 6 支×5 日嘅小時蠟燭。"
                    "均線／BOLL／MACD／成交量請睇靜態圖。"
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"讀取 {k25_ticker} 嘅 K 線數據失敗：{exc}。請檢查網絡後重試。")

    # --- 買賣熱力圖（2025 年）---
    with st.container(border=True):
        ui.section("買賣熱力圖", "2025 年 · 每格一日")
        if trades.empty:
            st.info("2025 年回測期間沒有產生任何交易。")
        else:
            st.caption("每行一隻有交易嘅股票。綠 = 買入，紅 = 賣出，灰 = 冇交易；滑鼠移上去睇股數、成交價同原因。")
            # 注意：test_prices 係小時線（1,710 bar），index 有重複日期；heatmap 只要 246 個交易日。
            heat_fig = eda.trade_heatmap_figure(
                trades, pd.to_datetime(test_prices.index).normalize().unique(), names=du.ASSET_UNIVERSE,
            )
            st.plotly_chart(heat_fig, width="stretch")


def render_volatility(fc: "vb.VolForecastResult", profile: rp.RiskProfile, cov_matrix: pd.DataFrame, mean_returns: pd.Series) -> None:
    """波動率模型頁：walk-forward 評估、預測值、以及把預測接到組合的兩種用法。

    這一頁是 MILO(d) 的主要證據：
      1. 用 R² / QLIKE 證明模型真的有樣本外預測力（唔係樣本內擬合）。
      2. 清楚地列出 HAR 贏 RandomForest 的結果——簡單模型贏複雜模型是重要發現。
      3. 把波動預測接回組合（風險預算 + 協方差重組），但同時誠實報告 2025 年的負面結果。
    """
    ui.section("波動率預測", f"HAR-RV · horizon {fc.horizon} 日 · walk-forward（purged, embargo={vb.EMBARGO}）")
    st.caption(
        "**為何預測波動而唔預測回報：**日線特徵對 5 日收益幾乎冇解釋力（本專案收益 ML 的樣本外 R² = −0.07，"
        "即比「直接猜平均值」更差）。波動率不同——它有聚集性（volatility clustering），"
        "今日的高波動會延續到明日，所以可以預測。把 ML 放在它真正擅長的維度，是更誠實的用法。"
    )

    kpis([
        ("HAR walk-forward 平均 R²", f"{fc.oos_mean_r2:+.3f}", f"naive {fc.oos_mean_r2_naive:+.3f}"),
        ("HAR 平均 QLIKE", f"{fc.oos_mean_qlike:+.3f}", f"naive {fc.oos_mean_qlike_naive:+.3f}"),
        ("QLIKE 勝 naive 的標的", f"{fc.beats_naive_count} / {fc.n_tickers}"),
        ("未來 5 日組合預測波動", "見下"),
    ])
    st.caption(
        "R² 是相對「測試期平均值」的解釋力（> 0 = 比直接猜平均好）；QLIKE 是波動率預測的標準損失函數"
        "（`mean(log σ̂² + σ²/σ̂²)`，越低越好，對低估波動的懲罰重過高估——適合風險管理）。"
        "**訓練集與測試集之間強制留 5 日 embargo**：target 是「未來 5 日波動」，唔隔開就會同測試期重疊。"
        "（開發過程中就踩過這個坑：用同期已實現波動當 target，得到假 R² +0.64；改成嚴格向前看之後跌回 +0.04。）"
    )

    with st.container(border=True):
        ui.section("每隻股票的診斷", "HAR vs RandomForest vs naive")
        table = fc.detail.copy()
        st.dataframe(
            table.style.format(
                {
                    "預測 5 日年化波動": "{:.2%}",
                    "HAR OOS R²": "{:+.3f}",
                    "naive R²": "{:+.3f}",
                    "RF OOS R²": "{:+.3f}",
                    "HAR OOS QLIKE": "{:+.3f}",
                    "naive QLIKE": "{:+.3f}",
                    "RF QLIKE": "{:+.3f}",
                },
                na_rep="—",
            ),
            height=400,
        )
        st.caption(
            "**HAR 贏 RandomForest。**樣本只有 1,230 個交易日 × 10 隻股票，RF（200 棵樹、深度 4）明顯過擬合："
            "平均 R² −0.055，HAR 是 +0.044。這正是 Session 9「先問資料有沒有訊號、再揀模型」的實證——"
            "在低訊噪比的小樣本上，參數少的線性模型通常勝過彈性大的樹模型。RF 保留在此表作對照。"
        )

    with st.container(border=True):
        ui.section("把波動預測接到組合", "兩種用法")
        cov_fc = vb.covariance_from_vol(cov_matrix, fc.forecast)
        base = po.optimize_portfolio(mean_returns, cov_matrix, objective=profile.objective,
                                     max_weight=profile.max_weight)
        adj = po.optimize_portfolio(mean_returns, cov_fc, objective=profile.objective,
                                    max_weight=profile.max_weight)
        left, right = st.columns(2)
        with left:
            st.markdown("**1. 協方差重組（本頁主推）**")
            st.caption(
                "Σ̂ = D R D：R 用歷史相關性（ML 預測唔到），D 用 HAR 預測的波動。"
                "μ 不動——所以任何權重變化都可歸因於「風險估計變了」。"
            )
            cmp = pd.DataFrame({
                "歷史協方差": [base.performance["annual_return"], base.performance["annual_volatility"],
                                base.performance["sharpe"]],
                "HAR 波動版": [adj.performance["annual_return"], adj.performance["annual_volatility"],
                                adj.performance["sharpe"]],
            }, index=["預期年化收益", "年化波動", "Sharpe"])
            st.dataframe(cmp.style.format("{:.4f}"), height=180)
            st.caption(
                f"組合預測波動：歷史 {vb.portfolio_forecast_vol(base.weights, cov_matrix):.2%} → "
                f"HAR {vb.portfolio_forecast_vol(adj.weights, cov_fc):.2%}。"
            )
        with right:
            st.markdown("**2. 風險預算（inverse-vol）**")
            st.caption(
                "權重 ∝ 1/σ̂，再按單一資產上限 water-fill。這是最直觀的「用風險預測做配置」。\n\n"
                "**實測 2025 年（小時線、$0 費）：**inverse-vol +41.9%（MDD −12.1%），"
                "低過等權重 1/N 的 +50.7%（MDD −14.7%），但回撤細 2.6pp。\n\n"
                "這是風險／回報取捨，**唔係「更好」**——2025 年是升市，低波動股拖低回報。"
                "報告要老實寫這個負面結果。"
            )
            iv = vb.inverse_vol_weights(fc.forecast, profile.max_weight)
            st.dataframe(
                pd.DataFrame({"權重（風險預算）": iv, "預測 5 日年化波動": fc.forecast})
                .style.format({"權重（風險預算）": "{:.2%}", "預測 5 日年化波動": "{:.2%}"})
                .background_gradient(subset=["權重（風險預算）"], cmap="Blues"),
                height=380,
            )

    ui.note(
        "**限制（報告要寫）：**① 2800.HK 只做總回報代理，唔等於官方恆指總回報指數。"
        "② 每手股數、檔位價、印花稅都用固定假設，真實成交會有滑價。"
        "③ 波動預測的 horizon 是 5 個交易日，對「每日再平衡」的策略其實偏長；"
        "若要逐日調整，horizon 應縮短並重做評估。"
        "④ 只有 10 隻股票、約 5 年數據，任何 R² 的置信區間都好寬。",
        "caution",
    )


def render_investment_records(prices: pd.DataFrame, profile: rp.RiskProfile, config: SidebarConfig) -> None:
    """滾動再平衡回測的持倉、交易明細與每日市值（訓練期，冇 2025 年交易）。"""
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
    _sh = metrics.get("sharpe")
    _vo = metrics.get("annualized_volatility")
    kpis([
        ("期末總市值", f"{metrics['final_value']:,.0f} HKD", f"{metrics['total_return']:+.2%}"),
        ("年化收益（幾何）", f"{metrics['annualized_return']:+.2%}"),
        ("最大回撤", f"{metrics['max_drawdown']:.2%}"),
        ("回測 Sharpe (rf=3%)", f"{_sh:.2f}" if _sh is not None and _sh == _sh else "N/A"),
        ("回測年化波動", f"{_vo:.2%}" if _vo is not None and _vo == _vo else "N/A"),
        ("交易次數", f"{metrics['trade_count']}", f"買 {metrics['buy_count']} / 賣 {metrics['sell_count']}", "off"),
        ("累計換手率（單邊）", f"{metrics['turnover_ratio']:.2%}"),
        ("累計手續費", f"{metrics['total_fees']:,.0f} HKD"),
    ])
    st.caption(
        f"期初資金 {metrics['initial_capital']:,.0f} HKD；"
        f"回測區間 {metrics['start_date']} → {metrics['end_date']}（{metrics['trading_days']} 個交易日），"
        f"共 {metrics['rebalance_count']} 次再平衡。"
        f"手續費佔期初資金 {metrics['fee_drag']:.2%}；"
        f"累計換手率 = 買賣成交金額合計 ÷ 2 ÷ 平均組合市值。"
    )

    with st.expander("回測方法與假設", icon=":material/menu_book:"):
        st.markdown(
            f"以 {config.initial_capital:,.0f} HKD 起始資金、**{bt.FREQ_LABELS[config.rebalance_freq]}再平衡**、"
            f"單邊交易成本 **{config.fee_rate:.2%}** 模擬你的風險等級（{profile.name}）組合。"
            "每個再平衡日只用「當日及之前」的價格重新估計 μ 與 Σ 並優化權重，成交價為當日 Close。"
        )
        st.caption(
            "呢頁嘅回測只覆蓋訓練期（2020-01-01 → 2024-12-31，實際由 2021-07-07 開始），"
            "所以將交易記錄篩選到 2025 年會顯示「沒有符合篩選條件的交易記錄」—— 唔係壞咗，"
            "係呢個回測入面根本冇 2025 年交易。想睇 2025 年回測，請去「2025 實戰回測」頁。"
        )
        if metrics.get("warmup_days", 0) > 0:
            st.caption(
                f":material/hourglass_empty: 前 {metrics['warmup_days']} 個交易日為暖機期（累積 {bt.BacktestConfig().min_history} "
                "個交易日歷史後才首次建倉），期間組合為 100% 現金。"
            )
        if metrics.get("solver_failures", 0) > 0:
            st.caption(
                f":material/info: 有 {metrics['solver_failures']} 次再平衡的 SLSQP 未完全收斂，"
                "已用可行性投影後的權重下單（權重仍滿足和 = 1、不做空、單資產上限）。"
            )

    # --- 最新持倉 ---
    with st.container(border=True):
        ui.section("最新持倉", metrics["end_date"])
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
                "持股為整手（唔可以買碎股），因此實際權重與目標權重嘅偏差可以係幾個百分點；手續費為 0。"
            )

    # --- 每日市值 / 資產配置 ---
    with st.container(border=True):
        ui.section("組合走勢")
        view = st.segmented_control(
            "檢視", ["每日組合市值", "資產配置變化"], default="每日組合市值", key="records_chart_view",
            label_visibility="collapsed",
        ) or "每日組合市值"
        if view == "每日組合市值":
            fig = pcharts.portfolio_value_chart(result.daily_portfolio)
        else:
            fig = pcharts.allocation_area_chart(result.daily_portfolio)
        st.pyplot(fig)
        plt.close(fig)
        if view == "資產配置變化":
            st.caption("權重在相鄰兩次再平衡之間會隨價格漂移，再平衡日會被拉回目標權重——鋸齒狀就是再平衡的痕跡。")

    # --- 交易記錄 ---
    trades = result.trade_records
    with st.container(border=True):
        ui.section("交易記錄", f"{len(trades)} 筆 · 可篩選")
        if trades.empty:
            st.info("回測期間沒有產生任何交易。")
        else:
            render_trade_table(
                trades, key="trade", tickers=list(prices.columns),
                start=metrics["start_date"], end=metrics["end_date"], date_only=True, style_rows=False,
            )
            d1, d2, d3 = st.columns(3)
            d1.download_button(
                "交易記錄 CSV",
                data=trades.to_csv(index=False).encode("utf-8-sig"),
                file_name="trade_records.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
            d2.download_button(
                "每日組合市值 CSV",
                data=result.daily_portfolio.to_csv(index_label="date").encode("utf-8-sig"),
                file_name="daily_portfolio.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
            d3.download_button(
                "每日持倉明細 CSV",
                data=result.daily_holdings.to_csv(index=False).encode("utf-8-sig"),
                file_name="daily_holdings.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

    with st.expander("每日組合市值明細（前 20 行）", icon=":material/table_rows:"):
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

    with st.expander("再平衡紀錄（每次的目標權重與換手）", icon=":material/sync:"):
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

    ui.note(
        "**這是簡化的模擬持倉**：以收盤價全額成交、無滑價、無最低佣金與印花稅，"
        "整手交易會令權重偏離目標（例如 1 手匯豐約 HK$47,000，佔 HK$100,000 組合約 47%）。"
        "數字僅用於課程示範，不代表真實交易結果，也不構成投資建議。",
        "caution",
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

    kpis([
        ("樣本交易日", f"{overview['n_days']:,}"),
        ("納入資產數目", f"{overview['n_assets']}"),
        ("樣本起點", overview["start"]),
        ("樣本終點", overview["end"]),
    ])
    for message in data.messages:
        st.caption(f"• {message}")

    with st.expander("清洗後的價格數據（最近 10 個交易日）", icon=":material/table_chart:"):
        st.dataframe(prices.tail(10).round(3), height=320)
        st.caption(
            "清洗流程：只保留資產池標的 → 轉數值並清除 inf 與非正價格 → 剔除全空標的 → "
            "日期去重並升序 → 前向填充（處理停牌／單日缺漏） → 刪除仍有缺失的行 → "
            "按固定順序排列欄位。"
        )
        d1, d2 = st.columns(2)
        d1.download_button(
            "下載清洗後價格 CSV",
            data=prices.to_csv(index=True).encode("utf-8-sig"),
            file_name=f"hk_prices_clean_{overview['start']}_{overview['end']}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
        d2.download_button(
            "下載清洗後價格 JSON",
            data=du.prices_to_json(prices, source=data.source).encode("utf-8"),
            file_name=f"hk_prices_clean_{overview['start']}_{overview['end']}.json",
            mime="application/json",
            help="同一份清洗後價格，JSON 格式，方便離線重用 / 交功課時話俾老師知數據來源。",
            icon=":material/download:",
            width="stretch",
        )

    with st.container(border=True):
        ui.section("歸一化價格走勢", "首日 = 100")
        st.caption("把每隻股票的首個交易日都設為 100，用同一把尺比較不同價位股票的相對表現。")
        fig = eda.normalized_price_chart(prices, simulated=data.is_simulated)
        st.pyplot(fig)
        plt.close(fig)

    with st.container(border=True):
        ui.section("年化收益與年化波動", "Markowitz 輸入")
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

        with st.expander("年化協方差矩陣（Markowitz 輸入）", icon=":material/grid_on:"):
            st.dataframe(ann_cov.round(6), height=340)
            st.caption("協方差矩陣為對稱矩陣，對角線為各股票的年化變異數。")

    with st.container(border=True):
        ui.section("日收益率相關性", "分散效果")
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

        with st.expander("日收益率分佈（檢查極端值／厚尾）", icon=":material/bar_chart:"):
            fig = eda.return_distribution_chart(returns)
            st.pyplot(fig)
            plt.close(fig)

    # --- K 線圖（富途式互動圖）---
    with st.container(border=True):
        ui.section("K 線圖", "2020–2025 · 互動")
        k_ticker, k_freq, k_mas, k_boll, k_macd = kline_controls(
            "kline", sorted(prices.columns), ["日K", "周K", "月K", "季K", "年K"], "日K",
        )
        try:
            ohlc = _load_ohlc(k_ticker, data.is_simulated)
            ohlc_res = du.resample_ohlc(ohlc, {"日K": "D", "周K": "W", "月K": "ME", "季K": "QE", "年K": "YE"}[k_freq])
            st.plotly_chart(
                eda.kline_figure(
                    ohlc_res, k_ticker, freq_label=k_freq,
                    name=du.ASSET_UNIVERSE.get(k_ticker, ""),
                    mas=k_mas, show_boll=k_boll, show_macd=k_macd,
                ),
                width="stretch",
            )
            st.caption(
                f"{k_freq}共 {len(ohlc_res)} 支蠟燭，{ohlc_res.index[0].date()} → {ohlc_res.index[-1].date()}。"
                "升 = 紅、跌 = 綠；滑鼠移上去睇開高低收同成交量，拖曳放大、雙擊還原。"
            )
            with st.expander("圖表說明", icon=":material/info:"):
                st.caption(
                    "X 軸只顯示交易日（跳過星期六／日同假期）。"
                    "OHLC 數據同收盤價一樣來自 yfinance（auto_adjust=True，已調整股息與拆股）。"
                    "月K 由當月每日 K 線合成（開 = 月初第一個開市價，高／低 = 月內最高／最低，收 = 月底最後收市價）；年K 同理。"
                )
        except Exception as exc:  # noqa: BLE001
            st.error(f"讀取 {k_ticker} 嘅 K 線數據失敗：{exc}。請檢查網絡後重試。")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="正在計算 2025 / 2022 驗證表…")
def _regime_validation(force_mock: bool):
    """三層跟蹤框架的對照表（2025 升市 + 2022 跌市），即時計算。

    2026-11-16：舊版係手抄數字，換資產池／改規則之後就對唔上（實測差異可以幾十個百分點）。
    呢家每次都由程式重算，報告唔會再有「數字造假」風險。
    2022 年權重用 2020-2021 訓練（樣本薄，約 490 日），但開／關用同一組權重，邊際效果公平。
    """
    rows = []
    try:
        train = du.load_locked_prices(force_mock=force_mock).prices
        test_d = du.load_test_prices(force_mock=force_mock).prices
    except Exception:  # noqa: BLE001
        return None
    scenarios = []
    px22 = train.loc["2022-01-01":"2022-12-31"]
    tr21 = train.loc[:"2021-12-31"]
    if len(px22) > 100 and len(tr21) > 200:
        scenarios.append(("2022（跌市）", tr21, px22))
    if len(test_d) > 100:
        scenarios.append(("2025（升市）", train, test_d))
    for label, train_px, test_px in scenarios:
        r_tr = du.daily_returns(train_px)
        mu_tr = du.annualized_mean_returns(r_tr)
        cov_tr = du.annualized_covariance(r_tr)
        acts = rg.panel_actions(test_px)
        for prof in rp.RISK_PROFILES.values():
            w = po.optimize_portfolio(mu_tr, cov_tr, objective=prof.objective,
                                      max_weight=prof.max_weight).weights
            base = bt.run_fixed_weight_rebalance_backtest(
                test_px, w, 1_000_000.0, 0.0, "D")
            filt = bt.run_fixed_weight_rebalance_backtest(
                test_px, w, 1_000_000.0, 0.0, "D", actions=acts)
            b, f = base.metrics["total_return"], filt.metrics["total_return"]
            rows.append({"期間": label, "風險等級": prof.name, "無過濾": b, "有框架": f,
                         "差 (pp)": (f - b) * 100})
    return pd.DataFrame(rows) if rows else None


@st.cache_data(show_spinner=False)
def _score_filter_validation(force_mock: bool):
    """舊「總分 -3..+3」趨勢過濾的對照表，即時計算（同 _regime_validation 同一套路）。"""
    rows = []
    try:
        train = du.load_locked_prices(force_mock=force_mock).prices
        test_d = du.load_test_prices(force_mock=force_mock).prices
    except Exception:  # noqa: BLE001
        return None
    scenarios = []
    px22 = train.loc["2022-01-01":"2022-12-31"]
    tr21 = train.loc[:"2021-12-31"]
    if len(px22) > 100 and len(tr21) > 200:
        scenarios.append(("2022（跌市）", tr21, px22))
    if len(test_d) > 100:
        scenarios.append(("2025（升市）", train, test_d))
    for label, train_px, test_px in scenarios:
        r_tr = du.daily_returns(train_px)
        mu_tr = du.annualized_mean_returns(r_tr)
        cov_tr = du.annualized_covariance(r_tr)
        scores = sg.panel_scores(test_px)
        for prof in rp.RISK_PROFILES.values():
            w = po.optimize_portfolio(mu_tr, cov_tr, objective=prof.objective,
                                      max_weight=prof.max_weight).weights
            base = bt.run_fixed_weight_rebalance_backtest(test_px, w, 1_000_000.0, 0.0, "D")
            filt = bt.run_fixed_weight_rebalance_backtest(
                test_px, w, 1_000_000.0, 0.0, "D", scores=scores)
            b, f = base.metrics["total_return"], filt.metrics["total_return"]
            rows.append({"期間": label, "風險等級": prof.name, "無過濾": b, "有過濾": f,
                         "差 (pp)": (f - b) * 100})
    return pd.DataFrame(rows) if rows else None


def render_signals(prices: pd.DataFrame, config: SidebarConfig) -> None:
    """技術訊號頁：BOLL + 葛蘭碧買賣規則（2025 年回測真係用呢套落單）+
    三層跟蹤框架 + 舊評分表（只供參考，唔會影響交易）。

    買賣規則（2026-11-11 使用者定，`trade_rules.py`）：半手規則已經刪除，
    買賣由 BOLL 布林線穿越 + 葛蘭碧八大法則觸發，MACD 金叉／死叉做確認
    （代替 TRIX）。三層框架（`regime.py`）同舊評分制（總分 -3..+3）只做追蹤顯示，
    唔會影響交易。詳細數字見 README「買賣規則」一節。
    """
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

    with st.container(border=True):
        ui.section("買賣規則：最新動作", "2025 回測用呢套落單")
        trade_latest = tr.latest_trade_rules(full, volume=du.load_locked_volume(force_mock=config.force_mock))
        st.dataframe(
            trade_latest.style.format({"close": "{:.2f}", "BOLL_upper": "{:.2f}", "BOLL_mid": "{:.2f}", "BOLL_lower": "{:.2f}", "%B": "{:.2f}", "MA20": "{:.2f}", "DIF": "{:.2f}", "DEA": "{:.2f}"}),
            width="stretch",
        )
        with st.expander("規則說明", icon=":material/menu_book:"):
            st.caption(
                "BOLL：收市價穿越上軌 + MACD 低位金叉 = BUY（突破買入）；穿越下軌 = BUY（超賣）；"
                "由下向上穿越中線 = ADD；由上向下穿越中線 = SELL。"
                "葛蘭碧（多條 MA 版）：MA5／MA10／MA20／MA60／MA120／MA250 各自用八大法則出訊號，"
                "再多數票合併——買入票（BUY + ADD）多過賣出票而且 >= 3 張就 BUY（ADD 票多過純 BUY 票就 ADD），"
                "賣出票多過買入票而且 >= 3 張就 SELL，其他情況 HOLD。"
                "趨勢閘：隻股票處於多頭模式（bull）嗰日，SELL 訊號改為 HOLD（唔好同趨勢對抗）。"
                "兩邊衝突就 HOLD；有 MACD 金叉確認嘅突破買入優先，壓過葛蘭碧賣出。"
            )

    with st.container(border=True):
        ui.section("三層跟蹤框架", "只供參考")
        regime_latest = rg.latest_regime(full)
        st.dataframe(
            regime_latest.style.format({"收市價": "{:.2f}", "BOLL %B": "{:.2f}", "MACD DIF": "{:.2f}"}),
            width="stretch",
        )
        with st.expander("框架驗證數據（即時計算）", icon=":material/fact_check:"):
            val = _regime_validation(config.force_mock)
            if val is None:
                st.caption("樣本不足，無法計算驗證表。")
            else:
                st.dataframe(
                    val.style.format({"無過濾": "{:+.2%}", "有框架": "{:+.2%}", "差 (pp)": "{:+.2f}"}),
                    hide_index=True,
                )
                st.caption(
                    "**即時由程式計算，唔係手抄。**條件：HK$1,000,000、每日再平衡、整手、檔位價、$0 手續費；"
                    "2022 年嘅權重用 2020–2021 訓練（樣本薄，估計較粗），但開／關過濾用同一組權重，"
                    "所以邊際效果係公平對比。\n\n"
                    "2025 年是單邊升市，任何「減倉／迴避」型過濾都會拖低回報；框架嘅價值在跌市保護。"
                    "所以預設**只顯示、不交易**——呢個決定本身要寫入報告。"
                )

    with st.container(border=True):
        ui.section("舊評分制", "總分 -3 至 +3 · 僅供對照")
        latest = sg.latest_signals(full)
        st.dataframe(
            latest.style.format({"收市價": "{:.2f}", "%B": "{:.2f}"}),
            width="stretch",
        )
        scores = sg.panel_scores(full)
        tickers = st.multiselect(
            "每日總分走勢：選擇股票", list(scores.columns), default=list(scores.columns), key="signal_tickers",
        )
        if tickers:
            st.line_chart(scores[tickers])
        with st.expander("趨勢過濾驗證數據（即時計算）", icon=":material/fact_check:"):
            val = _score_filter_validation(config.force_mock)
            if val is None:
                st.caption("樣本不足，無法計算驗證表。")
            else:
                st.dataframe(
                    val.style.format({"無過濾": "{:+.2%}", "有過濾": "{:+.2%}", "差 (pp)": "{:+.2f}"}),
                    hide_index=True,
                )
                st.caption(
                    "**即時由程式計算。**呢個「總分 -3..+3 趨勢過濾」實測幫唔到手（大部分組合變差、"
                    "交易單數多幾倍），所以只做追蹤顯示，唔參與交易。保留佢係為咗展示"
                    "「試過、量化過、決定唔用」嘅過程——報告可以直接引用。"
                )


def page_assess() -> None:
    page_header(
        "風險評估",
        "回答 8 條問題，系統會分為 <b>保守 / 平穩 / 激進</b> 三檔，"
        "再決定 Markowitz 嘅目標函數同單資產上限。",
        step=0,
    )
    if not st.session_state.get("assessment_done"):
        render_questionnaire()
        return
    profile = rp.profile_from_key(st.session_state["risk_profile_key"])
    with st.container(border=True):
        ui.section("你已完成風險評估", profile.name)
        st.markdown(f"**{profile.headline}**")
        st.markdown(profile.strategy)
        c1, c2, _ = st.columns([1, 1, 1.5])
        c1.page_link(PAGES["portfolio"], label="查看推薦組合", icon=":material/arrow_forward:", width="stretch")
        if c2.button("重新填寫問卷", icon=":material/restart_alt:", width="stretch"):
            reset_assessment()
            st.rerun()
    ui.note(
        "想比較不同風險等級？重新填寫問卷，用不同答案再提交一次，"
        "即可看到 min_variance / max_sharpe / max_return 三種目標下的權重差異。"
    )


def page_portfolio() -> None:
    page_header(
        "推薦組合",
        "按你嘅風險等級用 <b>Markowitz</b> 優化權重（不做空、設單資產上限），"
        "附有效前沿同樣本內表現。",
        step=1,
    )
    if require_profile("推薦組合") is None:
        return
    render_result(
        CTX["returns"], CTX["mean_returns"], CTX["cov_matrix"],
        get_ml_predictions(), get_vol_forecast(),
    )
    next_step("history", "下一步：歷史回測（2021–2024 模擬持倉）")


def page_history() -> None:
    page_header(
        "歷史回測",
        "喺訓練期（2021-07 → 2024-12）逐日用「當日及之前」數據重新優化，"
        "模擬整手持倉、交易明細同每日市值。",
        step=2,
    )
    profile = require_profile("歷史回測")
    if profile is None:
        return
    render_investment_records(CTX["prices"], profile, CTX["cfg"])
    next_step("oos", "下一步：2025 實戰回測（樣本外）")


def page_oos() -> None:
    page_header(
        "2025 實戰回測",
        "權重由訓練期計出、成個 2025 年唔變；買賣由 <b>BOLL + 葛蘭碧</b> 訊號觸發，對比恆生指數。",
        step=3,
    )
    profile = require_profile("2025 實戰回測")
    if profile is None:
        return
    render_2025_backtest(profile, CTX["mean_returns"], CTX["cov_matrix"], get_ml_predictions(), CTX["cfg"])


def page_market() -> None:
    page_header(
        "市場數據",
        "10 隻港股嘅清洗後價格、收益與風險統計、相關性同互動 K 線。",
    )
    render_eda(CTX["prices"], CTX["data"])


def page_signals() -> None:
    page_header(
        "技術訊號",
        "每隻股票最新嘅 BOLL／葛蘭碧買賣動作（2025 回測用呢套），以及兩套只供參考嘅追蹤框架。",
    )
    render_signals(CTX["prices"], CTX["cfg"])


def page_volatility() -> None:
    page_header(
        "波動率模型",
        "用 <b>HAR-RV</b> 預測未來 5 日波動（walk-forward 有真實樣本外預測力），"
        "再把風險預測接回組合權重。",
    )
    fc = get_vol_forecast()
    if fc is None:
        ui.empty_state("ML 模式未開啟", "側邊欄「ML 模式」揀「波動率預測」就會載入這個頁面。")
        return
    profile = rp.profile_from_key(st.session_state.get("risk_profile_key")) if \
        st.session_state.get("assessment_done") else rp.RISK_PROFILES["balanced"]
    render_volatility(fc, profile, CTX["cov_matrix"], CTX["mean_returns"])


def main() -> None:
    PAGES.clear()
    PAGES.update(
        assess=st.Page(page_assess, title="風險評估", icon=":material/assignment:", url_path="assessment", default=True),
        portfolio=st.Page(page_portfolio, title="推薦組合", icon=":material/donut_large:", url_path="portfolio"),
        history=st.Page(page_history, title="歷史回測", icon=":material/history:", url_path="history"),
        oos=st.Page(page_oos, title="2025 實戰回測", icon=":material/query_stats:", url_path="backtest-2025"),
        market=st.Page(page_market, title="市場數據", icon=":material/monitoring:", url_path="market"),
        signals=st.Page(page_signals, title="技術訊號", icon=":material/sensors:", url_path="signals"),
        volatility=st.Page(page_volatility, title="波動率模型", icon=":material/ssid_chart:", url_path="volatility"),
    )
    # 頂部導航：只會執行目前嗰頁（舊版 st.tabs 每次互動都要跑晒 5 個 tab）。
    current = st.navigation(list(PAGES.values()), position="top")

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

    returns = du.daily_returns(prices)
    CTX.clear()
    CTX.update(
        cfg=cfg,
        data=data,
        prices=prices,
        returns=returns,
        mean_returns=du.annualized_mean_returns(returns),
        cov_matrix=du.annualized_covariance(returns),
    )

    current.run()
    ui.footer(DISCLAIMER)


if __name__ == "__main__":
    main()
