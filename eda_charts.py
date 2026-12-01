"""EDA 圖表（matplotlib），專門給 Streamlit 用 st.pyplot 顯示。

圖表內一律用英文標籤，避免在沒有中文字體的機器上出現「豆腐格」亂碼；
中文名稱留給前端表格與說明文字（瀏覽器自帶字體）。
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 無 GUI 環境（例如伺服器）也能出圖

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

import data_utils as du
import i18n

# 週期標籤（app 傳入嘅資料 key，唔改）→ 英文顯示
_FREQ_EN = {"小時K": "Hourly", "日K": "Daily", "周K": "Weekly", "月K": "Monthly", "季K": "Quarterly", "年K": "Yearly"}


def _freq(label: str) -> str:
    return _FREQ_EN.get(label, label) if i18n.is_en() else label


def _sep() -> str:
    return i18n.T("：", ": ")


def _date_hover(x_fmt: str) -> str:
    """hovertemplate 開頭嘅「日期：」（x_fmt 係 Plotly 日期格式）。"""
    return f"{i18n.T('日期', 'Date')}{_sep()}%{{x|{x_fmt}}}"


def _ohlc_hover(x_fmt: str) -> str:
    o, h, l, c = (i18n.T("開", "Open"), i18n.T("高", "High"), i18n.T("低", "Low"), i18n.T("收", "Close"))
    return (
        f"{_date_hover(x_fmt)}<br>{o}{_sep()}%{{open:.2f}}<br>{h}{_sep()}%{{high:.2f}}"
        f"<br>{l}{_sep()}%{{low:.2f}}<br>{c}{_sep()}%{{close:.2f}}%{{customdata}}<extra></extra>"
    )


def _trade_line(date, side: str, shares, price, amount, is_hourly: bool) -> str:
    """K 線 tooltip 入面一單交易：「2025-04-07 買入 1,000 股 @ 12.34（HK$12,340.00）」。"""
    act = i18n.T("買入", "Buy") if side == "BUY" else i18n.T("賣出", "Sell")
    if i18n.is_en():
        return f"{_trade_label_date(date, is_hourly)} {act} {int(shares):,} sh @ {float(price):.2f} (HK${float(amount):,.2f})"
    return f"{_trade_label_date(date, is_hourly)} {act} {int(shares):,} 股 @ {float(price):.2f}（HK${float(amount):,.2f}）"

def _COLORMAP(i: int) -> str:
    """分類色：跟 matplotlib 主題 (ui_theme.apply_chart_theme) 嘅 axes.prop_cycle。"""
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return colors[i % len(colors)]


def _simulated_suffix(simulated: bool) -> str:
    return "  [SIMULATED DATA]" if simulated else ""


def normalized_price_chart(
    prices: pd.DataFrame,
    simulated: bool = False,
    figsize: tuple[float, float] = (11.5, 5.8),
) -> plt.Figure:
    """歸一化價格走勢圖（首日 = 100）。"""
    norm = du.normalized_prices(prices)
    fig, ax = plt.subplots(figsize=figsize, dpi=120)

    for i, col in enumerate(norm.columns):
        ax.plot(
            norm.index,
            norm[col],
            linewidth=1.4,
            color=_COLORMAP(i % 10),
            label=col,
        )

    ax.axhline(100.0, color="#888888", linewidth=0.9, linestyle="--", zorder=0)
    ax.set_title(
        "Normalised adjusted close (first trading day = 100)" + _simulated_suffix(simulated),
        fontsize=11,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Index level (base = 100)")
    ax.grid(alpha=0.28, linewidth=0.6)
    ax.legend(ncol=2, fontsize=8, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def risk_return_chart(
    ann_return: pd.Series,
    ann_vol: pd.Series,
    simulated: bool = False,
    figsize: tuple[float, float] = (11.5, 4.8),
) -> plt.Figure:
    """年化收益 vs 年化波動的分組柱狀圖。"""
    labels = list(ann_return.index)
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.bar(x - 0.2, ann_return.values, width=0.4, color="#4C8DFF", label="Annualised mean return")
    ax.bar(x + 0.2, ann_vol.values, width=0.4, color="#F2B84B", label="Annualised volatility")
    ax.axhline(0.0, color="#5B6678", linewidth=0.8)

    ax.set_title("Annualised return vs annualised volatility" + _simulated_suffix(simulated), fontsize=11)
    ax.set_ylabel("Per annum")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", alpha=0.28, linewidth=0.6)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def correlation_heatmap(
    returns: pd.DataFrame,
    simulated: bool = False,
    figsize: tuple[float, float] = (8.8, 7.4),
) -> plt.Figure:
    """日收益率相關性熱力圖（含數值標註）。"""
    corr = du.correlation_matrix(returns)
    labels = list(corr.columns)
    values = corr.values

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    im = ax.imshow(values, cmap="RdYlGn", vmin=-1.0, vmax=1.0)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = float(values[i, j])
            if np.isnan(value):
                ax.text(j, i, "—", ha="center", va="center", fontsize=7, color=plt.rcParams["text.color"])
            else:
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(value) > 0.62 else "black",
                )

    ax.set_title("Correlation of daily returns" + _simulated_suffix(simulated), fontsize=11)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Correlation coefficient", fontsize=8)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    fig.tight_layout()
    return fig


def return_distribution_chart(
    returns: pd.DataFrame,
    figsize: tuple[float, float] = (11.5, 3.6),
) -> plt.Figure:
    """附加：所有股票的日收益率分佈（檢查厚尾／極端值）。"""
    import inspect

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    orient_kw = (
        {"orientation": "horizontal"}
        if "orientation" in inspect.signature(ax.boxplot).parameters
        else {"vert": False}
    )
    ax.boxplot(
        [returns[col].dropna().values * 100.0 for col in returns.columns],
        showfliers=True,
        flierprops=dict(marker="o", markersize=2.5, alpha=0.5),
        **orient_kw,
    )
    ax.set_yticklabels(list(returns.columns), fontsize=8)
    ax.set_xlabel("Daily simple return (%)")
    ax.set_title("Distribution of daily returns (outlier check)", fontsize=11)
    ax.grid(axis="x", alpha=0.28, linewidth=0.6)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# K 線圖（plotly，互動式，似富途牛牛）
# ---------------------------------------------------------------------------
_MA_COLORS = {
    "MA5": "#d99b00", "MA10": "#ff6b9d", "MA20": "#26a69a", "MA30": "#ab47bc",
    "MA60": "#42a5f5", "MA120": "#ef5350", "MA250": "#8d6e63",
}
_MA_PERIODS = {"MA5": 5, "MA10": 10, "MA20": 20, "MA30": 30, "MA60": 60, "MA120": 120, "MA250": 250}


def _naive_or_tz_to_hkt(ts: pd.Timestamp) -> pd.Timestamp:
    """把交易時間戳統一轉成 naive HKT：
    - 帶時區：tz_convert('Asia/Hong_Kong').tz_localize(None)
    - naive 且落喺 01:00–08:30（yfinance 1h 嘅 UTC 港股時段）：加 8 小時
    - naive 且已經係 09:00–16:30（mock／本地 HKT 小時線）：唔重複加 8 小時。"""
    if getattr(ts, "tz", None) is not None:
        return ts.tz_convert("Asia/Hong_Kong").tz_localize(None)
    if (ts.hour != 0 or ts.minute != 0) and ts.hour < 9:
        return ts + pd.Timedelta(hours=8)
    return ts


def _trade_label_date(trade_date, is_hourly: bool) -> str:
    """K 線 tooltip 入面交易嗰行嘅日期文字（日K 只顯示日期，小時K 顯示 HKT）。"""
    import pandas as pd

    ts = pd.to_datetime(trade_date)
    if not is_hourly:
        return ts.strftime("%Y-%m-%d")
    return _naive_or_tz_to_hkt(ts).strftime("%Y-%m-%d %H:%M")


def _period_candle_index(resampled_index, trade_date):
    """搵出 trade_date 屬於邊支週期蠟燭（日K = 當日，月K = 當月最後一支，年K = 當年最後一支）。"""
    import pandas as pd

    ts = pd.to_datetime(trade_date)
    idx = pd.to_datetime(resampled_index)
    # 小時K：index 帶鐘數，搵返真正成交嗰支蠟燭（統一用 HKT 對齊，唔會雙重加 8 小時）
    if len(idx) and ((idx.hour != 0) | (idx.minute != 0)).any():
        ts_bar = _naive_or_tz_to_hkt(ts)
        if ts_bar in idx:
            return ts_bar
        same_day = idx[idx.date == ts_bar.date()]
        if len(same_day) == 0:
            return None
        return same_day[-1]
    ts = ts.normalize()
    pos = idx.searchsorted(ts, side="left")
    if pos >= len(idx):
        return None
    return idx[pos]


def _kline_frame_info(df):
    """由已切片嘅 OHLC 計出動畫格數：返 (frame_labels, frame_end_pos, is_hourly)。
    frame_labels 係每格嘅日期（Timestamp），frame_end_pos 係每格最後一支蠟燭嘅 iloc 位置。
    日K／周K／月K／季K／年K：每支蠟燭一格；小時K：每週一格（檔案太大，每日一格會有 ~14 MB），
    每格一次過出嗰星期嘅小時蠟燭。
    """
    is_hourly = bool(len(df) and ((df.index.hour != 0) | (df.index.minute != 0)).any())
    if is_hourly:
        frame_labels, frame_end_pos = [], []
        for _, grp in df.groupby(df.index.to_period("W")):
            last = grp.index.max()
            frame_labels.append(last)
            frame_end_pos.append(int(df.index.get_indexer([last])[0]))
    else:
        frame_labels = list(pd.to_datetime(df.index))
        frame_end_pos = list(range(len(df)))
    return frame_labels, frame_end_pos, is_hourly


def kline_frame_dates(ohlc, display_from=None, display_to=None):
    """動畫格嘅日期（Streamlit slider 用）：每格一個日期，小時K 係每週最後一個交易日，其他係每支蠟燭嘅日期。"""
    import pandas as pd

    df = ohlc.dropna(subset=["Close"]).copy()
    if display_from is not None:
        df = df[df.index >= pd.to_datetime(display_from)]
    if display_to is not None:
        df = df[df.index < pd.to_datetime(display_to) + pd.Timedelta(days=1)]
    frame_labels, _, _ = _kline_frame_info(df)
    return [d.date() for d in frame_labels]


# 蠟燭顏色（2026-11-17 新增，2026-11-18 起只留綠升紅跌）：(升, 跌)。
# 2026-11-18 使用者決定：移除港股慣例「紅升綠跌」，全站統一歐美慣例綠升紅跌。
CANDLE_SCHEMES: dict[str, tuple[str, str]] = {
    "green_up": ("#26a69a", "#ef5350"),
}


def kline_animated(
    ohlc: pd.DataFrame,
    ticker: str,
    freq_label: str = "日K",
    name: str = "",
    trades: pd.DataFrame | None = None,
    display_from: str | None = None,
    display_to: str | None = None,
    frame_ms: int | None = None,
    initial_index: int | None = None,
    candle: str = "green_up",
) -> "go.Figure":
    """動畫版 K 線圖 + 買賣點：Plotly frames + 播放掣，蠟燭逐格畫出，B／S 標記喺交易嗰格出現。

    - 格數：日K／周K／月K／季K／年K 每支蠟燭一格（日K 246 格）；小時K 每週一格（52 格），
      每格一次過出嗰星期嘅小時蠟燭（檔案太大，每日一格會有 ~14 MB）。
    - 撳 ▶ 播放會由而家停嗰格繼續播（fromcurrent=True）：暫停之後撳佢會由暫停嗰日繼續，
      唔會跳返去頭。想由 2025-01-02 由頭播就撳 ↺ 由頭播（fromcurrent=False）。播完之後
      撳 ▶ 唔會郁（已經喺尾格），要撳 ↺ 由頭播先會重播。
    - ▶ 同 ↺ 都要 mode="immediate"（2026-11-12 修正）：冇呢個設定嗰陣 Plotly 預設
      mode="afterall"，撳掣會排隊等上一個動畫完先執行，播完之後撳 ↺ 會冇反應；
      immediate 會即刻打斷而家嘅動畫（如果有）並即刻執行。⏸ 本來已經係 immediate。
    - 拖動日期唔用 Plotly 內置時間軸（喺 Streamlit 入面拖唔郁），改用 app 嘅 Streamlit
      日期 slider；initial_index 就係嗰個 slider 揀嘅格，圖一開就畫到嗰格為止。
    - 每格嘅標題會更新做嗰格日期同到嗰刻為止嘅 B／S 數目。
    - X 軸（全年）同 Y 軸（全年最高／最低加位）固定，唔會隨住播而縮放。
    - 均線／BOLL／MACD／成交量唔喺動畫圖入面（請睇上面嗰張靜態圖），動畫圖只畫蠟燭 + B／S，
      等個圖唔會太大、播得順。
    - 小時線輸入會先重抽樣做每日收市嘅問題唔存在：呢度直接用返傳入嘅 OHLC（已經係所選週期）。
    """
    up_c, down_c = CANDLE_SCHEMES.get(candle, CANDLE_SCHEMES["green_up"])
    import bisect

    import plotly.graph_objects as go

    ohlc_cols = [c for c in ("Open", "High", "Low", "Close") if c in ohlc.columns]
    df_full = ohlc.dropna(subset=ohlc_cols or ["Close"]).copy()
    df = df_full
    if display_from is not None:
        df = df[df.index >= pd.to_datetime(display_from)]
    if display_to is not None:
        df = df[df.index < pd.to_datetime(display_to) + pd.Timedelta(days=1)]
    if df.empty:
        raise ValueError(i18n.T("沒有 K 線數據", "No candlestick data"))
    frame_labels, frame_end_pos, is_hourly = _kline_frame_info(df)
    n_frames = len(frame_labels)
    if frame_ms is None:
        # 全年播完約 10 秒，唔會太快或太慢
        frame_ms = min(500, max(30, 10000 // max(n_frames, 1)))
    if initial_index is None:
        initial_index = n_frames - 1
    initial_index = max(0, min(int(initial_index), n_frames - 1))

    price_range = float(df["High"].max() - df["Low"].min())
    if not np.isfinite(price_range) or price_range <= 0:
        price_range = 1.0
    y_lo = float(df["Low"].min()) - 0.06 * price_range
    y_hi = float(df["High"].max()) + 0.06 * price_range
    x_fmt = "%Y-%m-%d %H:%M" if is_hourly else "%Y-%m-%d"

    # --- B／S 標記：先按（蠟燭，方向）分組（同靜態圖一樣），再計每組屬於邊格 ---
    markers = []  # (frame_idx, candle_date, side, y, hover_text)
    if trades is not None and not trades.empty and "ticker" in trades.columns:
        sub = trades[trades["ticker"] == ticker]
        grouped: dict[tuple, list[str]] = {}
        for row in sub.itertuples():
            candle_date = _period_candle_index(df.index, row.date)
            if candle_date is None or candle_date not in df.index:
                continue
            side = str(row.side).upper()
            key = (candle_date, side)
            grouped.setdefault(key, []).append(
                _trade_line(row.date, side, row.shares, row.price, row.amount, is_hourly)
            )
        for (candle_date, side), lines in grouped.items():
            is_buy = side == "BUY"
            y = float(df.loc[candle_date, "Low"]) - 0.02 * price_range if is_buy else \
                float(df.loc[candle_date, "High"]) + 0.02 * price_range
            pos = int(df.index.get_indexer([candle_date])[0])
            # 第一格包埋呢支蠟燭（frame_end_pos 係遞增）
            fidx = bisect.bisect_left(frame_end_pos, pos)
            if fidx >= n_frames:
                continue
            markers.append((fidx, candle_date, side, y, "<br>".join(lines)))
    # 交易文字綁喺蠟燭上面（同 kline_figure 一樣：hovermode="x unified" 會將最近嗰個
    # B/S 標記拉入任何 tooltip，日期對唔上；標記本身 hoverinfo="skip"，見 _traces）。
    trade_text_by_candle: dict = {}
    if trades is not None and not trades.empty and "ticker" in trades.columns:
        _sub = trades[trades["ticker"] == ticker]
        if not _sub.empty:
            _grouped: dict[tuple, list[str]] = {}
            for _row in _sub.itertuples():
                _cd = _period_candle_index(df.index, _row.date)
                if _cd is None or _cd not in df.index:
                    continue
                _side = str(_row.side).upper()
                _grouped.setdefault((_cd, _side), []).append(
                    _trade_line(_row.date, _side, _row.shares, _row.price, _row.amount, is_hourly)
                )
            for (_cd, _side), _lines in _grouped.items():
                _prev = trade_text_by_candle.get(_cd, "")
                _joined = "<br>".join(_lines)
                trade_text_by_candle[_cd] = (_prev + "<br>" + _joined) if _prev else ("<br>" + _joined)

    def _title(i: int) -> str:
        d = frame_labels[i].strftime("%Y-%m-%d")
        n_b = sum(1 for m in markers if m[0] <= i and m[2] == "BUY")
        n_s = sum(1 for m in markers if m[0] <= i and m[2] == "SELL")
        return f"{ticker} {i18n.tc(name)} {_freq(freq_label)} — {d} | B {n_b} · S {n_s}".strip()

    def _traces(i: int) -> list:
        end = frame_end_pos[i]
        sub = df.iloc[:end + 1]
        # 交易文字綁喺蠟燭上面（同 kline_figure 一樣嘅原因：hovermode="x unified"
        # 會將最近嗰個 B/S 標記拉入任何 tooltip，日期對唔上；標記本身 hoverinfo="skip"）。
        sub_trade = [trade_text_by_candle.get(_d, "") for _d in sub.index]
        traces = [
            go.Candlestick(
                x=sub.index, open=sub["Open"], high=sub["High"], low=sub["Low"],
                close=sub["Close"], name=i18n.T("K 線", "Candles"),
                increasing_line_color=up_c, increasing_fillcolor=up_c,
                decreasing_line_color=down_c, decreasing_fillcolor=down_c,
                customdata=sub_trade,
                hovertemplate=_ohlc_hover(x_fmt),
            ),
        ]
        for side, color, letter in (("BUY", "#43a047", "B"), ("SELL", "#e53935", "S")):
            pts = [m for m in markers if m[0] <= i and m[2] == side]
            traces.append(go.Scatter(
                x=[m[1] for m in pts], y=[m[3] for m in pts],
                mode="markers+text",
                text=[letter] * len(pts), textposition="middle center",
                textfont=dict(color="white", size=11),
                marker=dict(size=20, color=color, line=dict(color="white", width=1)),
                name=i18n.T("買入", "Buy") if side == "BUY" else i18n.T("賣出", "Sell"), showlegend=False,
                hoverinfo="skip",
            ))
        return traces

    frames = []
    for i in range(n_frames):
        frames.append(go.Frame(
            data=_traces(i),
            name=frame_labels[i].strftime("%Y-%m-%d"),
            layout=go.Layout(title=dict(text=_title(i), x=0, xanchor="left",
                                        font=dict(size=15))),
        ))

    rangebreaks = [
        dict(bounds=["sat", "mon"]),
        dict(values=[
            "2025-01-01", "2025-01-29", "2025-01-30", "2025-01-31",
            "2025-04-04", "2025-04-18", "2025-04-21",
            "2025-05-01", "2025-05-05", "2025-07-01",
            "2025-10-01", "2025-10-07", "2025-10-29",
            "2025-12-25", "2025-12-26",
        ]),
    ]
    if is_hourly:
        rangebreaks.append(dict(bounds=[16.5, 9.5], pattern="hour"))
        rangebreaks.append(dict(bounds=[12.5, 13], pattern="hour"))

    fig = go.Figure(
        data=_traces(initial_index),
        frames=frames,
        layout=go.Layout(
            title=dict(text=_title(initial_index), x=0, xanchor="left",
                       font=dict(size=15)),
            hovermode="x unified",
            height=560,
            margin=dict(l=20, r=60, t=90, b=40),
            legend=dict(orientation="h", y=1.02, x=0),
            xaxis=dict(range=[df.index[0], df.index[-1]], rangebreaks=rangebreaks, zeroline=False),
            yaxis=dict(range=[y_lo, y_hi], title_text=i18n.T("價格 (HKD)", "Price (HKD)"), side="right", zeroline=False),
            updatemenus=[
                dict(
                    type="buttons", showactive=False,
                    y=1.12, x=1.0, xanchor="right", yanchor="top",
                    buttons=[
                        dict(
                            label=i18n.T("▶ 播放", "▶ Play"), method="animate",
                            args=[None, {"frame": {"duration": frame_ms, "redraw": True},
                                        "fromcurrent": True, "mode": "immediate",
                                        "transition": {"duration": 0}}],
                        ),
                        dict(
                            label=i18n.T("⏸ 暫停", "⏸ Pause"), method="animate",
                            args=[[None], {"frame": {"duration": 0, "redraw": False},
                                            "mode": "immediate",
                                            "transition": {"duration": 0}}],
                        ),
                        dict(
                            label=i18n.T("↺ 由頭播", "↺ Restart"), method="animate",
                            args=[None, {"frame": {"duration": frame_ms, "redraw": True},
                                        "fromcurrent": False, "mode": "immediate",
                                        "transition": {"duration": 0}}],
                        ),
                    ],
                ),
            ],
        ),
    )
    return fig


def trade_heatmap_figure(
    trades: pd.DataFrame,
    trading_dates: pd.DatetimeIndex,
    names: dict | None = None,
    title: str | None = None,
) -> "go.Figure":
    """買賣熱力圖：行 = 股票，列 = 2025 年交易日（2025-01-01 → 2025-12-31）。
    每格：BUY 綠色、SELL 紅色、冇交易深灰。滑鼠移到邊格就顯示嗰單交易嘅股數、
    成交價同原因（觸發訊號）。底色跟 ui_theme 嘅 Plotly 模板（深色 / 淺色）。
    只列出有交易嘅股票（同 K 線下拉一樣：冇買賣過嘅唔列出嚟），按代碼升序排列。
    trades：回測交易記錄（date / ticker / side / shares / price / amount / detail）。
    trading_dates：2025 年交易日（例如 test_prices.index，246 日）。
    注意：同一隻股票同一日最多一單交易（回測有去重），所以每格最多一個 BUY／SELL。"""
    import plotly.graph_objects as go

    if title is None:
        title = i18n.T("買賣熱力圖（2025 年）", "Trade heatmap (2025)")
    no_trade = i18n.T("冇交易", "No trade")
    names = names or {}
    # 去重（如果傳入嘅係小時線 index，normalize 之後每日會有 7 個重複，要去重返 246 日）。
    days = pd.to_datetime(trading_dates).normalize().drop_duplicates()
    tickers = sorted(trades["ticker"].unique().tolist()) if not trades.empty else []
    if not tickers or len(days) == 0:
        # 冇交易：返一張得標題嘅空圖（app 嗰邊會顯示 st.info，呢個只係防禦）。
        return go.Figure(
            layout=go.Layout(
                title=dict(text=title, x=0, xanchor="left",
                           font=dict(size=15)),
                height=220,
                annotations=[dict(text=i18n.T("2025 年冇交易", "No trades in 2025"), x=0.5, y=0.5,
                                  xref="paper", yref="paper", showarrow=False,
                                  font=dict(size=14))],
            )
        )
    labels = [f"{t} {i18n.tc(names.get(t, ''))}".strip() for t in tickers]
    ticker_to_row = {t: r for r, t in enumerate(tickers)}
    day_to_col = {d: j for j, d in enumerate(days)}
    n_rows, n_cols = len(tickers), len(days)
    z = [[0] * n_cols for _ in range(n_rows)]
    text = [
        [f"{d.strftime('%Y-%m-%d')} {labels[r]}<br>{no_trade}" for d in days]
        for r in range(n_rows)
    ]
    for _, row in trades.iterrows():
        t = str(row["ticker"])
        d = pd.Timestamp(row["date"]).normalize()
        if t not in ticker_to_row or d not in day_to_col:
            continue
        r, c = ticker_to_row[t], day_to_col[d]
        side = str(row["side"]).upper()
        z[r][c] = 1 if side == "BUY" else -1
        side_cn = i18n.T("買入", "Buy") if side == "BUY" else i18n.T("賣出", "Sell")
        detail = str(row.get("detail", "") or "")
        reason = f"<br>{i18n.T('原因：', 'Reason: ')}{i18n.tc(detail)}" if detail else ""
        text[r][c] = (
            f"{d.strftime('%Y-%m-%d')} {labels[r]}<br>"
            f"{side_cn} {int(row['shares']):,} {i18n.T('股', 'sh')} @ {float(row['price']):.2f}<br>"
            f"{i18n.T('成交金額', 'Amount')} HK${float(row['amount']):,.2f}{reason}"
        )
    # X 軸只標月份（每月第一個交易日），唔係逐日標，唔會擠埋一堆。
    month_starts, month_labels, seen = [], [], set()
    for d in days:
        key = (d.year, d.month)
        if key not in seen:
            seen.add(key)
            month_starts.append(d)
            month_labels.append(d.strftime("%b") if i18n.is_en() else f"{d.month}月")
    fig = go.Figure(
        data=go.Heatmap(
            x=days, y=labels, z=z, text=text,
            hovertemplate="%{text}<extra></extra>",
            colorscale=[
                [0.0, "#c62828"],   # SELL 紅
                [0.5, "rgba(128, 128, 128, 0.14)"],   # 冇交易：中性灰（深淺主題都適用）
                [1.0, "#2e7d32"],   # BUY 綠
            ],
            zmin=-1, zmax=1,
            xgap=1, ygap=2,
            colorbar=dict(
                tickvals=[-1, 0, 1], ticktext=[i18n.T("賣出", "Sell"), no_trade, i18n.T("買入", "Buy")],
            ),
            showscale=True,
        ),
        layout=go.Layout(
            title=dict(text=title, x=0, xanchor="left",
                       font=dict(size=15)),
            height=max(220, 90 + 36 * n_rows),
            margin=dict(l=180, r=70, t=70, b=50),
            xaxis=dict(
                tickmode="array", tickvals=month_starts, ticktext=month_labels, zeroline=False,
            ),
            yaxis=dict(
                autorange="reversed", zeroline=False,
            ),
        ),
    )
    return fig


def kline_figure(
    ohlc: pd.DataFrame,
    ticker: str,
    freq_label: str = "日K",
    name: str = "",
    mas: tuple[str, ...] = (),
    show_boll: bool = False,
    show_macd: bool = False,
    trades: pd.DataFrame | None = None,
    display_from: str | None = None,
    display_to: str | None = None,
    candle: str = "green_up",
) -> "go.Figure":
    """富途式互動 K 線圖：蠟燭 + 成交量，滑鼠移到邊支蠟燭就會顯示嗰日／嗰月／
    嗰年嘅開／高／低／收／成交量。升 = 綠色，跌 = 紅色（2026-11-18 起全站統一綠升紅跌）。
    X 軸只顯示交易日（跳過星期六／日同 2025 年港股假期，唔會留空位）。
    成交量有數據先至顯示副圖，冇數據（例如 mock）就唔畫，唔會留空框。
    mas：要顯示嘅均線，例如 ("MA5", "MA10", "MA20")，用家喺 app 勾選。
    show_boll：BOLL (20, 2σ) 上／中／下三條線。show_macd：下面加 MACD (12,26,9) 副圖。
    trades：回測交易記錄（date / ticker / side / price / shares / amount），
    會喺買入嗰支蠟燭下面畫綠色 B、賣出嗰支蠟燭上面畫紅色 S。
    display_from / display_to：只顯示呢段日期嘅蠟燭（例如 2025 年回測 tab 只睇
    2025-01-01 → 2025-12-31），技術指標仍然用成段歷史計，
    唔會因為得 246 日就出唔到 MA250。"""
    up_c, down_c = CANDLE_SCHEMES.get(candle, CANDLE_SCHEMES["green_up"])
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    ohlc_cols = [c for c in ("Open", "High", "Low", "Close") if c in ohlc.columns]
    df_full = ohlc.dropna(subset=ohlc_cols or ["Close"]).copy()
    # display_from / display_to：只顯示呢段日期嘅蠟燭（例如 2025 年回測 tab 只睇
    # 2025-01-01 → 2025-12-31），但均線／BOLL／MACD 用成段歷史計，
    # 例如 2025 年 1 月嘅 MA250 要用 2024 年收市價先計得出，唔係得 246 日就永遠出唔到。
    df = df_full
    if display_from is not None:
        df = df[df.index >= pd.to_datetime(display_from)]
    if display_to is not None:
        # 用「< 下一日 00:00」唔係「<= 當日 00:00」，否則小時K 嘅 2025-12-31
        # 嗰幾枝（10:30／11:30／12:00）會全部俾人濾走。日K 唔受影響（日K index 係午夜）。
        df = df[df.index < pd.to_datetime(display_to) + pd.Timedelta(days=1)]
    if df.empty:
        raise ValueError(i18n.T("沒有 K 線數據", "No candlestick data"))
    # 小時K：index 帶鐘數，hover 要顯示埋時間，X 軸要隱藏非交易時段。
    is_hourly = bool(len(df) and ((df.index.hour != 0) | (df.index.minute != 0)).any())
    x_fmt = "%Y-%m-%d %H:%M" if is_hourly else "%Y-%m-%d"
    close = df["Close"]
    close_full = df_full["Close"]
    title = f"{ticker} {i18n.tc(name)} {_freq(freq_label)}".strip()
    # 成交量：有數據先至有副圖；冇數據（例如 mock 嘅 Volume 全部係 0）就成個副圖都唔畫。
    has_vol = "Volume" in df.columns and bool((df["Volume"] > 0).any())
    vol_row = 2 if has_vol else None
    macd_row = (2 if has_vol else 1) + 1 if show_macd else None
    n_rows = 1 + (1 if has_vol else 0) + (1 if show_macd else 0)
    heights = [0.72] + ([0.28] if has_vol else []) + ([0.28] if show_macd else [])
    if show_macd and has_vol:
        heights = [0.60, 0.12, 0.28]
    # --- 買賣點文字（綁喺蠟燭上面，唔係綁喺 B/S 標記上面）---
    # 交易文字嘅日期格式見 _trade_label_date：日K 只顯示日期（2026-11-12 用家要求，
    # 每日再平衡唔需要鐘數）；小時K 顯示日期＋鐘數（轉返 HKT，先至對得上蠟燭嘅時間）。
    # 原因：hovermode="x unified" 會將每個 trace 離滑鼠最近嗰點都拉入同一個 tooltip，
    # B/S 標記得返幾點，hover 邊支蠟燭都會顯示最近嗰個標記嘅交易（例如 hover 1 月 27 號
    # 嗰支蠟燭，tooltip 底都會出「2025-02-06 16:00 賣出」——日期對唔上，令人誤會）。
    # 修正：交易文字經 customdata 綁喺嗰支蠟燭本身，hover 邊支蠟燭先出嗰支嘅交易；
    # B/S 標記本身設 hoverinfo="skip"（淨係視覺標記，唔再出 tooltip）。
    trade_text_by_candle: dict = {}
    if trades is not None and not trades.empty and "ticker" in trades.columns:
        _sub = trades[trades["ticker"] == ticker]
        if not _sub.empty:
            _grouped: dict[tuple, list[str]] = {}
            for _row in _sub.itertuples():
                _cd = _period_candle_index(df.index, _row.date)
                if _cd is None or _cd not in df.index:
                    continue
                _side = str(_row.side).upper()
                _grouped.setdefault((_cd, _side), []).append(
                    _trade_line(_row.date, _side, _row.shares, _row.price, _row.amount, is_hourly)
                )
            for (_cd, _side), _lines in _grouped.items():
                _prev = trade_text_by_candle.get(_cd, "")
                _joined = "<br>".join(_lines)
                trade_text_by_candle[_cd] = (_prev + "<br>" + _joined) if _prev else ("<br>" + _joined)
    trade_customdata = [trade_text_by_candle.get(_d, "") for _d in df.index]
    fig = make_subplots(
        rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=heights,
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"], low=df["Low"],
            close=df["Close"], name=i18n.T("K 線", "Candles"),
            increasing_line_color=up_c, increasing_fillcolor=up_c,
            decreasing_line_color=down_c, decreasing_fillcolor=down_c,
            customdata=trade_customdata,
            hovertemplate=_ohlc_hover(x_fmt),
        ),
        row=1, col=1,
    )
    # --- 均線（圖例顯示最新數值，似富途頂部嘅 "MA5 16.72"）---
    for ma in mas:
        period = _MA_PERIODS.get(ma)
        if period is None:
            continue
        series = close_full.rolling(period).mean().reindex(df.index)
        if series.dropna().empty:
            continue
        last_ma = float(series.dropna().iloc[-1])
        fig.add_trace(
            go.Scatter(
                x=df.index, y=series, name=f"{ma} {last_ma:.2f}", mode="lines",
                line=dict(color=_MA_COLORS[ma], width=1.2),
                hovertemplate=f"{_date_hover(x_fmt)}<br>{ma}{_sep()}%{{y:.2f}}<extra></extra>",
            ),
            row=1, col=1,
        )
    # --- BOLL (20, 2σ) ---
    if show_boll:
        mid = close_full.rolling(20).mean().reindex(df.index)
        std = close_full.rolling(20).std().reindex(df.index)
        upper = mid + 2 * std
        lower = mid - 2 * std
        if not mid.dropna().empty:
            b_up = i18n.T("BOLL 上軌", "BOLL upper")
            b_mid = i18n.T("BOLL 中軌", "BOLL middle")
            b_lo = i18n.T("BOLL 下軌", "BOLL lower")
            fig.add_trace(
                go.Scatter(x=df.index, y=upper, name=b_up, mode="lines",
                           line=dict(color="#90a4ae", width=1.0),
                           hovertemplate=f"{_date_hover(x_fmt)}<br>{b_up}{_sep()}%{{y:.2f}}<extra></extra>"),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=mid, name=f"{b_mid} (MA20)", mode="lines",
                           line=dict(color="#78909c", width=1.0, dash="dot"),
                           hovertemplate=f"{_date_hover(x_fmt)}<br>{b_mid}{_sep()}%{{y:.2f}}<extra></extra>"),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=df.index, y=lower, name=b_lo, mode="lines",
                           line=dict(color="#90a4ae", width=1.0),
                           hovertemplate=f"{_date_hover(x_fmt)}<br>{b_lo}{_sep()}%{{y:.2f}}<extra></extra>"),
                row=1, col=1,
            )
    # --- 買賣點 B / S ---
    if trades is not None and not trades.empty and "ticker" in trades.columns:
        sub = trades[trades["ticker"] == ticker]
        if not sub.empty:
            price_range = float(df["High"].max() - df["Low"].min()) or 1.0
            grouped: dict[tuple, list[str]] = {}
            for row in sub.itertuples():
                candle_date = _period_candle_index(df.index, row.date)
                if candle_date is None or candle_date not in df.index:
                    continue
                side = str(row.side).upper()
                key = (candle_date, side)
                grouped.setdefault(key, []).append(
                    _trade_line(row.date, side, row.shares, row.price, row.amount, is_hourly)
                )
            for (candle_date, side), lines in grouped.items():
                is_buy = side == "BUY"
                y = float(df.loc[candle_date, "Low"]) - 0.02 * price_range if is_buy else \
                    float(df.loc[candle_date, "High"]) + 0.02 * price_range
                # hoverinfo="skip"：交易文字已經綁喺蠟燭嘅 customdata（見上面），
                # 標記本身唔再出 tooltip，否則 "x unified" 會將最近嗰個標記拉入任何 tooltip。
                fig.add_trace(
                    go.Scatter(
                        x=[candle_date], y=[y], mode="markers+text",
                        text=["B" if is_buy else "S"], textposition="middle center",
                        textfont=dict(color="white", size=11),
                        marker=dict(size=20, color="#43a047" if is_buy else "#e53935",
                                    line=dict(color="white", width=1)),
                        name=i18n.T("買入", "Buy") if is_buy else i18n.T("賣出", "Sell"), showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=1, col=1,
                )
    # --- 成交量（有數據先畫，yfinance 嘅 Volume 係股數）---
    vol_lbl = i18n.T("成交量", "Volume")
    if has_vol:
        vol_color = [up_c if c >= o else down_c for c, o in zip(df["Close"], df["Open"])]
        fig.add_trace(
            go.Bar(
                x=df.index, y=df["Volume"], name=vol_lbl, marker_color=vol_color,
                hovertemplate=f"{_date_hover(x_fmt)}<br>{vol_lbl}{_sep()}%{{y:,.0f}} {i18n.T('股', 'sh')}<extra></extra>",
            ),
            row=vol_row, col=1,
        )
    # --- MACD (12, 26, 9) ---
    if show_macd:
        ema12 = close_full.ewm(span=12, adjust=False).mean()
        ema26 = close_full.ewm(span=26, adjust=False).mean()
        dif_full = ema12 - ema26
        dea_full = dif_full.ewm(span=9, adjust=False).mean()
        dif = dif_full.reindex(df.index)
        dea = dea_full.reindex(df.index)
        hist = 2 * (dif - dea)
        macd_lbl = i18n.T("MACD 柱", "MACD hist")
        fig.add_trace(
            go.Bar(x=df.index, y=hist, name=macd_lbl,
                   marker_color=[up_c if v >= 0 else down_c for v in hist],
                   hovertemplate=f"{_date_hover(x_fmt)}<br>{macd_lbl}{_sep()}%{{y:.2f}}<extra></extra>"),
            row=macd_row, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=dif, name="DIF", mode="lines",
                       line=dict(color="#42a5f5", width=1.2),
                       hovertemplate=f"{_date_hover(x_fmt)}<br>DIF{_sep()}%{{y:.2f}}<extra></extra>"),
            row=macd_row, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=dea, name="DEA", mode="lines",
                       line=dict(color="#ff9800", width=1.2),
                       hovertemplate=f"{_date_hover(x_fmt)}<br>DEA{_sep()}%{{y:.2f}}<extra></extra>"),
            row=macd_row, col=1,
        )
    # --- 富途式外觀：深色底、價格軸喺右邊、最新價虛線、十字光標 ---
    last_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else last_close
    change = (last_close - prev_close) / prev_close if prev_close else 0.0
    change_color = up_c if change >= 0 else down_c
    title = f"{title}  {last_close:.2f}  {change:+.2%}"
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        height=620 if show_macd else 560,
        margin=dict(l=20, r=60, t=50, b=40),
        legend=dict(orientation="h", y=1.02, x=0),
    )
    # 最新價虛線（似富途右邊嗰條現價線）
    fig.add_hline(y=last_close, line_dash="dash", line_color=change_color, line_width=1,
                  row=1, col=1)
    fig.add_annotation(x=df.index[-1], y=last_close, text=f"{last_close:.2f}",
                       xref="x", yref="y", showarrow=False, xanchor="left",
                       bgcolor=change_color, font=dict(color="white", size=11),
                       row=1, col=1)
    # X 軸只顯示交易日：跳過星期六／日，同埋 2025 年港股假期（HKEX 休市日）。
    # 唔加呢個的話，Plotly 會喺星期六／日留空位，支蠟燭之間有窿，B／S 標記都會好似移咗位。
    # 2025 年假期：元旦 1/1、農曆新年 1/29-31、清明 4/4、耶穌受難節 4/18、復活節星期一 4/21、
    # 勞動節 5/1、佛誕 5/5、香港特區成立紀念日 7/1、國慶 10/1、中秋節後翌日 10/7、重陽節 10/29、
    # 聖誕節 12/25、聖誕節後第一個周日 12/26。2025 年之前嘅假期未列，EDA 長圖入面會有細窿。
    rangebreaks = [
        dict(bounds=["sat", "mon"]),
        dict(values=[
            "2025-01-01", "2025-01-29", "2025-01-30", "2025-01-31",
            "2025-04-04", "2025-04-18", "2025-04-21",
            "2025-05-01", "2025-05-05", "2025-07-01",
            "2025-10-01", "2025-10-07", "2025-10-29",
            "2025-12-25", "2025-12-26",
        ]),
    ]
    if is_hourly:
        # 小時K：隱藏收市後到第二朝開市前（16:30 → 09:30）同午市休市（12:30 → 13:00），
        # 等蠟燭連續，唔會留大段空位。界線避開真實蠟燭時間（10:30／11:30／12:00／14:00／15:00／16:00）。
        rangebreaks.append(dict(bounds=[16.5, 9.5], pattern="hour"))
        rangebreaks.append(dict(bounds=[12.5, 13], pattern="hour"))
    fig.update_xaxes(rangebreaks=rangebreaks)
    # 價格／成交量／MACD 軸放右邊（富途做法），十字光標（spike）跟住滑鼠
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor",
                     spikethickness=1, spikecolor="#888888", zeroline=False)
    fig.update_yaxes(title_text=i18n.T("價格 (HKD)", "Price (HKD)"), row=1, col=1, side="right",
                     showspikes=True, spikemode="across", spikesnap="cursor",
                     spikethickness=1, spikecolor="#888888", zeroline=False)
    if has_vol:
        fig.update_yaxes(title_text=vol_lbl, row=vol_row, col=1, side="right", zeroline=False)
    if show_macd:
        fig.update_yaxes(title_text="MACD", row=macd_row, col=1, side="right", zeroline=False)
    return fig
