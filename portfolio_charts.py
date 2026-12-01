"""階段 2 圖表：推薦權重餅圖、有效前沿、樣本內累計淨值曲線。

圖內標籤用英文，避免沒有中文字體的機器出現「豆腐格」；
中文（股票名稱、策略說明）留給網頁表格與說明文字。
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

import i18n

def _PALETTE(i: int) -> str:
    """分類色：跟 matplotlib 主題 (ui_theme.apply_chart_theme) 嘅 axes.prop_cycle。"""
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return colors[i % len(colors)]


def weight_pie_chart(
    weights: pd.Series,
    title: str = "Recommended portfolio weights",
    min_weight: float = 1e-4,
    figsize: tuple[float, float] = (7.2, 5.0),
) -> plt.Figure:
    """權重餅圖；權重 <= min_weight 的標的視為未持有，不畫入餅圖。"""
    series = weights[weights > min_weight].sort_values(ascending=False)
    if series.empty:
        series = pd.Series([1.0], index=["Cash"])

    colors = [_PALETTE(i % 10) for i in range(len(series))]
    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    wedges, _texts, autotexts = ax.pie(
        series.to_numpy(dtype=float),
        colors=colors,
        startangle=90,
        counterclock=False,
        pctdistance=0.75,
        autopct=lambda pct: (f"{pct:.0f}%" if pct >= 6 else ""),
        wedgeprops={"linewidth": 0.8, "edgecolor": plt.rcParams["axes.facecolor"]},
        textprops={"fontsize": 9, "color": "white", "weight": "bold"},
    )
    from matplotlib.colors import to_rgb

    for wedge, text in zip(wedges, autotexts):
        r, g, b = to_rgb(wedge.get_facecolor())
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        text.set_color("#0F172A" if lum > 0.62 else "white")

    legend_labels = [f"{ticker}  {weight:.1%}" for ticker, weight in series.items()]
    ax.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.98, 0.5),
        fontsize=8,
        frameon=False,
    )
    ax.set_title(title, fontsize=11)
    ax.axis("equal")
    fig.tight_layout()
    return fig


def _merge_markers(markers: list[dict], tol: float = 1e-4) -> list[dict]:
    """把座標幾乎相同的標記點合併成一個，避免圖上文字重疊。

    例如風險等級為平穩型時，「最大 Sharpe 點」與「推薦點」是同一個解。
    """
    merged: list[dict] = []
    for marker in markers:
        for existing in merged:
            same_vol = abs(existing["annual_volatility"] - marker["annual_volatility"]) <= tol
            same_ret = abs(existing["annual_return"] - marker["annual_return"]) <= tol
            if same_vol and same_ret:
                short = marker["label"].split(" (")[0]
                if short not in existing["label"]:
                    existing["label"] = f"{existing['label']} = {short}"
                break
        else:
            merged.append(dict(marker))
    return merged


def efficient_frontier_chart(
    scatter: pd.DataFrame,
    markers: list[dict],
    envelope: pd.DataFrame | None = None,
    title: str = "Efficient frontier approximation (random portfolios)",
    figsize: tuple[float, float] = (11.0, 6.2),
) -> plt.Figure:
    """有效前沿散點圖：顏色代表 Sharpe，並標出三個關鍵點。"""
    markers = _merge_markers(markers)
    fig, ax = plt.subplots(figsize=figsize, dpi=120)

    if not scatter.empty:
        points = ax.scatter(
            scatter["annual_volatility"],
            scatter["annual_return"],
            c=scatter["sharpe"],
            cmap="viridis",
            s=7,
            alpha=0.55,
            linewidths=0,
            label="Random feasible portfolios",
        )
        cbar = fig.colorbar(points, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label("Sharpe ratio", fontsize=8)

    if envelope is not None and not envelope.empty:
        ax.plot(
            envelope["annual_volatility"],
            envelope["annual_return"],
            color=plt.rcParams["text.color"],
            linewidth=1.4,
            linestyle="--",
            label="Efficient frontier (approx.)",
            zorder=4,
        )

    for marker in markers:
        ax.scatter(
            marker["annual_volatility"],
            marker["annual_return"],
            s=140,
            color=marker["color"],
            edgecolor="white",
            linewidth=1.2,
            zorder=6,
            label=marker["label"],
        )
        ax.annotate(
            marker["label"],
            xy=(marker["annual_volatility"], marker["annual_return"]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8,
            color=marker["color"],
            weight="bold",
        )

    ax.set_xlabel("Annualised volatility (risk)")
    ax.set_ylabel("Annualised expected return")
    ax.set_title(title, fontsize=11)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(alpha=0.28, linewidth=0.6)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def cumulative_curve_chart(
    curves: dict[str, pd.Series],
    title: str = "In-sample cumulative value (fixed weights, start = 100)",
    note: str = "Not a strict walk-forward backtest",
    figsize: tuple[float, float] = (11.0, 4.8),
) -> plt.Figure:
    """樣本內固定權重組合的累計淨值曲線（含基準對照）。"""
    fig, ax = plt.subplots(figsize=figsize, dpi=120)

    for i, (label, series) in enumerate(curves.items()):
        ax.plot(
            series.index,
            series.to_numpy(dtype=float),
            linewidth=1.6 if i == 0 else 1.2,
            linestyle="-" if i == 0 else "--",
            color=_PALETTE(i % 10),
            label=label,
        )

    ax.axhline(100.0, color="#888888", linewidth=0.8, linestyle=":", zorder=0)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio value (start = 100)")
    ax.set_title(f"{title}\n{note}", fontsize=11)
    ax.grid(alpha=0.28, linewidth=0.6)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def drawdown_chart(
    nav: pd.Series,
    title: str = "Drawdown of the recommended portfolio (in-sample)",
    figsize: tuple[float, float] = (11.0, 3.2),
) -> plt.Figure:
    """回撤曲線（附加圖，方便對照最大回撤數值）。"""
    series = pd.Series(nav, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if series.empty:
        raise ValueError("nav series is empty")
    running_max = series.cummax()
    drawdown = pd.Series(
        np.where(running_max > 0, series / running_max - 1.0, 0.0),
        index=series.index,
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.fill_between(drawdown.index, drawdown.to_numpy(dtype=float), 0.0, color="#F87171", alpha=0.35)
    ax.plot(drawdown.index, drawdown.to_numpy(dtype=float), color="#F87171", linewidth=1.0)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(alpha=0.28, linewidth=0.6)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def ml_vs_history_chart(
    history_returns: pd.Series,
    ml_returns: pd.Series,
    title: str = "ML predicted annual return vs historical annual return",
    figsize: tuple[float, float] = (11.5, 4.6),
) -> plt.Figure:
    """階段 3：ML 年化預測收益 vs 歷史年化收益的分組柱狀圖。"""
    labels = list(history_returns.index)
    x = np.arange(len(labels))
    ml_aligned = ml_returns.reindex(history_returns.index)

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.bar(x - 0.2, history_returns.to_numpy(dtype=float), width=0.4, color="#4C8DFF",
           label="Historical annualised return")
    ax.bar(x + 0.2, ml_aligned.to_numpy(dtype=float, na_value=np.nan), width=0.4, color="#A78BFA",
           label="ML prediction (5-day x 50)")
    ax.axhline(0.0, color="#5B6678", linewidth=0.8)

    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Per annum")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", alpha=0.28, linewidth=0.6)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 投資記錄（模擬持倉）
# ---------------------------------------------------------------------------
def portfolio_value_chart(
    daily_portfolio: pd.DataFrame,
    title: str = "Daily portfolio value (simulated holdings)",
    figsize: tuple[float, float] = (11.5, 4.8),
) -> plt.Figure:
    """每日組合市值：持倉市值 + 現金堆疊，另畫總市值線。"""
    if daily_portfolio is None or daily_portfolio.empty:
        raise ValueError("daily_portfolio is empty")

    dates = daily_portfolio.index
    holdings_value = daily_portfolio["holdings_value"].to_numpy(dtype=float)
    cash = daily_portfolio["cash"].to_numpy(dtype=float)
    total_value = daily_portfolio["total_value"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.stackplot(
        dates,
        holdings_value,
        cash,
        labels=["Holdings market value", "Cash"],
        colors=["#4C8DFF", "#F2B84B"],
        alpha=0.75,
    )
    ax.plot(dates, total_value, color=plt.rcParams["text.color"], linewidth=1.3, label="Total portfolio value")

    ax.set_title(f"{title} — final value {total_value[-1]:,.0f} HKD", fontsize=11)
    ax.set_ylabel("HKD")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:.1f}M"))
    ax.grid(alpha=0.28, linewidth=0.6)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _prepare_portfolio_vs_hsi(
    daily_portfolio: pd.DataFrame,
    hsi_prices: pd.Series,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Validate and align daily portfolio close values against HSI benchmark."""
    if daily_portfolio is None or daily_portfolio.empty:
        raise ValueError("daily_portfolio is empty")
    dp = daily_portfolio.copy()
    dp.index = pd.to_datetime(dp.index)
    if len(dp) and ((dp.index.hour != 0) | (dp.index.minute != 0)).any():
        dp = dp.groupby(dp.index.date).last()
        dp.index = pd.to_datetime(dp.index)
    dp = dp.sort_index()
    total_value = dp["total_value"].to_numpy(dtype=float)
    if len(total_value) == 0 or not np.isfinite(total_value[0]) or total_value[0] <= 0:
        raise ValueError("daily_portfolio initial total_value must be finite and positive")

    hsi = pd.Series(hsi_prices, dtype=float).replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    if hsi.empty:
        raise ValueError("hsi_prices is empty")
    hsi.index = pd.to_datetime(hsi.index)

    dates = pd.to_datetime(dp.index)
    port_ret = total_value / total_value[0] - 1.0
    hsi_aligned = hsi.reindex(dates, method="ffill").fillna(hsi.iloc[0])
    hsi_start = float(hsi_aligned.iloc[0])
    if not np.isfinite(hsi_start) or hsi_start <= 0:
        raise ValueError("hsi_prices initial value must be finite and positive")
    hsi_ret = hsi_aligned.to_numpy(dtype=float) / hsi_start - 1.0
    return dates, port_ret, hsi_ret


def portfolio_vs_hsi_chart(
    daily_portfolio: pd.DataFrame,
    hsi_prices: pd.Series,
    title: str = "Daily portfolio cumulative return vs Hang Seng Index (2025)",
    figsize: tuple[float, float] = (11.5, 4.8),
) -> plt.Figure:
    """組合 vs 恆指：兩條線都係累計回報 %，由 2025 年第一個交易日 0% 起計。

    圖內文字用英文（同 repo 其他 matplotlib 圖一樣），因為 matplotlib
    預設字體 DejaVu Sans 冇中文字，中文標題喺 Windows 都會變成方格；
    中文結論放喺 Streamlit caption（瀏覽器識得顯示中文）。

    Y 軸下限唔係死板噉鎖死 0%：2025 年 4 月組合同恆指都跌穿過 0%
    （組合約 -9%、恆指約 -4%），鎖死 0% 會將嗰段跌幅裁走，所以下限
    係 min(0%, 兩條線最低點) 再留少少位，成段走勢先睇得晒。
    """
    dates, port_ret, hsi_ret = _prepare_portfolio_vs_hsi(daily_portfolio, hsi_prices)

    port_final, hsi_final = float(port_ret[-1]), float(hsi_ret[-1])
    diff = port_final - hsi_final
    if diff >= 0:
        verdict = f"Portfolio beats HSI by {diff * 100:.1f}pp"
    else:
        verdict = f"HSI beats Portfolio by {abs(diff) * 100:.1f}pp"

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.plot(dates, port_ret, color="#4C8DFF", linewidth=1.6, label=f"Portfolio (Bot suggestion) {port_final:+.1%}")
    ax.plot(dates, hsi_ret, color="#F2B84B", linewidth=1.6, linestyle="--",
            label=f"Hang Seng Index (HSI) {hsi_final:+.1%}")
    ax.axhline(0.0, color="#5B6678", linewidth=0.8)

    ax.set_title(f"{title} — Portfolio {port_final:+.1%} vs HSI {hsi_final:+.1%}, {verdict}", fontsize=11)
    ax.set_ylabel("Cumulative return")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    lo = min(0.0, float(np.nanmin(port_ret)), float(np.nanmin(hsi_ret))) - 0.02
    hi = max(float(np.nanmax(port_ret)), float(np.nanmax(hsi_ret))) + 0.02
    ax.set_ylim(lo, hi)
    ax.grid(alpha=0.28, linewidth=0.6)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def portfolio_vs_hsi_animated(
    daily_portfolio: pd.DataFrame,
    hsi_prices: pd.Series,
    frame_ms: int = 40,
    title: str | None = None,
    initial_index: int | None = None,
) -> "go.Figure":
    """動畫版組合 vs 恆指：Plotly frames + 播放掣，似一條片咁由 2025-01-02
    逐日畫到 2025-12-31（同靜態版 portfolio_vs_hsi_chart 一樣，兩條線都係累計回報 %，
    由 2025 年第一個交易日 0% 起計）。

    - 每個交易日一格（2025 年共 246 格），每格 40ms，全年播完約 10 秒。
    - 撳 ▶ 播放會由而家停嗰格繼續播（fromcurrent=True）：暫停之後撳佢會由暫停嗰日繼續，
      唔會跳返去頭。想由 2025-01-02 由頭播就撳 ↺ 由頭播（fromcurrent=False）。播完之後
      撳 ▶ 唔會郁（已經喺尾格），要撳 ↺ 由頭播先會重播。
    - ▶ 同 ↺ 都要 mode="immediate"（2026-11-12 修正）：冇呢個設定嗰陣 Plotly 預設
      mode="afterall"，撳掣會排隊等上一個動畫完先執行，播完之後撳 ↺ 會冇反應；
      immediate 會即刻打斷而家嘅動畫（如果有）並即刻執行。⏸ 本來已經係 immediate。
    - 拖動日期唔用 Plotly 內置時間軸（喺 Streamlit 入面拖唔郁），改用 app 嘅
      Streamlit 日期 slider（可靠）；initial_index 就係嗰個 slider 揀嘅日子，
      圖一開就畫到嗰日為止。app 嘅 slider 預設第一日（2025-01-02），圖一開只係起點，
      撳 ▶ 先會由頭播到尾——預設最後一日嗰陣，圖已經喺尾格，撳 ▶（由而家嗰格繼續）
      會即刻完，睇落似播唔到。
    - 每格嘅標題會更新做嗰日日期同嗰日嘅組合／恆指累計回報。
    - X 軸（全年）同 Y 軸（兩條線全段最低／最高）固定，唔會隨住播而縮放，條線先唔會跳。
    - 小時線輸入會先重抽樣做每日收市（每日最後一枝），同指標計法一致。
    - 播放掣放右上角，標題靠左，唔會再遮住標題同圖例。
    """
    import plotly.graph_objects as go

    if title is None:
        title = i18n.T("組合 vs 恆指（2025 年動畫）", "Portfolio vs HSI (2025 animation)")
    port_lbl, hsi_lbl = i18n.T("組合", "Portfolio"), i18n.T("恆指", "HSI")
    date_lbl, sep = i18n.T("日期", "Date"), i18n.T("：", ": ")

    # --- 每日收市組合（小時線 → 每日最後一枝）同每日恆指，對齊到同一日 ---
    dates, port_ret, hsi_ret = _prepare_portfolio_vs_hsi(daily_portfolio, hsi_prices)

    # --- Y 軸固定（同靜態版一樣：下限 min(0%, 最低點) - 2pp，上限最高點 + 2pp）---
    lo = min(0.0, float(np.nanmin(port_ret)), float(np.nanmin(hsi_ret))) - 0.02
    hi = max(float(np.nanmax(port_ret)), float(np.nanmax(hsi_ret))) + 0.02

    if initial_index is None:
        initial_index = len(dates) - 1
    initial_index = max(0, min(int(initial_index), len(dates) - 1))

    def _title(i: int) -> str:
        return (
            f"{title} — {dates[i].strftime('%Y-%m-%d')} | "
            f"{port_lbl} {port_ret[i]:+.1%} | {hsi_lbl} {hsi_ret[i]:+.1%}"
        )

    def _traces(i: int) -> list:
        n = i + 1
        return [
            go.Scatter(
                x=dates[:n], y=port_ret[:n], mode="lines",
                line=dict(color="#42a5f5", width=2.0), name=port_lbl,
                hovertemplate=f"{date_lbl}{sep}%{{x|%Y-%m-%d}}<br>{port_lbl}{sep}%{{y:.1%}}<extra></extra>",
            ),
            go.Scatter(
                x=dates[:n], y=hsi_ret[:n], mode="lines",
                line=dict(color="#ff9800", width=2.0, dash="dash"), name=hsi_lbl,
                hovertemplate=f"{date_lbl}{sep}%{{x|%Y-%m-%d}}<br>{hsi_lbl}{sep}%{{y:.1%}}<extra></extra>",
            ),
        ]

    # --- 每個交易日一格，線畫到嗰日為止 ---
    frames = []
    for i in range(len(dates)):
        frames.append(go.Frame(
            data=_traces(i),
            name=dates[i].strftime("%Y-%m-%d"),
            layout=go.Layout(title=dict(text=_title(i), x=0, xanchor="left",
                                        font=dict(size=15))),
        ))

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
            xaxis=dict(range=[dates[0], dates[-1]], zeroline=False),
            yaxis=dict(
                range=[lo, hi], tickformat=".0%", title_text=i18n.T("累計回報", "Cumulative return"),
                side="right", zeroline=False,
            ),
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
    # 0% 參考線（似靜態版嗰條黑線）
    fig.add_hline(y=0.0, line_color="#888888", line_width=0.8)
    return fig


def allocation_area_chart(
    daily_portfolio: pd.DataFrame,
    title: str = "Asset allocation over time (weights drift between rebalances)",
    figsize: tuple[float, float] = (11.5, 4.6),
) -> plt.Figure:
    """各資產權重隨時間變化的堆疊面積圖（只畫曾經持有過的標的）。"""
    weight_columns = [
        column
        for column in daily_portfolio.columns
        if column.endswith("_weight") and (daily_portfolio[column] > 0).any()
    ]

    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    if not weight_columns:
        ax.text(0.5, 0.5, "No holdings", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11)
        fig.tight_layout()
        return fig

    labels = [column[: -len("_weight")] for column in weight_columns]
    series = [daily_portfolio[column].to_numpy(dtype=float) for column in weight_columns]

    ax.stackplot(
        daily_portfolio.index,
        *series,
        labels=labels,
        colors=[_PALETTE(i % 10) for i in range(len(weight_columns))],
        alpha=0.9,
    )
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Portfolio weight")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
