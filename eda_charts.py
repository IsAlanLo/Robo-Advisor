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

_COLORMAP = plt.get_cmap("tab10")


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
    ax.bar(x - 0.2, ann_return.values, width=0.4, color="#1f77b4", label="Annualised mean return")
    ax.bar(x + 0.2, ann_vol.values, width=0.4, color="#ff7f0e", label="Annualised volatility")
    ax.axhline(0.0, color="black", linewidth=0.8)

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
    fig, ax = plt.subplots(figsize=figsize, dpi=120)
    ax.boxplot(
        [returns[col].dropna().values * 100.0 for col in returns.columns],
        vert=False,
        showfliers=True,
        flierprops=dict(marker="o", markersize=2.5, alpha=0.5),
    )
    ax.set_yticklabels(list(returns.columns), fontsize=8)
    ax.set_xlabel("Daily simple return (%)")
    ax.set_title("Distribution of daily returns (outlier check)", fontsize=11)
    ax.grid(axis="x", alpha=0.28, linewidth=0.6)
    fig.tight_layout()
    return fig
