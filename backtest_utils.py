"""模擬持倉與交易明細：滾動再平衡回測（投資記錄模組）。

設計重點
--------
* 初始資金 1,000,000 HKD，按「每月／每季」最後一個交易日再平衡。
* **避免未來函數**：再平衡日 t 的權重只用 `prices.loc[:t]`（t 及之前）估計 μ 與 Σ。
* 成交價用 t 日 Close，成交後即時扣手續費，持倉以整股計算（不允許碎股）。
* 每日記錄現金、各資產持倉市值／權重與組合總市值。
* 不做空、權重和 = 1、單資產上限沿用風險等級設定（全部交給 `optimize_portfolio`）。

回測假設（報告要寫清楚）
------------------------
1. 以收盤價成交、無滑價、無最低佣金、無印花稅與交易徵費（只用單一費率近似）。
2. `auto_adjust=True` 的調整後價格已隱含股息再投資，因此不另計股息現金流。
3. 整股交易會令實際權重與目標權重有小幅偏差，偏差不會每日修正（只在再平衡日修正）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import data_utils as du
import portfolio_optimizer as po

FREQ_LABELS: Dict[str, str] = {"M": "每月", "Q": "每季"}
VALID_FREQS = tuple(FREQ_LABELS)

TRADE_REASON = "REBALANCE"


# ---------------------------------------------------------------------------
# 參數與結果容器
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BacktestConfig:
    """回測設定（frozen 以便作為 Streamlit 快取 key）。"""

    initial_capital: float = 1_000_000.0
    rebalance_freq: str = "M"          # "M" = 每月，"Q" = 每季
    fee_rate: float = 0.001            # 單邊交易成本，預設 0.1%
    min_history: int = 60              # 首次再平衡前所需的最少歷史交易日
    risk_free: float = du.RISK_FREE_RATE

    def validate(self) -> None:
        if self.rebalance_freq not in VALID_FREQS:
            raise ValueError(f"rebalance_freq 必須是 {VALID_FREQS} 之一")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital 必須大於 0")
        if not 0.0 <= self.fee_rate < 0.1:
            raise ValueError("fee_rate 必須介於 0 與 0.1 之間")


@dataclass
class BacktestResult:
    """一次回測的完整輸出。"""

    daily_portfolio: pd.DataFrame      # 寬表：現金、各資產市值、各資產權重、總市值
    trade_records: pd.DataFrame        # 交易明細
    holdings: pd.DataFrame             # 最新持倉（最後一個交易日）
    rebalance_log: pd.DataFrame        # 每次再平衡的紀錄
    daily_holdings: pd.DataFrame       # 長表：每日各資產股數／價格／市值／權重
    metrics: Dict[str, object] = field(default_factory=dict)
    config: BacktestConfig = field(default_factory=BacktestConfig)

    @property
    def is_empty(self) -> bool:
        return self.daily_portfolio.empty

    def trades_csv(self) -> str:
        return self.trade_records.to_csv(index=False)

    def daily_csv(self) -> str:
        return self.daily_portfolio.to_csv(index_label="date")

    def holdings_csv(self) -> str:
        return self.daily_holdings.to_csv(index=False)


# ---------------------------------------------------------------------------
# 再平衡日期
# ---------------------------------------------------------------------------
def rebalance_schedule(
    index: pd.DatetimeIndex,
    freq: str = "M",
    min_history: int = 60,
) -> List[pd.Timestamp]:
    """回傳每個週期最後一個交易日（且已累積足夠歷史）的清單。"""
    if freq not in VALID_FREQS:
        raise ValueError(f"freq 必須是 {VALID_FREQS} 之一，收到 {freq!r}")
    if len(index) == 0:
        return []

    period_freq = "M" if freq == "M" else "Q"
    frame = pd.DataFrame({"date": index}, index=index)
    last_days = frame.groupby(index.to_period(period_freq))["date"].last().sort_values()

    position = {ts: i for i, ts in enumerate(index)}
    return [ts for ts in last_days.tolist() if position.get(ts, -1) >= min_history]


# ---------------------------------------------------------------------------
# 單次再平衡：先賣後買，整股、含手續費
# ---------------------------------------------------------------------------
def _rebalance_to_target(
    date: pd.Timestamp,
    price_row: np.ndarray,
    tickers: List[str],
    target_weights: pd.Series,
    portfolio_value: float,
    cash: float,
    shares: Dict[str, int],
    fee_rate: float,
) -> tuple[List[Dict[str, object]], float, Dict[str, int]]:
    """把持倉調整到目標權重，回傳 (交易明細, 更新後現金, 更新後持股)。

    傳入的 `shares` 不會被修改（內部先複製），方便用同一份交易前狀態重跑一遍。
    """
    trades: List[Dict[str, object]] = []
    shares = dict(shares)
    if portfolio_value <= 0:
        return trades, cash, shares

    target_value = {
        ticker: float(target_weights.get(ticker, 0.0)) * portfolio_value for ticker in tickers
    }

    # (1) 先賣出超過目標的部分，為買入騰出現金
    for position, ticker in enumerate(tickers):
        price = float(price_row[position])
        if price <= 0 or shares[ticker] <= 0:
            continue
        gap = target_value[ticker] - shares[ticker] * price
        if gap >= 0:
            continue
        sellable = min(shares[ticker], int(math.floor(-gap / price)))
        if sellable <= 0:
            continue
        amount = sellable * price
        fee = amount * fee_rate
        shares[ticker] -= sellable
        cash += amount - fee
        trades.append(
            {
                "date": date,
                "ticker": ticker,
                "name": du.ASSET_UNIVERSE.get(ticker, ""),
                "side": "SELL",
                "price": price,
                "shares": sellable,
                "amount": amount,
                "fee": fee,
                "reason": TRADE_REASON,
            }
        )

    # (2) 再買入低於目標的部分，受可用現金（含手續費）限制
    for position, ticker in enumerate(tickers):
        price = float(price_row[position])
        if price <= 0:
            continue
        gap = target_value[ticker] - shares[ticker] * price
        if gap <= 0 or cash <= 0:
            continue
        unit_cost = price * (1.0 + fee_rate)
        affordable = int(math.floor(cash / unit_cost)) if unit_cost > 0 else 0
        buyable = min(int(math.floor(gap / price)), affordable)
        if buyable <= 0:
            continue
        amount = buyable * price
        fee = amount * fee_rate
        shares[ticker] += buyable
        cash -= amount + fee
        trades.append(
            {
                "date": date,
                "ticker": ticker,
                "name": du.ASSET_UNIVERSE.get(ticker, ""),
                "side": "BUY",
                "price": price,
                "shares": buyable,
                "amount": amount,
                "fee": fee,
                "reason": TRADE_REASON,
            }
        )

    return trades, cash, shares


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_rebalance_backtest(
    prices: pd.DataFrame,
    risk_profile,
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """執行滾動再平衡回測。

    Parameters
    ----------
    prices : pd.DataFrame
        清洗後的調整後收盤價，index 為交易日、columns 為股票代碼。
    risk_profile : object
        需具備 `objective`（min_variance / max_sharpe / max_return）與 `max_weight` 屬性，
        直接傳 `risk_profile.RiskProfile` 即可。
    config : BacktestConfig
        初始資金、再平衡頻率、費率等。
    """
    config = config or BacktestConfig()
    config.validate()

    if prices is None or prices.empty:
        raise ValueError("價格數據為空，無法執行回測")

    tickers = list(prices.columns)
    index = pd.DatetimeIndex(prices.index)
    schedule = rebalance_schedule(index, config.rebalance_freq, config.min_history)
    if not schedule:
        raise ValueError(
            f"樣本只有 {len(index)} 個交易日，不足以在累積 {config.min_history} 日歷史後安排任何再平衡日"
        )

    schedule_set = set(schedule)
    prices_array = prices.to_numpy(dtype=float)

    cash = float(config.initial_capital)
    shares: Dict[str, int] = {ticker: 0 for ticker in tickers}

    trade_rows: List[Dict[str, object]] = []
    daily_rows: List[Dict[str, object]] = []
    holding_rows: List[Dict[str, object]] = []
    rebalance_rows: List[Dict[str, object]] = []

    for position, date in enumerate(index):
        price_row = prices_array[position]

        # --- 再平衡日的收盤：用 t 及之前的數據重新優化並下單 ---
        if date in schedule_set:
            history = prices.iloc[: position + 1]            # 只用 t 及之前（無未來函數）
            history_returns = du.daily_returns(history)
            mean_returns = du.annualized_mean_returns(history_returns)
            cov_matrix = du.annualized_covariance(history_returns)

            optimized = po.optimize_portfolio(
                mean_returns,
                cov_matrix,
                objective=risk_profile.objective,
                max_weight=risk_profile.max_weight,
                risk_free=config.risk_free,
            )
            target_weights = optimized.weights.reindex(tickers).fillna(0.0)

            holdings_value_before = sum(shares[t] * price_row[j] for j, t in enumerate(tickers))
            portfolio_value = cash + holdings_value_before

            # 兩階段下單：先用交易前總值試算手續費，再以「總值 − 預估手續費」為基數真正下單，
            # 避免手續費令總資產下降、實際權重輕微超出單資產上限。
            shares_before = dict(shares)
            trial_trades, _trial_cash, _trial_shares = _rebalance_to_target(
                date, price_row, tickers, target_weights, portfolio_value, cash, shares_before, config.fee_rate
            )
            estimated_fees = float(sum(t["fee"] for t in trial_trades))

            investable = portfolio_value - estimated_fees
            trades, cash, shares = _rebalance_to_target(
                date, price_row, tickers, target_weights, max(investable, 0.0), cash, shares_before, config.fee_rate
            )
            trade_rows.extend(trades)

            traded_amount = float(sum(t["amount"] for t in trades))
            fees = float(sum(t["fee"] for t in trades))
            rebalance_rows.append(
                {
                    "date": date,
                    "objective": risk_profile.objective,
                    "max_weight": float(risk_profile.max_weight),
                    "portfolio_value_before": portfolio_value,
                    "traded_amount": traded_amount,
                    "fee": fees,
                    "turnover": traded_amount / (2.0 * portfolio_value) if portfolio_value > 0 else np.nan,
                    "trade_count": len(trades),
                    "cash_after": cash,
                    "holdings_count": int(sum(1 for t in tickers if shares[t] > 0)),
                    "solver_success": optimized.success,
                }
            )

        # --- 每日收盤：記錄持倉市值、權重與組合總值 ---
        market_values = {ticker: shares[ticker] * price_row[j] for j, ticker in enumerate(tickers)}
        holdings_value = float(sum(market_values.values()))
        total_value = cash + holdings_value

        row: Dict[str, object] = {
            "cash": cash,
            "holdings_value": holdings_value,
            "total_value": total_value,
        }
        for ticker in tickers:
            row[ticker] = market_values[ticker]
            row[f"{ticker}_weight"] = market_values[ticker] / total_value if total_value > 0 else 0.0
        daily_rows.append(row)

        for j, ticker in enumerate(tickers):
            if shares[ticker] > 0:
                holding_rows.append(
                    {
                        "date": date,
                        "ticker": ticker,
                        "name": du.ASSET_UNIVERSE.get(ticker, ""),
                        "shares": shares[ticker],
                        "price": float(price_row[j]),
                        "market_value": market_values[ticker],
                        "weight": market_values[ticker] / total_value if total_value > 0 else 0.0,
                        "cash": cash,
                    }
                )

    daily_portfolio = pd.DataFrame(daily_rows, index=index)
    daily_portfolio.index.name = "date"

    trade_records = pd.DataFrame(
        trade_rows,
        columns=["date", "ticker", "name", "side", "price", "shares", "amount", "fee", "reason"],
    )
    if not trade_records.empty:
        trade_records["shares"] = trade_records["shares"].astype(int)

    daily_holdings = pd.DataFrame(
        holding_rows,
        columns=["date", "ticker", "name", "shares", "price", "market_value", "weight", "cash"],
    )
    if not daily_holdings.empty:
        daily_holdings["shares"] = daily_holdings["shares"].astype(int)

    rebalance_log = pd.DataFrame(rebalance_rows)
    holdings = build_latest_holdings(daily_portfolio, daily_holdings, trade_records, prices)
    metrics = compute_backtest_metrics(daily_portfolio, trade_records, rebalance_log, config)

    return BacktestResult(
        daily_portfolio=daily_portfolio,
        trade_records=trade_records,
        holdings=holdings,
        rebalance_log=rebalance_log,
        daily_holdings=daily_holdings,
        metrics=metrics,
        config=config,
    )


# ---------------------------------------------------------------------------
# 最新持倉與統計指標
# ---------------------------------------------------------------------------
def build_latest_holdings(
    daily_portfolio: pd.DataFrame,
    daily_holdings: pd.DataFrame,
    trade_records: pd.DataFrame,
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """最後一個交易日的持倉表（含價格、市值、權重）。"""
    columns = ["ticker", "name", "shares", "price", "market_value", "weight"]
    if daily_holdings.empty:
        return pd.DataFrame(columns=columns)

    last_date = daily_holdings["date"].max()
    latest = daily_holdings[daily_holdings["date"] == last_date].copy()
    latest = latest.sort_values("market_value", ascending=False).reset_index(drop=True)
    return latest[columns]


def compute_backtest_metrics(
    daily_portfolio: pd.DataFrame,
    trade_records: pd.DataFrame,
    rebalance_log: pd.DataFrame,
    config: BacktestConfig,
) -> Dict[str, object]:
    """回測匯總指標：期末市值、累計收益、最大回撤、交易成本、換手率等。"""
    if daily_portfolio.empty:
        return {}

    total_value = daily_portfolio["total_value"].astype(float)
    initial = float(config.initial_capital)
    final_value = float(total_value.iloc[-1])
    n_days = len(total_value)
    years = max(n_days / du.TRADING_DAYS, 1e-9)

    traded_total = float(trade_records["amount"].sum()) if not trade_records.empty else 0.0
    fee_total = float(trade_records["fee"].sum()) if not trade_records.empty else 0.0
    buy_total = float(trade_records.loc[trade_records["side"] == "BUY", "amount"].sum()) if not trade_records.empty else 0.0
    sell_total = float(trade_records.loc[trade_records["side"] == "SELL", "amount"].sum()) if not trade_records.empty else 0.0
    avg_value = float(total_value.mean())

    return {
        "initial_capital": initial,
        "final_value": final_value,
        "final_cash": float(daily_portfolio["cash"].iloc[-1]),
        "final_holdings_value": float(daily_portfolio["holdings_value"].iloc[-1]),
        "total_return": final_value / initial - 1.0 if initial > 0 else float("nan"),
        "annualized_return": (final_value / initial) ** (1.0 / years) - 1.0 if initial > 0 else float("nan"),
        "max_drawdown": po.max_drawdown(total_value),
        "trade_count": int(len(trade_records)),
        "buy_count": int((trade_records["side"] == "BUY").sum()) if not trade_records.empty else 0,
        "sell_count": int((trade_records["side"] == "SELL").sum()) if not trade_records.empty else 0,
        "total_traded": traded_total,
        "buy_amount": buy_total,
        "sell_amount": sell_total,
        "total_fees": fee_total,
        "fee_drag": fee_total / initial if initial > 0 else float("nan"),
        "turnover_ratio": traded_total / (2.0 * avg_value) if avg_value > 0 else float("nan"),
        "rebalance_count": int(len(rebalance_log)),
        "solver_failures": int((~rebalance_log["solver_success"].astype(bool)).sum())
        if not rebalance_log.empty
        else 0,
        "warmup_days": int((daily_portfolio["holdings_value"] <= 0).sum()),
        "start_date": daily_portfolio.index[0].strftime("%Y-%m-%d"),
        "end_date": daily_portfolio.index[-1].strftime("%Y-%m-%d"),
        "trading_days": n_days,
    }


# ---------------------------------------------------------------------------
# UI 輔助
# ---------------------------------------------------------------------------
def filter_trades(
    trade_records: pd.DataFrame,
    start: Optional[str] = None,
    end: Optional[str] = None,
    tickers: Optional[List[str]] = None,
    sides: Optional[List[str]] = None,
) -> pd.DataFrame:
    """按日期、資產、買賣方向篩選交易記錄。"""
    if trade_records.empty:
        return trade_records

    filtered = trade_records.copy()
    filtered["date"] = pd.to_datetime(filtered["date"])
    if start:
        filtered = filtered[filtered["date"] >= pd.to_datetime(start)]
    if end:
        filtered = filtered[filtered["date"] <= pd.to_datetime(end)]
    if tickers:
        filtered = filtered[filtered["ticker"].isin(tickers)]
    if sides:
        filtered = filtered[filtered["side"].isin(sides)]
    return filtered.sort_values("date", ascending=False).reset_index(drop=True)


def trade_display_columns() -> Dict[str, str]:
    """交易記錄的中文表頭（僅用於顯示，下載 CSV 仍用英文欄名）。"""
    return {
        "date": "日期",
        "ticker": "代碼",
        "name": "名稱",
        "side": "方向",
        "price": "價格",
        "shares": "股數",
        "amount": "成交金額",
        "fee": "手續費",
        "reason": "原因",
    }
