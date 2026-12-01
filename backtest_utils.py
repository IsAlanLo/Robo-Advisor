"""模擬持倉與交易明細：滾動再平衡回測（投資記錄模組）。

設計重點
--------
* 初始資金 1,000,000 HKD，按「每日／每月／每季」再平衡（每日 = 每個交易日；每月／每季 = 該週期最後一個交易日）。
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
import regime as rg
import signals as sg
import portfolio_optimizer as po

FREQ_LABELS: Dict[str, str] = {"D": "每日", "H": "每小時", "M": "每月", "Q": "每季"}
VALID_FREQS = tuple(FREQ_LABELS)

TRADE_REASON = "REBALANCE"

# 訊號交易參數（2026-11-12 新增）
# SELL 唔再一次清倉，改為減碼 50%（保留一半倉位應對洗盤）；整手向下取整。
SELL_SCALE_OUT = 0.5
# STRONG_BUY（BOLL 突破 + MACD 金叉 + 量能確認）可以買到目標權重 × 1.15。
STRONG_BUY_WEIGHT_MULT = 1.15


# ---------------------------------------------------------------------------
# 參數與結果容器
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BacktestConfig:
    """回測設定（frozen 以便作為 Streamlit 快取 key）。"""

    initial_capital: float = 1_000_000.0  # 2026-11-11 使用者鎖定：HK$1,000,000，側邊欄唔可以再改
    rebalance_freq: str = "D"          # 2026-11-11 使用者鎖定：每個交易日再平衡
    fee_rate: float = 0.0              # 單一費率；已鎖定 0（2026-11-16 使用者決定：唔計手續費）
    min_history: int = 60              # 首次再平衡前所需的最少歷史交易日
    risk_free: float = du.RISK_FREE_RATE

    def validate(self) -> None:
        if self.rebalance_freq not in VALID_FREQS:
            raise ValueError(f"rebalance_freq 必須是 {VALID_FREQS} 之一")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital 必須大於 0")
        if not 0.0 <= self.fee_rate < 0.1:
            raise ValueError("fee_rate 必須介於 0 與 0.1 之間")

    def compute_fee(self, amount: float) -> float:
        """一筆成交嘅費用 = 成交金額 × fee_rate。fee_rate 鎖定 0，所以永遠 0。

        2026-11-16 使用者決定：直接移除手續費（連同之前加的港股成本模型一併拎走）。
        保留呢個函數係因為 check_backtest 仍然驗證「fee = 金額 × fee_rate」同現金守恒。
        """
        return float(amount) * float(self.fee_rate)

    @property
    def fee_description(self) -> str:
        if float(self.fee_rate) == 0.0:
            return "手續費 $0（唔計交易成本）"
        return f"單一費率 {self.fee_rate:.2%}"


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

    if freq in ("D", "H"):
        # 每日／每小時：每個 bar 都係再平衡檢查點（小時線 = 每小時；日線 = 每日，同 D 一樣）。
        # 唔係每個檢查點都一定有交易 —— 如果權重偏離少過半手，嗰個 bar 就唔會落單。
        # min_history 係用 bar 數計（日線 = 交易日；小時線 = 小時 bar）。
        position = {ts: i for i, ts in enumerate(index)}
        return [ts for ts in index.tolist() if position.get(ts, -1) >= min_history]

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
    fee_fn,
) -> tuple[List[Dict[str, object]], float, Dict[str, int]]:
    """把持倉調整到目標權重，回傳 (交易明細, 更新後現金, 更新後持股)。

    `fee_fn(amount) -> fee` 係計費函數：回測傳 `BacktestConfig.compute_fee`，
    所以「單一費率」同「真實港股成本模型（印花稅取整 + 最低佣金）」用同一條路徑。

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
        # V2: 成交價必須跟港交所檔位（見 data_utils.round_to_tick）。
        # 收市價有任意小數（例如 80.2753），顯示做 80.28，但 80.28 × 400 = 32,112
        # 同實際金額 32,110.12 對唔上，亦唔係真實可成交嘅價（$20–$100 檔位係 $0.05，
        # 只可以買 80.25 / 80.30）。所以成個 loop 一律用捨入後嘅 exec_price，
        # 令「成交價 × 股數 = 成交金額」永遠準確。
        price = du.round_to_tick(price)
        gap = target_value[ticker] - shares[ticker] * price
        if gap >= 0:
            continue
        # V2: 必須按「手」交易（唔可以買碎股）。每手股數見 data_utils.LOT_SIZES，
        # 例如騰訊每手 100 股、匯豐每手 400 股、中海油每手 1,000 股。賣出股數一定係手數嘅倍數。
        lot = du.lot_size(ticker, date)
        lot_value = price * lot
        sellable = min(shares[ticker], int(math.floor(-gap / lot_value)) * lot)
        # 如果賣 1 手會更接近目標 (excess > 半手價值)，就賣 1 手；否則留住更接近。
        if sellable <= 0 and -gap > lot_value / 2.0 and shares[ticker] >= lot:
            sellable = lot
        if sellable <= 0:
            continue
        amount = sellable * price
        fee = fee_fn(amount)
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
        # 同上：成交價捨入到港交所檔位先至計數、成交、記錄。
        price = du.round_to_tick(price)
        gap = target_value[ticker] - shares[ticker] * price
        if gap <= 0 or cash <= 0:
            continue
        # 買入股數一定係手數嘅倍數。
        lot = du.lot_size(ticker, date)
        lot_value = price * lot
        lot_cost = lot_value + fee_fn(lot_value)
        affordable_lots = int(math.floor(cash / lot_cost)) if lot_cost > 0 else 0
        buyable = min(int(math.floor(gap / lot_value)), affordable_lots) * lot
        # 同理，shortfall > 半手價值時買 1 手會更接近目標。
        if buyable <= 0 and gap > lot_value / 2.0 and affordable_lots >= 1:
            buyable = lot
        if buyable <= 0:
            continue
        amount = buyable * price
        fee = fee_fn(amount)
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
    fee_fn = config.compute_fee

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
                date, price_row, tickers, target_weights, portfolio_value, cash, shares_before, fee_fn
            )
            estimated_fees = float(sum(t["fee"] for t in trial_trades))

            investable = portfolio_value - estimated_fees
            trades, cash, shares = _rebalance_to_target(
                date, price_row, tickers, target_weights, max(investable, 0.0), cash, shares_before, fee_fn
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


def _fixed_weight_schedule(index: pd.DatetimeIndex, freq: str) -> List[pd.Timestamp]:
    """固定權重再平衡嘅日程：日線同小時線都啱用。
    - "H"：每個 bar 都係再平衡檢查點（小時線 = 每小時；日線 = 每日，同 "D" 一樣）。
      唔係每個檢查點都一定有交易——訊號交易嗰陣，有 BUY／SELL 訊號先落單；
      固定權重嗰陣，_rebalance_to_target 只會喺權重偏離超過半手嗰陣先落單。
      例如 0005.HK 朝早 80.5、晏晝升到 85.5，權重偏離夠大就會喺 13:00 嗰支 bar 賣，唔使等收市。
    - "D"：每個交易日最後一個 bar（日線 = 嗰日收市；小時線 = 嗰日 15:30 嗰個 bar）
    - "M"：每個月最後一個交易日最後一個 bar
    - "Q"：每季最後一個交易日最後一個 bar
    第一個 bar 係第一個檢查日，唔係無條件建倉日：
    用訊號交易（trade_actions）嗰陣，第一日都一樣要跟訊號——有 BUY／ADD 訊號先買，
    HOLD／SELL 就唔買，唔會自動買滿目標權重。2025-01-02 三個等級都係 0 單交易、
    全數現金，就係因為嗰日加權重嘅股票訊號係 HOLD／SELL。
    用固定權重再平衡（冇 trade_actions）嗰陣，第一日先至係建倉日（買滿目標權重）。
    """
    if freq == "H":
        return index.tolist()
    frame = pd.DataFrame({"ts": index}, index=index)
    if freq == "D":
        key = frame.index.date
    elif freq == "M":
        key = frame.index.to_period("M")
    else:
        key = frame.index.to_period("Q")
    last_bars = frame.groupby(key)["ts"].last().sort_values().tolist()
    schedule = [index[0]] + [d for d in last_bars if d != index[0]]
    return schedule


def _trade_on_signal(
    date: pd.Timestamp,
    price_row: np.ndarray,
    tickers: List[str],
    target_weights: pd.Series,
    portfolio_value: float,
    cash: float,
    shares: Dict[str, int],
    fee_fn,
    action_row: pd.Series,
    max_weight: float | None = None,
    blocked_tickers: set[str] | None = None,
) -> tuple[List[Dict[str, object]], float, Dict[str, int]]:
    """訊號交易：按 trade_rules 嘅 STRONG_BUY / BUY / ADD / SELL / HOLD 落單。

    - **STRONG_BUY**（BOLL 突破上軌 + MACD 低位金叉 + 量能確認）：買到
      `目標權重 × STRONG_BUY_WEIGHT_MULT`（1.15），但 `max_weight` 有值時封頂在該比例，
      唔會撞穿風險等級上限（2026-11-16 修：之前冇封頂，保守型 15% 上限實際去到 17.3%）。
    - **BUY / ADD**：買到目標權重（整手，唔夠現金就買到買得起為止；已達標就唔郁）。
    - **SELL**：**減碼 50%**（不是清倉）——保留一半倉位應對洗盤；
      減碼股數向下取整到整手，若不足一手則賣出一手（持有 >= 1 手時）。
    - **HOLD**：唔郁。
    - 唔用半手門檻——訊號本身就係觸發條件；整手同檔位價照舊（市場規則）。
    - 次序同 _rebalance_to_target 一樣：先執行訊號賣出，再檢查上限漂移修剪，最後買入。
    """
    trades: List[Dict[str, object]] = []
    shares = dict(shares)
    if portfolio_value <= 0:
        return trades, cash, shares
    blocked = set(blocked_tickers) if blocked_tickers else set()
    target_value = {
        ticker: float(target_weights.get(ticker, 0.0)) * portfolio_value for ticker in tickers
    }
    acted_today: set[str] = set()

    # (1) 先執行 SELL 訊號：減碼 SELL_SCALE_OUT（預設 50%），避免被上限微幅修剪搶先蓋過
    for position, ticker in enumerate(tickers):
        if ticker in blocked:
            continue
        price = float(price_row[position])
        if price <= 0 or shares[ticker] <= 0:
            continue
        price = du.round_to_tick(price)
        action = str(action_row.get(ticker, "HOLD")).upper()
        if action != "SELL":
            continue
        lot = du.lot_size(ticker, date)
        held = shares[ticker]
        sellable = int(math.floor(held * SELL_SCALE_OUT / lot)) * lot
        if sellable <= 0 and held >= lot:
            sellable = lot
        sellable = min(sellable, held)
        if sellable <= 0:
            continue
        amount = sellable * price
        fee = fee_fn(amount)
        shares[ticker] = held - sellable
        cash += amount - fee
        acted_today.add(ticker)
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
                "reason": "SIGNAL_SELL_PARTIAL",
            }
        )

    # (2) 上限漂移修剪：超出 cap + 0.5pp 時減回 cap 之內（已執行 SELL 或當日已交易則跳過）
    if max_weight is not None and portfolio_value > 0:
        cap_value = float(max_weight) * portfolio_value
        trim_trigger = (float(max_weight) + 0.005) * portfolio_value
        for position, ticker in enumerate(tickers):
            if ticker in blocked or ticker in acted_today:
                continue
            price = float(price_row[position])
            if price <= 0 or shares[ticker] <= 0:
                continue
            price = du.round_to_tick(price)
            lot = du.lot_size(ticker, date)
            held_value = shares[ticker] * price
            if held_value <= trim_trigger:
                continue
            lot_value = price * lot
            excess = held_value - cap_value
            sell_lots = int(math.ceil(excess / lot_value)) if lot_value > 0 else 0
            sellable = min(shares[ticker], sell_lots * lot)
            if sellable <= 0:
                continue
            # 唔可以為咗修剪而把整個倉位賣光（除非本來就只持一手）
            if shares[ticker] - sellable <= 0 and shares[ticker] > lot:
                sellable = max(lot, shares[ticker] - lot)
            if sellable <= 0:
                continue
            amount = sellable * price
            fee = fee_fn(amount)
            shares[ticker] -= sellable
            cash += amount - fee
            acted_today.add(ticker)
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
                    "reason": "RISK_CAP_TRIM",
                }
            )

    # (3) 再買入：STRONG_BUY 超配到 1.15 倍目標權重（仍受 max_weight 封頂）；BUY / ADD 買到目標權重
    for position, ticker in enumerate(tickers):
        if ticker in blocked or ticker in acted_today:
            continue
        price = float(price_row[position])
        if price <= 0:
            continue
        price = du.round_to_tick(price)
        action = str(action_row.get(ticker, "HOLD")).upper()
        if action not in ("STRONG_BUY", "BUY", "ADD"):
            continue
        multiplier = STRONG_BUY_WEIGHT_MULT if action == "STRONG_BUY" else 1.0
        desired_value = target_value[ticker] * multiplier
        if max_weight is not None:
            desired_value = min(desired_value, float(max_weight) * portfolio_value)
        gap = desired_value - shares[ticker] * price
        if gap <= 0 or cash <= 0:
            continue
        lot = du.lot_size(ticker, date)
        lot_value = price * lot
        lot_cost = lot_value + fee_fn(lot_value)
        affordable_lots = int(math.floor(cash / lot_cost)) if lot_cost > 0 else 0
        buyable = min(int(math.floor(gap / lot_value)), affordable_lots) * lot
        while buyable > 0 and (buyable * price + fee_fn(buyable * price)) > cash + 1e-9:
            buyable -= lot
        if buyable <= 0:
            continue
        amount = buyable * price
        fee = fee_fn(amount)
        shares[ticker] += buyable
        cash = max(cash - (amount + fee), 0.0)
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
                "reason": {
                    "STRONG_BUY": "SIGNAL_STRONG_BUY",
                    "BUY": "SIGNAL_BUY",
                    "ADD": "SIGNAL_ADD",
                }[action],
            }
        )
    return trades, cash, shares


def run_fixed_weight_rebalance_backtest(
    prices: pd.DataFrame,
    target_weights: "pd.Series",
    initial_capital: float = 1_000_000.0,
    fee_rate: float = 0.0,
    rebalance_freq: str = "D",
    scores: pd.DataFrame | None = None,
    actions: pd.DataFrame | None = None,
    trade_actions: pd.DataFrame | None = None,
    max_weight: float | None = None,
) -> BacktestResult:
    """固定權重 + 定期再平衡：權重永遠唔變，只係定期將持倉拉返去目標權重。

    scores（2026-11-11 新增，optional）：signals.panel_scores 回傳嘅每日總分表。
    傳入之後，每個再平衡日會先做趨勢過濾——總分 < 0 嘅股票唔買，目標權重歸零，
    剩低嘅權重按比例重新分配（總和維持 1，唔揸現金）；如果冇一隻股票合格，
    嗰日就唔再平衡，維持原有持倉。唔傳 scores 就係原本嘅固定權重回測。

    actions（2026-11-11 新增，optional）：regime.panel_actions 回傳嘅每日動作表
    （buy / hold / exit）。傳入之後，每個再平衡日會先按三層跟蹤框架轉換權重：
    buy → 目標權重；hold → 現有權重（唔郁）；exit → 0（賣出，唔係做空）。
    釋放出嚟嘅資金會分配去 buy 嗰啲；如果嗰日冇 buy，就分配去 hold 嗰啲；
    如果全部都係 exit，嗰日就唔再平衡（唔可以轉做現金）。actions 優先於 scores，
    兩個同時傳入嗰陣只會用 actions。

    trade_actions（2026-11-11 新增，optional）：trade_rules.panel_trade_actions
    回傳嘅每日買賣動作表（STRONG_BUY / BUY / SELL / ADD / HOLD）。傳入之後，每個再平衡日改用
    訊號交易，取代半手規則：BUY / ADD → 買到目標權重；STRONG_BUY → 超配 1.15 倍（仍受 max_weight 封頂）；
    SELL → 減碼 50%；HOLD → 唔郁。半手門檻唔再用（訊號本身就係觸發條件），但整手同檔位價照舊。
    trade_actions 優先於 actions 同 scores，三個同時傳入嗰陣只會用 trade_actions。
    註：trade_actions 係日線日期 index；價錢係小時線嗰陣，用日期對返嗰日嘅動作。

    用途：2025 年樣本外回測（2026-11-11 使用者鎖定：HK$1,000,000 本金、每日再平衡）。
    假設全部資金買股票（唔主動揸現金）；整手交易買唔到一手而剩低嘅零頭現金唔計息。
    - 目標權重由訓練期 (2020-2024) 計出，成個 2025 年都唔會變，
      2025 年價格**唔會**用嚟重新計權重 —— 唔會有 look-ahead，
      亦唔違反「2025 年數據唔用嚟訓練」。
    - 2025 年價格只係用嚟 (a) 成交、(b) 計組合市值、(c) 決定每個再平衡日要買賣幾多股。
    - 回傳同 run_rebalance_backtest 一樣嘅 BacktestResult。

    max_weight（2026-11-16 新增）：單一資產硬上限。STRONG_BUY 嘅 1.15 倍超配封頂在 cap 之內，
    持倉漂移超過 cap + 0.5pp 亦會修剪。None = 唔封頂。

    手續費：**預設固定 $0**。交易記錄的 `fee` 欄與現金守恒會依實際 `fee_rate` 計算。
    """
    if prices is None or prices.empty:
        raise ValueError("價格數據為空，無法執行回測")
    if rebalance_freq not in VALID_FREQS:
        raise ValueError(f"rebalance_freq 必須是 {VALID_FREQS} 之一，收到 {rebalance_freq!r}")
    tickers = list(prices.columns)
    index = pd.DatetimeIndex(prices.index)
    prices_array = prices.to_numpy(dtype=float)
    weights = target_weights.reindex(tickers).fillna(0.0)

    config = BacktestConfig(initial_capital=float(initial_capital), fee_rate=float(fee_rate),
                            rebalance_freq=rebalance_freq)
    config.validate()
    fee_fn = config.compute_fee
    cash = float(initial_capital)
    shares: Dict[str, int] = {ticker: 0 for ticker in tickers}
    trade_rows: List[Dict[str, object]] = []
    daily_rows: List[Dict[str, object]] = []
    holding_rows: List[Dict[str, object]] = []
    rebalance_rows: List[Dict[str, object]] = []

    schedule = _fixed_weight_schedule(index, rebalance_freq)
    schedule_set = set(schedule)
    # 同一交易日同一隻股票只執行一次動作：防止小時線一日內重複減碼／修剪。
    executed_day: Dict[str, pd.Timestamp] = {}
    trade_actions_by_date = None
    if trade_actions is not None and not trade_actions.empty:
        trade_actions_by_date = trade_actions.copy()
        trade_actions_by_date.index = pd.DatetimeIndex(trade_actions_by_date.index).normalize()
        trade_actions_by_date = trade_actions_by_date[~trade_actions_by_date.index.duplicated(keep="last")]

    for position, date in enumerate(index):
        price_row = prices_array[position]
        if date in schedule_set:
            holdings_value_before = sum(shares[tk] * price_row[j] for j, tk in enumerate(tickers))
            portfolio_value = cash + holdings_value_before
            if trade_actions_by_date is not None:
                day = pd.Timestamp(date).normalize()
                if day in trade_actions_by_date.index:
                    action_row = trade_actions_by_date.loc[day].copy()
                else:
                    action_row = pd.Series("HOLD", index=tickers)
                blocked_today = {tk for tk in tickers if executed_day.get(tk) == day}
                for tk in blocked_today:
                    action_row[tk] = "HOLD"
                shares_before = dict(shares)
                if config.fee_rate == 0.0:
                    trades, cash, shares = _trade_on_signal(
                        date, price_row, tickers, weights, portfolio_value, cash, shares_before,
                        fee_fn, action_row, max_weight, blocked_tickers=blocked_today,
                    )
                else:
                    trial_trades, _tc, _ts = _trade_on_signal(
                        date, price_row, tickers, weights, portfolio_value, cash, shares_before,
                        fee_fn, action_row, max_weight, blocked_tickers=blocked_today,
                    )
                    estimated_fees = float(sum(tr["fee"] for tr in trial_trades))
                    trades, cash, shares = _trade_on_signal(
                        date, price_row, tickers, weights, max(portfolio_value - estimated_fees, 0.0),
                        cash, shares_before, fee_fn, action_row, max_weight, blocked_tickers=blocked_today,
                    )
                trade_rows.extend(trades)
                for trade_row in trades:
                    executed_day[trade_row["ticker"]] = day
                logged_cap = float(max_weight) if max_weight is not None else (float(weights.max()) if len(weights) else 0.0)
                rebalance_rows.append(
                    {
                        "date": date, "objective": "signal_trade", "max_weight": logged_cap,
                        "portfolio_value_before": portfolio_value,
                        "traded_amount": float(sum(tr["amount"] for tr in trades)),
                        "fee": float(sum(tr["fee"] for tr in trades)),
                        "turnover": float(sum(tr["amount"] for tr in trades)) / (2.0 * portfolio_value) if portfolio_value > 0 else np.nan,
                        "trade_count": len(trades), "cash_after": cash,
                        "holdings_count": int(sum(1 for tk in tickers if shares[tk] > 0)),
                        "solver_success": True,
                    }
                )
            else:
                eff_weights = weights
                if actions is not None:
                    current_w = pd.Series(
                        {tk: shares[tk] * price_row[j] / portfolio_value if portfolio_value > 0 else 0.0
                         for j, tk in enumerate(tickers)}
                    )
                    eff_weights = rg.effective_weights(weights, actions, date, current_w, max_weight=max_weight)
                elif scores is not None:
                    eff_weights = sg.filtered_weights(weights, scores, date)
                if eff_weights is not None:
                    shares_before = dict(shares)
                    if config.fee_rate == 0.0:
                        trades, cash, shares = _rebalance_to_target(
                            date, price_row, tickers, eff_weights, portfolio_value, cash, shares_before, fee_fn
                        )
                    else:
                        trial_trades, _tc, _ts = _rebalance_to_target(
                            date, price_row, tickers, eff_weights, portfolio_value, cash, shares_before, fee_fn
                        )
                        estimated_fees = float(sum(tr["fee"] for tr in trial_trades))
                        trades, cash, shares = _rebalance_to_target(
                            date, price_row, tickers, eff_weights, max(portfolio_value - estimated_fees, 0.0),
                            cash, shares_before, fee_fn,
                        )
                    trade_rows.extend(trades)
                    rebalance_rows.append(
                        {
                            "date": date, "objective": "fixed_weight", "max_weight": float(eff_weights.max()) if len(eff_weights) else 0.0,
                            "portfolio_value_before": portfolio_value,
                            "traded_amount": float(sum(tr["amount"] for tr in trades)),
                            "fee": float(sum(tr["fee"] for tr in trades)),
                            "turnover": float(sum(tr["amount"] for tr in trades)) / (2.0 * portfolio_value) if portfolio_value > 0 else np.nan,
                            "trade_count": len(trades), "cash_after": cash,
                            "holdings_count": int(sum(1 for tk in tickers if shares[tk] > 0)),
                            "solver_success": True,
                        }
                    )
        market_values = {ticker: shares[ticker] * price_row[j] for j, ticker in enumerate(tickers)}
        holdings_value = float(sum(market_values.values()))
        total_value = cash + holdings_value
        row: Dict[str, object] = {"cash": cash, "holdings_value": holdings_value, "total_value": total_value}
        for ticker in tickers:
            row[ticker] = market_values[ticker]
            row[f"{ticker}_weight"] = market_values[ticker] / total_value if total_value > 0 else 0.0
        daily_rows.append(row)
        for j, ticker in enumerate(tickers):
            if shares[ticker] > 0:
                holding_rows.append(
                    {"date": date, "ticker": ticker, "name": du.ASSET_UNIVERSE.get(ticker, ""),
                     "shares": shares[ticker], "price": float(price_row[j]),
                     "market_value": market_values[ticker],
                     "weight": market_values[ticker] / total_value if total_value > 0 else 0.0, "cash": cash}
                )

    daily_portfolio = pd.DataFrame(daily_rows, index=index)
    daily_portfolio.index.name = "date"
    trade_records = pd.DataFrame(
        trade_rows, columns=["date", "ticker", "name", "side", "price", "shares", "amount", "fee", "reason"]
    )
    if not trade_records.empty:
        trade_records["shares"] = trade_records["shares"].astype(int)
    daily_holdings = pd.DataFrame(
        holding_rows, columns=["date", "ticker", "name", "shares", "price", "market_value", "weight", "cash"]
    )
    if not daily_holdings.empty:
        daily_holdings["shares"] = daily_holdings["shares"].astype(int)
    rebalance_log = pd.DataFrame(rebalance_rows)
    holdings = build_latest_holdings(daily_portfolio, daily_holdings, trade_records, prices)
    # 小時線：Sharpe / 波動 / 年化收益要用「每日收市市值」計，唔可以用每小時計
    # （每小時回報細好多，std × sqrt(250) 會錯）。所以指標用每日最後一個 bar
    # 重抽樣出嚟嘅每日組合嚟計；圖表同交易記錄繼續用返小時線。
    _is_intraday = len(index) > 0 and bool((index.hour != 0).any() or (index.minute != 0).any())
    _metrics_frame = daily_portfolio.groupby(daily_portfolio.index.date).last() if _is_intraday else daily_portfolio
    _metrics_frame.index = pd.to_datetime(_metrics_frame.index)
    metrics = compute_backtest_metrics(_metrics_frame, trade_records, rebalance_log, config)
    return BacktestResult(
        daily_portfolio=daily_portfolio, trade_records=trade_records, holdings=holdings,
        rebalance_log=rebalance_log, daily_holdings=daily_holdings, metrics=metrics, config=config,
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
    if daily_holdings.empty or daily_portfolio.empty:
        return pd.DataFrame(columns=columns)

    last_date = daily_portfolio.index[-1]
    latest = daily_holdings[daily_holdings["date"] == last_date].copy()
    if latest.empty:
        return pd.DataFrame(columns=columns)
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

    daily_ret = total_value.pct_change().dropna()
    _vol = float(daily_ret.std(ddof=1) * np.sqrt(du.TRADING_DAYS)) if len(daily_ret) > 1 else float("nan")
    _sharpe = float((daily_ret.mean() * du.TRADING_DAYS - config.risk_free) / _vol) if _vol and _vol > 0 else float("nan")

    traded_total = float(trade_records["amount"].sum()) if not trade_records.empty else 0.0
    fee_total = float(trade_records["fee"].sum()) if not trade_records.empty else 0.0
    buy_total = float(trade_records.loc[trade_records["side"] == "BUY", "amount"].sum()) if not trade_records.empty else 0.0
    sell_total = float(trade_records.loc[trade_records["side"] == "SELL", "amount"].sum()) if not trade_records.empty else 0.0
    avg_value = float(total_value.mean())

    ann_ret = (
        (final_value / initial) ** (1.0 / years) - 1.0
        if initial > 0 and final_value > 0
        else (-1.0 if initial > 0 and final_value == 0 else float("nan"))
    )

    return {
        "initial_capital": initial,
        "final_value": final_value,
        "final_cash": float(daily_portfolio["cash"].iloc[-1]),
        "final_holdings_value": float(daily_portfolio["holdings_value"].iloc[-1]),
        "total_return": final_value / initial - 1.0 if initial > 0 else float("nan"),
        "annualized_return": ann_ret,
        "annualized_volatility": _vol,
        "sharpe": _sharpe,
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
    """按日期、資產、買賣方向篩選交易記錄（日期區間含首尾整日，支援小時時間戳）。"""
    if trade_records.empty:
        return trade_records

    filtered = trade_records.copy()
    filtered["date"] = pd.to_datetime(filtered["date"])
    if start:
        start_ts = pd.to_datetime(start)
        filtered = filtered[filtered["date"] >= start_ts]
    if end:
        end_ts = pd.to_datetime(end)
        # 若 end 為純日期（00:00:00），包含該日所有日內小時成交（< 隔日 00:00:00）
        if end_ts.hour == 0 and end_ts.minute == 0 and end_ts.second == 0 and end_ts.microsecond == 0:
            filtered = filtered[filtered["date"] < end_ts + pd.Timedelta(days=1)]
        else:
            filtered = filtered[filtered["date"] <= end_ts]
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
        "detail": "觸發訊號",
    }
