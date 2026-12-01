"""投資記錄模組驗收腳本：驗證滾動再平衡回測的持倉、交易與無未來函數。

用法（PowerShell / cmd 皆可）：
    python check_backtest.py            # 用本地鎖定 JSON 真實數據
    python check_backtest.py --mock     # 強制模擬數據（離線可用）
    python check_backtest.py --out reports

全部檢查通過時 exit code = 0，否則 = 1。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import backtest_utils as bt
import data_utils as du
import portfolio_charts as pcharts
import risk_profile as rp


def _make_stdout_forgiving() -> None:
    """Windows 控制台常是 GBK 編碼，遇到無法編碼的字符時不要讓程式崩潰。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def main() -> int:
    _make_stdout_forgiving()

    parser = argparse.ArgumentParser(description="投資記錄模組自檢")
    parser.add_argument("--start", default=du.DEFAULT_START)
    parser.add_argument("--end", default=du.DEFAULT_END)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    print("=" * 78)
    print(f"載入數據：start={args.start} end={args.end or 'today'} force_mock={args.mock}")
    print("=" * 78)

    data = du.load_locked_prices(force_mock=args.mock)
    prices = data.prices
    if prices.empty or prices.shape[1] < 2:
        print("數據不足，驗收失敗。")
        return 1

    profile = rp.RISK_PROFILES["balanced"]
    config = bt.BacktestConfig()
    print(f"數據來源: {data.source} | 資產 {prices.shape[1]} 隻 | 樣本 {len(prices)} 個交易日")
    print(f"回測設定: 初始資金 {config.initial_capital:,.0f} | {bt.FREQ_LABELS[config.rebalance_freq]}再平衡 "
          f"| 費率 {config.fee_rate:.2%} | 風險等級 {profile.name}")

    checks: list[bool] = []
    result = bt.run_rebalance_backtest(prices, profile, config)
    daily = result.daily_portfolio
    trades = result.trade_records
    log = result.rebalance_log

    # ------------------------------------------------------------------
    # 1) 設定驗證
    # ------------------------------------------------------------------
    print("\n--- 設定驗證 ---")
    for bad_kwargs, label in (
        ({"rebalance_freq": "W"}, "非法再平衡頻率"),
        ({"fee_rate": -0.01}, "負費率"),
        ({"fee_rate": 0.5}, "過高費率"),
        ({"initial_capital": 0}, "零初始資金"),
    ):
        try:
            bt.BacktestConfig(**bad_kwargs).validate()
            checks.append(_check(f"{label} 應被拒絕", False))
        except ValueError:
            checks.append(_check(f"{label} 應被拒絕", True))

    # ------------------------------------------------------------------
    # 2) 再平衡日期
    # ------------------------------------------------------------------
    print("\n--- 再平衡日期 ---")
    index = pd.DatetimeIndex(prices.index)
    # 2026-11-11 使用者鎖定每日再平衡：log / 交易日期對返 config 嘅頻率，
    # 每月先至係一種頻率嘅專有檢查（用明確 "M" 排程驗）。
    schedule = bt.rebalance_schedule(index, config.rebalance_freq, config.min_history)
    schedule_m = bt.rebalance_schedule(index, "M", config.min_history)
    positions = {ts: i for i, ts in enumerate(index)}
    checks.append(_check("每月再平衡次數 > 每季", len(schedule_m) >= 2 * len(bt.rebalance_schedule(index, "Q", 60)),
                         f"{len(schedule_m)} vs {len(bt.rebalance_schedule(index, 'Q', 60))}"))
    checks.append(_check("所有再平衡日都在交易日索引內", all(d in positions for d in schedule)))
    checks.append(_check("首次再平衡前已累積 >= min_history 日",
                         all(positions[d] >= config.min_history for d in schedule)))
    month_end_ok = all(
        d == index[index.to_period("M") == d.to_period("M")][-1] for d in schedule_m
    )
    checks.append(_check("每月排程每個再平衡日都是該月最後一個交易日", month_end_ok))
    checks.append(_check("回測的 log 與排程一致", len(log) == len(schedule), f"{len(log)} vs {len(schedule)}"))

    # ------------------------------------------------------------------
    # 3) daily_portfolio 結構
    # ------------------------------------------------------------------
    print("\n--- daily_portfolio ---")
    expected_columns = {"cash", "holdings_value", "total_value"}
    expected_columns |= set(prices.columns)
    expected_columns |= {f"{t}_weight" for t in prices.columns}
    checks.append(_check("欄位齊全（現金 + 各資產市值 + 各資產權重 + 總市值）",
                         expected_columns.issubset(daily.columns),
                         f"{len(daily.columns)} 欄"))
    checks.append(_check("索引為日期且與價格矩陣一致", daily.index.equals(prices.index)))
    checks.append(_check("無 NaN", not daily.isna().any().any()))

    total_ok = np.allclose(
        daily["total_value"].to_numpy(float),
        daily["cash"].to_numpy(float) + daily["holdings_value"].to_numpy(float),
    )
    checks.append(_check("total_value = cash + holdings_value（逐日）", bool(total_ok)))

    market_sum = daily[list(prices.columns)].sum(axis=1).to_numpy(float)
    checks.append(_check("各資產持倉市值合計 = holdings_value",
                         bool(np.allclose(market_sum, daily["holdings_value"].to_numpy(float)))))

    weight_sum = daily[[f"{t}_weight" for t in prices.columns]].sum(axis=1).to_numpy(float)
    holdings_ratio = daily["holdings_value"].to_numpy(float) / daily["total_value"].to_numpy(float)
    checks.append(_check("各資產權重合計 = 持倉市值佔比",
                         bool(np.allclose(weight_sum, holdings_ratio, atol=1e-9))))

    warmup = daily["holdings_value"].to_numpy(float) <= 0
    checks.append(_check("暖機期（未建倉）組合總值 = 初始資金",
                         bool(np.allclose(daily["total_value"].to_numpy(float)[warmup],
                                          config.initial_capital)),
                         f"{int(warmup.sum())} 日"))
    checks.append(_check("暖機期後有實際持倉", bool((~warmup).sum() > 0), f"{int((~warmup).sum())} 日"))

    # ------------------------------------------------------------------
    # 4) trade_records 結構
    # ------------------------------------------------------------------
    print("\n--- trade_records ---")
    required = ["date", "ticker", "name", "side", "price", "shares", "amount", "fee", "reason"]
    checks.append(_check("欄位齊全", list(trades.columns) == required, f"{list(trades.columns)}"))
    checks.append(_check("有交易記錄", len(trades) > 0, f"{len(trades)} 筆"))
    checks.append(_check("side 只有 BUY / SELL", set(trades["side"].unique()) <= {"BUY", "SELL"},
                         f"{sorted(trades['side'].unique())}"))
    checks.append(_check("reason 全部為 REBALANCE", bool((trades["reason"] == "REBALANCE").all())))
    checks.append(_check("股數為正整數", bool((trades["shares"] > 0).all() and
                                            (trades["shares"] == trades["shares"].astype(int)).all())))
    checks.append(_check("成交金額 = 股數 × 價格",
                         bool(np.allclose(trades["amount"], trades["shares"] * trades["price"]))))
    # V2: 成交價必須係港交所檔位嘅倍數（例如 $80 樓上檔位 $0.05，只可以買 80.25 / 80.30，
    # 唔可以買 80.28）。之前收市價 80.2753 直接用嚟成交，顯示做 80.28，
    # 但 80.28 × 400 = 32,112 同實際金額 32,110.12 對唔上。呢家成交價先捨入到檔位
    #（見 data_utils.round_to_tick），所以價 × 股數 = 金額要準確到仙。
    checks.append(_check("成交價符合港交所檔位",
                         bool(all(abs(float(p) - du.round_to_tick(float(p))) < 1e-9
                                  for p in trades["price"])),
                         f"例如 80.2753 → {du.round_to_tick(80.2753):.2f}"))
    checks.append(_check("成交價 × 股數 = 成交金額（準確到仙）",
                         bool(((trades["amount"] - trades["shares"] * trades["price"]).abs() < 0.005).all())))
    checks.append(_check("手續費 = 成交金額 × 費率",
                         bool(np.allclose(trades["fee"], trades["amount"] * config.fee_rate))))
    checks.append(_check("交易日期都在回測區間內",
                         bool(trades["date"].between(daily.index[0], daily.index[-1]).all())))
    checks.append(_check("所有交易日期都在再平衡日", set(trades["date"]).issubset(set(schedule))))
    checks.append(_check("ticker 都在資產池內", set(trades["ticker"]).issubset(set(prices.columns))))

    # ------------------------------------------------------------------
    # 5) 現金守恒與資金流
    # ------------------------------------------------------------------
    print("\n--- 現金守恒 ---")
    metrics = result.metrics
    cash_check = (
        metrics["initial_capital"]
        + metrics["sell_amount"]
        - metrics["buy_amount"]
        - metrics["total_fees"]
    )
    checks.append(_check("初始資金 + 賣出 − 買入 − 手續費 = 期末現金",
                         abs(cash_check - metrics["final_cash"]) < 1e-6,
                         f"{cash_check:.6f} vs {metrics['final_cash']:.6f}"))
    checks.append(_check("買入總額 + 賣出總額 = 總成交額",
                         abs(metrics["buy_amount"] + metrics["sell_amount"] - metrics["total_traded"]) < 1e-6))
    checks.append(_check("現金全程非負", bool((daily["cash"] >= -1e-9).all()),
                         f"min={daily['cash'].min():.6f}"))

    # ------------------------------------------------------------------
    # 6) 無未來函數：截斷數據重跑，先前交易必須完全相同
    # ------------------------------------------------------------------
    print("\n--- 無未來函數驗證 ---")
    cutoff = log["date"].iloc[min(19, len(log) - 1)]
    cut = index.get_loc(cutoff) + 1
    truncated = bt.run_rebalance_backtest(prices.iloc[:cut], profile, config)
    full_part = trades[trades["date"] <= cutoff].reset_index(drop=True)

    checks.append(_check("截斷後交易筆數一致", len(full_part) == len(truncated.trade_records),
                         f"{len(full_part)} vs {len(truncated.trade_records)}"))
    if len(full_part) and len(full_part) == len(truncated.trade_records):
        same = (
            full_part["date"].equals(truncated.trade_records["date"])
            and full_part["ticker"].equals(truncated.trade_records["ticker"])
            and full_part["side"].equals(truncated.trade_records["side"])
            and np.allclose(full_part["amount"].to_numpy(float),
                            truncated.trade_records["amount"].to_numpy(float))
            and np.allclose(full_part["shares"].to_numpy(float),
                            truncated.trade_records["shares"].to_numpy(float))
        )
        checks.append(
            _check(f"只用到 {cutoff.date()} 為止的數據時，先前交易完全一致（無未來函數）", bool(same))
        )
    else:
        checks.append(_check("可比較的截斷交易", False))

    # ------------------------------------------------------------------
    # 7) 再平衡後的權重約束
    # ------------------------------------------------------------------
    print("\n--- 再平衡日的實際持倉權重 ---")
    holdings = result.daily_holdings
    holds_on_rebalance = holdings[holdings["date"].isin(schedule)]
    if not holds_on_rebalance.empty:
        max_weight_seen = float(holds_on_rebalance.groupby("date")["weight"].sum().max())
        per_asset_max = float(holds_on_rebalance["weight"].max())
        # V2 (整手交易): 實際持倉可以超過上限最多 1 手嘅權重，因為買賣
        # 以手為單位，唔可以買碎股。例如 HK$100,000 本金下 1 手匯豐
        # (400 股 x 約 HK$118) 約佔組合 47%，目標 45% 時買 1 手已經係
        # 最接近嘅選擇 (0 手會低 45 個百分點)，實際權重 47.2% 超出上限
        # 2.2 個百分點係整手取整造成，唔係優化器錯。優化器本身的權重
        # 仍然嚴格滿足上限 (見 check_portfolio.py)。容差 = 再平衡日入面
        # 最大嘅 1 手權重 (每手價值 / 當日組合總值)，由數據即時計出。
        max_lot_weight = 0.0
        for d in schedule:
            if d in result.daily_portfolio.index and d in prices.index:
                pv = float(result.daily_portfolio.loc[d, "total_value"])
                if pv > 0:
                    for tk in prices.columns:
                        max_lot_weight = max(
                            max_lot_weight,
                            float(prices.loc[d, tk]) * du.lot_size(tk, d) / pv,
                        )
        checks.append(_check(f"單一資產權重不超過上限（容差 = 最大 1 手權重 {max_lot_weight:.2%}）",
                             per_asset_max <= profile.max_weight + max_lot_weight,
                             f"max={per_asset_max:.6f} vs cap={profile.max_weight:.2f}"))
        checks.append(_check("再平衡日持倉權重合計 <= 1",
                             max_weight_seen <= 1.0 + 1e-9, f"{max_weight_seen:.6f}"))
    else:
        checks.append(_check("有再平衡日的持倉記錄", False))

    # ------------------------------------------------------------------
    # 8) 費用與頻率的敏感度
    # ------------------------------------------------------------------
    print("\n--- 費率與頻率敏感度 ---")
    zero_fee = bt.run_rebalance_backtest(prices, profile, bt.BacktestConfig(fee_rate=0.0))
    checks.append(_check("零費率時手續費合計 = 0", zero_fee.metrics["total_fees"] == 0.0,
                         f"{zero_fee.metrics['total_fees']}"))
    checks.append(_check("提高費率會令手續費增加",
                         bt.run_rebalance_backtest(prices, profile, bt.BacktestConfig(fee_rate=0.003))
                         .metrics["total_fees"] > metrics["total_fees"]))
    quarterly = bt.run_rebalance_backtest(prices, profile, bt.BacktestConfig(rebalance_freq="Q"))
    checks.append(_check(f"每季再平衡次數少於{bt.FREQ_LABELS[config.rebalance_freq]}",
                         len(quarterly.rebalance_log) < len(log),
                         f"{len(quarterly.rebalance_log)} vs {len(log)}"))
    checks.append(_check("每季再平衡的交易次數也較少",
                         quarterly.metrics["trade_count"] < metrics["trade_count"],
                         f"{quarterly.metrics['trade_count']} vs {metrics['trade_count']}"))

    # ------------------------------------------------------------------
    # 9) 可復現性與指標一致性
    # ------------------------------------------------------------------
    print("\n--- 可復現性與指標 ---")
    repeat = bt.run_rebalance_backtest(prices, profile, config)
    checks.append(_check("兩次回測結果完全一致",
                         bool(np.allclose(repeat.daily_portfolio["total_value"].to_numpy(float),
                                          daily["total_value"].to_numpy(float)))
                         and repeat.trade_records.equals(trades)))
    checks.append(_check("metrics 的期末市值 = 曲線最後一點",
                         abs(metrics["final_value"] - float(daily["total_value"].iloc[-1])) < 1e-6))
    checks.append(_check("累計收益 = 期末 / 期初 − 1",
                         abs(metrics["total_return"] - (metrics["final_value"] / config.initial_capital - 1)) < 1e-9))
    checks.append(_check("最大回撤介於 (-1, 0]", -1.0 < metrics["max_drawdown"] <= 0.0,
                         f"{metrics['max_drawdown']:.4f}"))
    checks.append(_check("換手率為正的有限值", np.isfinite(metrics["turnover_ratio"]) and metrics["turnover_ratio"] > 0,
                         f"{metrics['turnover_ratio']:.4f}"))
    checks.append(_check("回測 Sharpe 為有限值", np.isfinite(metrics.get("sharpe", float("nan"))),
                         f"{metrics.get('sharpe')}"))
    checks.append(_check("回測年化波動為正的有限值", np.isfinite(metrics.get("annualized_volatility", float("nan"))) and metrics["annualized_volatility"] > 0,
                         f"{metrics.get('annualized_volatility')}"))

    # ------------------------------------------------------------------
    # 10) 最新持倉表
    # ------------------------------------------------------------------
    print("\n--- 最新持倉表 ---")
    latest = result.holdings
    checks.append(_check("持倉表欄位齊全",
                         list(latest.columns) == ["ticker", "name", "shares", "price", "market_value", "weight"]))
    checks.append(_check("持倉股數為正", bool((latest["shares"] > 0).all()), f"{len(latest)} 檔"))
    checks.append(_check("持倉市值 = 股數 × 價格",
                         bool(np.allclose(latest["market_value"], latest["shares"] * latest["price"]))))
    checks.append(_check("持倉權重合計 <= 1", float(latest["weight"].sum()) <= 1.0 + 1e-9,
                         f"{latest['weight'].sum():.6f}"))
    checks.append(_check("最新持倉市值合計 = daily_portfolio 最後一日 holdings_value",
                         abs(float(latest["market_value"].sum()) - metrics["final_holdings_value"]) < 1e-6))

    print("\n--- 回測摘要 ---")
    for key in ("initial_capital", "final_value", "total_return", "annualized_return", "max_drawdown",
                "trade_count", "total_fees", "turnover_ratio", "rebalance_count", "solver_failures"):
        print(f"  {key}: {metrics[key]}")
    print("\n最新持倉：")
    print(latest.to_string(index=False))
    print("\n最近 8 筆交易：")
    print(trades.tail(8).to_string(index=False))

    # ------------------------------------------------------------------
    # 輸出
    # ------------------------------------------------------------------
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig = pcharts.portfolio_value_chart(daily)
    path = out_dir / "31_portfolio_value.png"
    fig.savefig(path, bbox_inches="tight")
    pcharts.plt.close(fig)
    print(f"\n圖表已儲存    : {path.resolve()}")

    fig = pcharts.allocation_area_chart(daily)
    path = out_dir / "32_allocation.png"
    fig.savefig(path, bbox_inches="tight")
    pcharts.plt.close(fig)
    print(f"圖表已儲存    : {path.resolve()}")

    trades_path = out_dir / "trade_records.csv"
    trades.to_csv(trades_path, index=False, encoding="utf-8-sig")
    print(f"交易記錄      : {trades_path.resolve()}")

    daily_path = out_dir / "daily_portfolio.csv"
    daily.to_csv(daily_path, index_label="date", encoding="utf-8-sig")
    print(f"每日組合市值  : {daily_path.resolve()}")

    holdings_path = out_dir / "daily_holdings.csv"
    holdings.to_csv(holdings_path, index=False, encoding="utf-8-sig")
    print(f"每日持倉明細  : {holdings_path.resolve()}")

    passed = all(checks)
    print("\n" + ("[OK] 全部檢查通過（投資記錄模組驗收成功）" if passed else "[NG] 有檢查未通過，請看上面 FAIL 項目"))
    print(f"    通過 {sum(checks)} / {len(checks)} 項")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
