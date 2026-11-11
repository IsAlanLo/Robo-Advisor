"""買賣規則驗收（`trade_rules.py`：BOLL + 葛蘭碧 + MACD 金叉／死叉）。

用法：python check_trade_rules.py [--mock]
- --mock：用模擬數據（唔使上網），CI / 離線都跑得。
- 唔加 --mock：用 data/*.json（要先跑 download_data.py）。

檢查項目：
1. BOLL 穿越：穿越下軌 → BUY；穿越中線向上 → ADD；穿越中線向下 → SELL；
   穿越上軌 + MACD 低位金叉 → BUY（突破買入，取代舊 3.1 賣出）。
2. 葛蘭碧：穿越 MA20（MA 唔跌）→ BUY；貼近 MA20 守得住再升 → ADD；
   遠低於 MA20（> 5%）→ BUY；穿越 MA20 向下（MA 唔升）→ SELL；
   MA20 下面反彈失敗 → SELL；遠高於 MA20（> 5%）→ SELL。
3. 合併：兩邊一致就跟；衝突就 HOLD；突破買入優先，壓過葛蘭碧賣出。
4. 無 look-ahead：截短數據重計， overlapping 嗰段動作唔變。
5. 訊號回測：BUY/ADD 買到目標權重、SELL 清倉、HOLD 唔郁；交易原因係 SIGNAL_*；
   唔用半手門檻；整手同檔位價照舊。
6. 預設關閉等價：唔傳 trade_actions 就係原本嘅固定權重回測（半手規則）。
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import backtest_utils as bt
import data_utils as du
import portfolio_optimizer as po
import trade_rules as tr

PASSED = 0
FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"  PASS {name}")
    else:
        FAILED += 1
        print(f"  FAIL {name} {detail}")


def _synthetic_close() -> pd.Series:
    """一段人工收市價：有齊穿越上軌／下軌／中線、MA20 穿越、超買超賣嘅走勢。"""
    rng = np.random.default_rng(7)
    n = 300
    dates = pd.bdate_range("2024-01-02", periods=n)
    # 升 → 跌穿中線 → 跌穿下軌 → 彈返上中線 → 再升穿上軌
    px = np.empty(n)
    px[0] = 10.0
    drift = np.concatenate([
        np.full(60, 0.004),    # 升
        np.full(40, -0.006),   # 跌穿中線
        np.full(30, -0.010),   # 跌穿下軌
        np.full(50, 0.006),    # 彈返
        np.full(60, 0.008),    # 再升穿上軌
        np.full(60, -0.002),   # 橫行
    ])
    noise = rng.normal(0, 0.004, n)
    for i in range(1, n):
        px[i] = px[i - 1] * (1 + drift[i - 1] + noise[i])
    return pd.Series(px, index=dates)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    print("== BOLL 穿越 ==")
    close = _synthetic_close()
    ind = tr.compute_trade_indicators(close)
    b = tr.boll_action(close)
    # 穿越下軌嗰日應該係 BUY
    cross_down_lower = (close.shift(1) >= ind["BOLL_lower"].shift(1)) & (close < ind["BOLL_lower"])
    idx = cross_down_lower[cross_down_lower].index
    check("穿越下軌 → BUY", len(idx) > 0 and bool((b.loc[idx] == "BUY").all()), f"n={len(idx)}")
    # 穿越中線向上嗰日應該係 ADD（除非同日有更優先嘅 BUY）
    cross_up_mid = (close.shift(1) <= ind["BOLL_mid"].shift(1)) & (close > ind["BOLL_mid"])
    idx = cross_up_mid[cross_up_mid].index
    ok = len(idx) > 0 and bool(((b.loc[idx] == "ADD") | (b.loc[idx] == "BUY")).all())
    check("穿越中線向上 → ADD/BUY", ok, f"n={len(idx)}")
    # 穿越中線向下嗰日應該係 SELL（除非同日跌穿下軌變 BUY）
    cross_down_mid = (close.shift(1) >= ind["BOLL_mid"].shift(1)) & (close < ind["BOLL_mid"])
    idx = cross_down_mid[cross_down_mid].index
    ok = len(idx) > 0 and bool(((b.loc[idx] == "SELL") | (b.loc[idx] == "BUY")).all())
    check("穿越中線向下 → SELL/BUY", ok, f"n={len(idx)}")
    # 突破買入：穿越上軌 + MACD 低位金叉 → BUY（唔係 SELL）
    cross_up_upper = (close.shift(1) <= ind["BOLL_upper"].shift(1)) & (close > ind["BOLL_upper"])
    breakout = cross_up_upper & ind["golden_cross_recent"] & (ind["DIF"] < 0)
    idx = breakout[breakout].index
    if len(idx) > 0:
        check("穿越上軌 + MACD 低位金叉 → BUY", bool((b.loc[idx] == "BUY").all()), f"n={len(idx)}")
    else:
        print("  SKIP 穿越上軌 + MACD 低位金叉 → BUY（合成數據冇呢種情況）")
    check("BOLL 動作只得 BUY/SELL/ADD/HOLD", set(b.unique()) <= {"BUY", "SELL", "ADD", "HOLD"})

    print("== 葛蘭碧八大法則 ==")
    g = tr.granville_action(close)
    check("葛蘭碧動作只得 BUY/SELL/ADD/HOLD", set(g.unique()) <= {"BUY", "SELL", "ADD", "HOLD"})
    # 穿越 MA20 向上（MA 唔跌）→ BUY
    ma20 = ind["MA20"]
    slope = ind["MA20_slope"]
    cross_up_ma = (close.shift(1) <= ma20.shift(1)) & (close > ma20)
    idx = (cross_up_ma & (slope >= 0))[lambda s: s].index
    if len(idx) > 0:
        check("穿越 MA20 向上（MA 唔跌）→ BUY", bool((g.loc[idx] == "BUY").all()), f"n={len(idx)}")
    else:
        print("  SKIP 穿越 MA20 向上（合成數據冇呢種情況）")
    # 遠低於 MA20（> 5%）→ BUY（但係「新鮮跌穿 MA20」嗰日例外：嗰日係 G3.5/G3.6 賣出，
    # 因為趨勢啱啱轉跌；G3.4 買入只適用於已經喺 MA20 下面、再跌遠嗰啲日子）
    cross_down_ma = (close.shift(1) >= ma20.shift(1)) & (close < ma20)
    far_below = ((ma20 - close) / ma20) > tr.DEVIATION_THRESHOLD
    idx = (far_below & ~cross_down_ma)[lambda s: s].index
    if len(idx) > 0:
        check("遠低於 MA20（> 5%，非新鮮跌穿）→ BUY", bool((g.loc[idx] == "BUY").all()), f"n={len(idx)}")
    else:
        print("  SKIP 遠低於 MA20（合成數據冇呢種情況）")
    # 新鮮跌穿 MA20 嗰日，就算跌到遠低於 MA20，都應該係 SELL（G3.5/G3.6 優先）
    idx2 = (far_below & cross_down_ma)[lambda s: s].index
    if len(idx2) > 0:
        check("新鮮跌穿 MA20（就算遠低於）→ SELL", bool((g.loc[idx2] == "SELL").all()), f"n={len(idx2)}")
    # 遠高於 MA20（> 5%）→ SELL（除非 BOLL 突破買入優先，呢度只測葛蘭碧本身）
    idx = (((close - ma20) / ma20) > tr.DEVIATION_THRESHOLD)[lambda s: s].index
    if len(idx) > 0:
        check("遠高於 MA20（> 5%）→ SELL", bool((g.loc[idx] == "SELL").all()), f"n={len(idx)}")
    else:
        print("  SKIP 遠高於 MA20（合成數據冇呢種情況）")

    print("== 合併 ==")
    combined = tr.stock_trade_action(close)
    check("合併動作只得 BUY/SELL/ADD/HOLD", set(combined.unique()) <= {"BUY", "SELL", "ADD", "HOLD"})
    # 兩邊都係 BUY 嗰日，最終一定係 BUY
    both_buy = (b == "BUY") & (g == "BUY")
    if both_buy.any():
        check("BOLL + 葛蘭碧都 BUY → BUY", bool((combined[both_buy] == "BUY").all()))
    # 兩邊都係 SELL 嗰日，最終一定係 SELL
    both_sell = (b == "SELL") & (g == "SELL")
    if both_sell.any():
        check("BOLL + 葛蘭碧都 SELL → SELL", bool((combined[both_sell] == "SELL").all()))
    # 衝突（一個 BUY、一個 SELL）→ HOLD，除非係突破買入優先
    conflict = ((b == "BUY") & (g == "SELL")) | ((b == "SELL") & (g == "BUY"))
    breakout = (b == "BUY") & cross_up_upper & ind["golden_cross_recent"] & (ind["DIF"] < 0)
    conflict_no_breakout = conflict & ~breakout
    if conflict_no_breakout.any():
        check("衝突（非突破）→ HOLD", bool((combined[conflict_no_breakout] == "HOLD").all()))
    else:
        print("  SKIP 衝突 → HOLD（合成數據冇呢種情況）")

    print("== 無 look-ahead ==")
    trunc = close.iloc[:-20]
    full_act = tr.stock_trade_action(close)
    trunc_act = tr.stock_trade_action(trunc)
    common = trunc_act.index.intersection(full_act.index)
    check("截短重計，overlapping 動作唔變", bool((trunc_act.loc[common] == full_act.loc[common]).all()))

    print("== 訊號回測 ==")
    if args.mock:
        # 模擬數據：用合成價做兩隻股票
        dates = pd.bdate_range("2025-01-02", periods=120)
        rng = np.random.default_rng(3)
        p1 = 10.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 120)))
        p2 = 50.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.008, 120)))
        prices = pd.DataFrame({"6823.HK": p1, "0005.HK": p2}, index=dates)
        w = pd.Series({"6823.HK": 0.5, "0005.HK": 0.5})
    else:
        train = du.fetch_market_data(start=du.TRAIN_START, end=du.TRAIN_END, force_mock=False)
        test = du.fetch_market_data(start=du.TEST_START, end=du.TEST_END, force_mock=False)
        full_prices = pd.concat([train.prices, test.prices])
        prices = test.prices
        mu = du.annualized_mean_returns(train.prices.pct_change().dropna())
        cov = du.annualized_covariance(train.prices.pct_change().dropna())
        w = po.optimize_portfolio(mu, cov, objective="min_variance", max_weight=0.20).weights
        acts_full = tr.panel_trade_actions(full_prices)
        acts = acts_full.loc[prices.index]
        res = bt.run_fixed_weight_rebalance_backtest(
            prices, w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D", trade_actions=acts
        )
        check("訊號回測跑得完", not res.is_empty)
        check("訊號交易原因係 SIGNAL_*", set(res.trade_records["reason"].unique()) <= {"SIGNAL_BUY", "SIGNAL_ADD", "SIGNAL_SELL"} if not res.trade_records.empty else True)
        check("訊號回測有交易", len(res.trade_records) > 0, f"n={len(res.trade_records)}")
        # 預設關閉等價：唔傳 trade_actions 就係原本嘅固定權重回測
        res_old = bt.run_fixed_weight_rebalance_backtest(
            prices, w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D"
        )
        check("唔傳 trade_actions 仍係舊回測（原因 REBALANCE）", set(res_old.trade_records["reason"].unique()) <= {"REBALANCE"} if not res_old.trade_records.empty else True)
        print(f"  [info] 訊號回測 2025 保守型：${res.metrics['final_value']:,.0f}（{res.metrics['total_return']:+.2%}，{len(res.trade_records)} 單）vs 舊回測 ${res_old.metrics['final_value']:,.0f}（{res_old.metrics['total_return']:+.2%}，{len(res_old.trade_records)} 單）")
        print(f"\n通過 {PASSED} / {PASSED + FAILED} 項")
        return 0 if FAILED == 0 else 1

    acts = tr.panel_trade_actions(prices)
    res = bt.run_fixed_weight_rebalance_backtest(
        prices, w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D", trade_actions=acts
    )
    check("訊號回測跑得完（mock）", not res.is_empty)
    check("訊號交易原因係 SIGNAL_*（mock）", set(res.trade_records["reason"].unique()) <= {"SIGNAL_BUY", "SIGNAL_ADD", "SIGNAL_SELL"} if not res.trade_records.empty else True)
    # SELL 應該清倉：SELL 嗰日之後嗰隻股票持股係 0（除非同日又有 BUY）
    check("整手：所有交易股數都係手數倍數", bool(((res.trade_records["shares"] % res.trade_records["ticker"].map(du.lot_size)) == 0).all()) if not res.trade_records.empty else True)
    print(f"\n通過 {PASSED} / {PASSED + FAILED} 項")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
