"""技術訊號驗收腳本：不開 Streamlit，直接驗證 signals.py。

用法（PowerShell / cmd 皆可）：
    python check_signals.py            # 用本地鎖定 JSON 真實數據
    python check_signals.py --mock     # 強制模擬數據（離線可用）

全部檢查通過時 exit code = 0，否則 = 1。
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import backtest_utils as bt
import data_utils as du
import signals as sg


def _make_stdout_forgiving() -> None:
    """Windows 控制台常是 GBK 編碼，遇到無法編碼的字符時不要讓程式崩潰。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return bool(ok)


def main() -> int:
    _make_stdout_forgiving()
    parser = argparse.ArgumentParser(description="技術訊號自檢")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    checks: list[bool] = []
    data = du.load_locked_prices(force_mock=args.mock)
    prices = data.prices
    print(f"載入數據：{len(prices)} 行，{prices.index[0].date()} → {prices.index[-1].date()}")

    # --- 1) 指標數式同 K 線圖一致 ---
    print("\n--- 指標數式 ---")
    close = prices["0883.HK"]
    ind = sg.compute_indicators(close)
    checks.append(_check("MA20 = BOLL 中軌",
                         bool(np.allclose(ind["MA20"].dropna(), ind["BOLL_mid"].dropna()))))
    checks.append(_check("BOLL 上軌 = 中軌 + 2σ",
                         bool(np.allclose((ind["BOLL_upper"] - ind["BOLL_mid"]).dropna(),
                                          2.0 * close.rolling(20).std().dropna()))))
    checks.append(_check("MACD hist = DIF - DEA",
                         bool(np.allclose(ind["MACD_hist"].dropna(), (ind["DIF"] - ind["DEA"]).dropna()))))
    checks.append(_check("%B 喺 [0, 1] 以外只會係穿軌（唔會係 NaN 之外嘅怪值）",
                         bool(ind["pct_b"].dropna().between(-1.0, 2.0).all())))

    # --- 2) 評分範圍與標籤一致 ---
    print("\n--- 評分 ---")
    scores = sg.panel_scores(prices)
    checks.append(_check("總分介於 -3 至 +3",
                         bool(scores.stack().between(-3, 3).all())))
    detail = sg.score_signals(close)
    checks.append(_check("總分 = 三項評分之和",
                         bool((detail["total"] == detail["ma_score"] + detail["macd_score"] + detail["boll_score"]).all())))
    checks.append(_check("標籤同總分一致（>=2 強勢，<=-2 弱勢，其餘中性）",
                         bool(((detail["total"] >= 2) == (detail["label"] == "強勢")).all()
                              and ((detail["total"] <= -2) == (detail["label"] == "弱勢")).all())))
    latest = sg.latest_signals(prices)
    checks.append(_check("最新訊號表有 10 隻股票", len(latest) == 10, f"{len(latest)} 隻"))

    # --- 3) 過濾邏輯 ---
    print("\n--- 趨勢過濾 ---")
    weights = pd.Series(0.1, index=prices.columns)
    all_bad = pd.DataFrame(-3, index=prices.index, columns=prices.columns)
    checks.append(_check("全部唔合格 → 回傳 None（嗰日唔再平衡）",
                         sg.filtered_weights(weights, all_bad, prices.index[-1]) is None))
    all_good = pd.DataFrame(3, index=prices.index, columns=prices.columns)
    out = sg.filtered_weights(weights, all_good, prices.index[-1])
    checks.append(_check("全部合格 → 權重唔變",
                         out is not None and bool(np.allclose(out, weights))))
    mixed = pd.DataFrame(0, index=prices.index, columns=prices.columns)
    mixed.iloc[:, 0] = -3
    out = sg.filtered_weights(weights, mixed, prices.index[-1])
    checks.append(_check("部分唔合格 → 嗰隻歸零，剩低重新分配，和 = 1",
                         out is not None and out.iloc[0] == 0.0 and abs(float(out.sum()) - 1.0) < 1e-12,
                         f"和 = {float(out.sum()):.6f}" if out is not None else "None"))
    zero_weight = pd.Series(0.0, index=prices.columns)
    zero_weight.iloc[0] = 1.0
    out = sg.filtered_weights(zero_weight, mixed, prices.index[-1])
    checks.append(_check("合格嗰啲目標權重加埋係 0 → 回傳 None（唔會除以零）",
                         out is None))

    # --- 4) 無未來函數：截斷數據重計，截斷點之前嘅分數完全相同 ---
    print("\n--- 無未來函數 ---")
    cut = len(prices) // 2
    full_scores = sg.panel_scores(prices)
    cut_scores = sg.panel_scores(prices.iloc[:cut])
    checks.append(_check("截斷後重計，截斷點之前嘅分數完全相同",
                         bool(np.allclose(full_scores.iloc[:cut].fillna(0), cut_scores.fillna(0)))))

    # --- 5) 過濾預設關閉：唔傳 scores 同原本固定權重回測結果完全相同 ---
    print("\n--- 過濾預設關閉 ---")
    w = pd.Series({t: (0.45 if t in ("0883.HK", "0005.HK") else 0.1 if t == "0941.HK" else 0.0)
                   for t in prices.columns})
    r1 = bt.run_fixed_weight_rebalance_backtest(
        prices.iloc[-60:], w, initial_capital=1_000_000.0, fee_rate=0.0, rebalance_freq="D")
    r2 = bt.run_fixed_weight_rebalance_backtest(
        prices.iloc[-60:], w, initial_capital=1_000_000.0, fee_rate=0.0, rebalance_freq="D",
        scores=None)
    checks.append(_check("唔傳 scores（或傳 None）= 舊版行為，兩個結果完全相同",
                         abs(r1.metrics["final_value"] - r2.metrics["final_value"]) < 1e-9
                         and r1.metrics["trade_count"] == r2.metrics["trade_count"],
                         f"${r1.metrics['final_value']:,.0f} vs ${r2.metrics['final_value']:,.0f}"))
    r3 = bt.run_fixed_weight_rebalance_backtest(
        prices.iloc[-60:], w, initial_capital=1_000_000.0, fee_rate=0.0, rebalance_freq="D",
        scores=sg.panel_scores(prices.iloc[-60:]))
    print(f"（對照：有過濾嗰次 ${r3.metrics['final_value']:,.0f}，{r3.metrics['trade_count']} 單；"
          "過濾一定會改變結果，上面嘅 PASS 只係保證預設關閉。）")

    passed = sum(checks)
    print(f"\n{'[OK] 全部檢查通過' if passed == len(checks) else '[FAIL] 有檢查未通過'}"
          f"（技術訊號驗收）\n    通過 {passed} / {len(checks)} 項")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
