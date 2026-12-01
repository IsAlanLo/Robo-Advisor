"""三層跟蹤框架驗收腳本：不開 Streamlit，直接驗證 regime.py。

用法（PowerShell / cmd 皆可）：
    python check_regime.py            # 用本地鎖定 JSON 真實數據
    python check_regime.py --mock     # 強制模擬數據（離線可用）

全部檢查通過時 exit code = 0，否則 = 1。
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import backtest_utils as bt
import data_utils as du
import regime as rg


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
    parser = argparse.ArgumentParser(description="三層跟蹤框架自檢")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    checks: list[bool] = []
    data = du.load_locked_prices(force_mock=args.mock)
    prices = data.prices
    print(f"載入數據：{len(prices)} 行，{prices.index[0].date()} → {prices.index[-1].date()}")

    # --- 1) 模式三者互斥、覆蓋全部日子 ---
    print("\n--- 模式分類 ---")
    modes = rg.panel_modes(prices)
    checks.append(_check("模式只有 bull / bear / range 三種",
                         bool(set(modes.stack().unique()) <= {"bull", "bear", "range"})))
    checks.append(_check("模式冇 NaN（每日每隻都有模式）",
                         bool(modes.notna().all().all())))

    # --- 2) 多頭模式必須符合框架條件 ---
    print("\n--- 模式條件 ---")
    close = prices["0883.HK"]
    feat = rg.compute_features(close)
    mode = rg.classify_mode(feat)
    bull_days = mode[mode == "bull"]
    ok_bull = True
    for d in bull_days.index:
        f = feat.loc[d]
        aligned = f["MA5"] > f["MA10"] > f["MA20"] > f["MA60"]
        above_long = f["close"] > f["MA120"] and (pd.isna(f["MA250"]) or f["close"] > f["MA250"])
        slope_ok = (pd.isna(f["slope120"]) or f["slope120"] >= 0) and (pd.isna(f["slope250"]) or f["slope250"] >= 0)
        if not (aligned and above_long and slope_ok):
            ok_bull = False
            break
    checks.append(_check("多頭日子全部符合均線順排 + 企喺 MA120/MA250 上方 + 斜率唔向下",
                         ok_bull, f"多頭 {len(bull_days)} 日"))
    bear_days = mode[mode == "bear"]
    ok_bear = True
    for d in bear_days.index:
        f = feat.loc[d]
        aligned = f["MA5"] < f["MA10"] < f["MA20"] < f["MA60"]
        below_long = f["close"] < f["MA120"] and (pd.isna(f["MA250"]) or f["close"] < f["MA250"])
        slope_ok = (pd.isna(f["slope120"]) or f["slope120"] <= 0) and (pd.isna(f["slope250"]) or f["slope250"] <= 0)
        if not (aligned and below_long and slope_ok):
            ok_bear = False
            break
    checks.append(_check("空頭日子全部符合均線反向順排 + 壓喺 MA120/MA250 下方 + 斜率唔向上",
                         ok_bear, f"空頭 {len(bear_days)} 日"))
    # 唔做空：空頭模式嘅動作只可以係 exit（離場／唔買）或 hold（修復觀察），絕對唔可以係 buy。
    acts = rg.panel_actions(prices)
    # 注意：呢個 pandas 版本嘅 DataFrame.stack() 唔會自動 drop 布林遮罩產生嘅 NaN，
    # 所以先 stack 再用模式篩選，唔好先遮罩再 stack。
    bear_actions = acts.stack()[modes.stack() == "bear"]
    checks.append(_check("空頭模式絕對唔會買入（只係不抄底，唔做空）",
                         bool(((bear_actions == "exit") | (bear_actions == "hold")).all()),
                         f"空頭 {len(bear_actions)} 個股票日"))

    # --- 3) 動作只有三種，唔會有 NaN ---
    print("\n--- 動作 ---")
    checks.append(_check("動作只有 buy / hold / exit 三種",
                         bool(set(acts.stack().unique()) <= {"buy", "hold", "exit"})))
    checks.append(_check("動作冇 NaN", bool(acts.notna().all().all())))

    # --- 4) 無未來函數：截斷數據重計，截斷點之前嘅動作完全相同 ---
    print("\n--- 無未來函數 ---")
    cut = len(prices) // 2
    full_acts = rg.panel_actions(prices)
    cut_acts = rg.panel_actions(prices.iloc[:cut])
    checks.append(_check("截斷後重計，截斷點之前嘅動作完全相同",
                         bool((full_acts.iloc[:cut] == cut_acts).all().all())))

    # --- 5) effective_weights 性質 ---
    print("\n--- 權重轉換 ---")
    base = pd.Series(0.1, index=prices.columns)
    cur = pd.Series(0.1, index=prices.columns)
    all_exit = pd.DataFrame("exit", index=prices.index, columns=prices.columns)
    checks.append(_check("全部 exit → 回傳 None（嗰日唔再平衡，唔轉現金）",
                         rg.effective_weights(base, all_exit, prices.index[-1], cur) is None))
    all_buy = pd.DataFrame("buy", index=prices.index, columns=prices.columns)
    out = rg.effective_weights(base, all_buy, prices.index[-1], cur)
    checks.append(_check("全部 buy → 權重唔變，和 = 1",
                         out is not None and bool(np.allclose(out, base)) and abs(float(out.sum()) - 1.0) < 1e-12))
    mixed = pd.DataFrame("buy", index=prices.index, columns=prices.columns)
    mixed.iloc[:, 0] = "exit"
    out = rg.effective_weights(base, mixed, prices.index[-1], cur)
    checks.append(_check("部分 exit → 嗰隻歸零，剩低重新分配，和 = 1",
                         out is not None and out.iloc[0] == 0.0 and abs(float(out.sum()) - 1.0) < 1e-12,
                         f"和 = {float(out.sum()):.6f}" if out is not None else "None"))
    mixed_hold = pd.DataFrame("hold", index=prices.index, columns=prices.columns)
    mixed_hold.iloc[:, 0] = "buy"
    cur2 = pd.Series(0.05, index=prices.columns)
    out = rg.effective_weights(base, mixed_hold, prices.index[-1], cur2)
    checks.append(_check("hold → 用現有權重（唔郁）；buy 攞走剩低資金，和 = 1",
                         out is not None and bool(np.allclose(out.iloc[1:], 0.05)) and abs(float(out.sum()) - 1.0) < 1e-12,
                         f"和 = {float(out.sum()):.6f}" if out is not None else "None"))
    # 冇動作數據嘅日子（框架未計得出）當全部 buy。
    empty = pd.DataFrame(index=pd.DatetimeIndex([]), columns=prices.columns)
    out = rg.effective_weights(base, empty, prices.index[-1], cur)
    checks.append(_check("動作表未覆蓋嗰日 → 當全部 buy（唔會無端端唔買）",
                         out is not None and bool(np.allclose(out, base))))

    # --- 6) 框架預設關閉：唔傳 actions 就等於舊版行為 ---
    print("\n--- 框架預設關閉 ---")
    w = pd.Series({t: (0.45 if t in ("0883.HK", "0005.HK") else 0.1 if t == "0941.HK" else 0.0)
                   for t in prices.columns})
    r1 = bt.run_fixed_weight_rebalance_backtest(
        prices.iloc[-60:], w, initial_capital=1_000_000.0, fee_rate=0.0, rebalance_freq="D")
    r2 = bt.run_fixed_weight_rebalance_backtest(
        prices.iloc[-60:], w, initial_capital=1_000_000.0, fee_rate=0.0, rebalance_freq="D",
        actions=None)
    checks.append(_check("唔傳 actions = 舊版行為，兩個結果完全相同",
                         abs(r1.metrics["final_value"] - r2.metrics["final_value"]) < 1e-9
                         and r1.metrics["trade_count"] == r2.metrics["trade_count"],
                         f"${r1.metrics['final_value']:,.0f} vs ${r2.metrics['final_value']:,.0f}"))
    r3 = bt.run_fixed_weight_rebalance_backtest(
        prices.iloc[-60:], w, initial_capital=1_000_000.0, fee_rate=0.0, rebalance_freq="D",
        actions=rg.panel_actions(prices.iloc[-60:]))
    print(f"（對照：有框架嗰次 ${r3.metrics['final_value']:,.0f}，{r3.metrics['trade_count']} 單；"
          "上面嘅 PASS 只係保證預設關閉。）")

    # --- 7) 最新模式表 ---
    print("\n--- 儀表板 ---")
    latest = rg.latest_regime(prices)
    checks.append(_check("最新模式表有 10 隻股票", len(latest) == 10, f"{len(latest)} 隻"))
    checks.append(_check("最新模式表模式只有三種",
                         bool(set(latest["模式"].unique()) <= {"多頭跟蹤", "空頭跟蹤", "震盪觀望"})))

    passed = sum(checks)
    print(f"\n{'[OK] 全部檢查通過' if passed == len(checks) else '[FAIL] 有檢查未通過'}"
          f"（三層跟蹤框架驗收）\n    通過 {passed} / {len(checks)} 項")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
