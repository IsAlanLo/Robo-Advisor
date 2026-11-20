"""重新生成 README 裏面所有 2025 回測數字。

用法：
    .venv\\Scripts\\python.exe make_report.py

輸出：螢幕上印一段可以直接貼入 README 的 markdown（表格 + 數字），
      同時寫 reports_2025/readme_numbers.md。
每個數字都由現行 code 即時計算，冇手抄。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import backtest_utils as bt
import data_utils as du
import portfolio_optimizer as po
import risk_profile as rp
import trade_rules as tr
import volatility as vb


def git_hash() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def pct(x) -> str:
    return "N/A" if x is None or (isinstance(x, float) and x != x) else f"{x:+.2f}%"


def bar_weights(res, cap):
    dp = res.daily_portfolio
    cols = [c for c in dp.columns if c.endswith("_weight")]
    w = dp[cols]
    mx_bar = float(w.max().max())
    over_bar = int((w > cap + 1e-9).any(axis=1).sum())
    eod = w.groupby(dp.index.date).last()
    mx_eod = float(eod.max().max())
    over_day = int((eod > cap + 1e-9).any(axis=1).sum())
    return mx_bar, over_bar, len(dp), mx_eod, over_day, len(eod)


def main() -> int:
    out: list[str] = []
    say = out.append

    train = du.load_locked_prices().prices
    test_d = du.load_test_prices().prices
    test_h = du.load_test_hourly_prices().prices
    volume = du.load_locked_volume()
    actions = tr.execution_actions(
        tr.panel_trade_actions(pd.concat([train, test_d]), volume=volume), lag=1
    ).loc[test_d.index]

    rets = du.daily_returns(train)
    mu = du.annualized_mean_returns(rets)
    cov = du.annualized_covariance(rets)

    say(f"<!-- 由 make_report.py 生成，commit {git_hash()}，"
        f"train {train.index[0].date()}→{train.index[-1].date()} ({len(train)} 日)，"
        f"test {test_h.index[0].date()}→{test_h.index[-1].date()} ({len(test_h)} 個小時 bar) -->")

    # ---------- 基準 ----------
    say("\n### 基準（2025 全年）\n")
    say("| 基準 | 回報 | 說明 |")
    say("| --- | --- | --- |")
    hsi = du.load_hsi_prices()
    hsi_ret = float(hsi.iloc[-1] / hsi.iloc[0] - 1.0)
    say(f"| ^HSI 恆生指數 | **{pct(hsi_ret * 100)}** | 價格指數，**唔計股息** |")
    hsi_tr = du.load_hsi_total_prices()
    tr_ret = float(hsi_tr.iloc[-1] / hsi_tr.iloc[0] - 1.0)
    say(f"| 2800.HK 盈富基金（調整價） | **{pct(tr_ret * 100)}** | 總回報代理，**含股息再投資** |")
    n = len(test_h.columns)
    eq = pd.Series([1.0 / n] * n, index=test_h.columns)
    r_1n = bt.run_fixed_weight_rebalance_backtest(test_h, eq, 1_000_000.0, 0.0, "D",
                                                  max_weight=None)
    m1 = r_1n.metrics
    say(f"| 等權重 1/N（固定權重再平衡） | **{pct(m1['total_return'] * 100)}** "
        f"| 唔用訊號，每隻 10%，MDD {m1['max_drawdown'] * 100:.2f}% |")
    say(f"\n> 兩個恆指基準差 **{(tr_ret - hsi_ret) * 100:.1f}pp**，正好就係恆指成分股股息率。")

    # ---------- 三個風險等級 ----------
    say("\n### 三個風險等級（手續費 $0）\n")
    say("| 等級 | 固定權重 | 訊號版 | MDD（訊號版） | 交易數（訊號版） | 最大單一權重（收市 / 日內） | 超標日 |")
    say("| --- | --- | --- | --- | --- | --- | --- |")
    rows = {}
    for key in ("conservative", "balanced", "aggressive"):
        p = rp.profile_from_key(key)
        w = po.optimize_portfolio(mu, cov, objective=p.objective,
                                  max_weight=p.max_weight,
                                  risk_free=du.RISK_FREE_RATE).weights
        rf_ = bt.run_fixed_weight_rebalance_backtest(test_h, w, 1_000_000.0, 0.0, "D",
                                                     max_weight=p.max_weight)
        rs = bt.run_fixed_weight_rebalance_backtest(test_h, w, 1_000_000.0, 0.0, "D",
                                                    trade_actions=actions,
                                                    max_weight=p.max_weight)
        mxb, ob, nb, mxe, od, nd = bar_weights(rs, p.max_weight)
        rows[key] = dict(w=w, fixed=rf_, sig=rs, mxb=mxb, ob=ob, nb=nb, mxe=mxe, od=od, nd=nd)
        say(f"| {p.name.split('（')[0]}（cap {p.max_weight:.0%}） "
            f"| {pct(rf_.metrics['total_return'] * 100)} "
            f"| {pct(rs.metrics['total_return'] * 100)} "
            f"| {rs.metrics['max_drawdown'] * 100:.2f}% "
            f"| {rs.metrics['trade_count']} "
            f"| {mxe:.2%} / {mxb:.2%} "
            f"| {od} / {nd} |")

    # ---------- STRONG_BUY 封頂前後 ----------
    say("\n### STRONG_BUY 超配與上限漂移\n")
    say("| 等級 | 版本 | 最大單一權重 | 超標 bar | 修剪交易 | 回報 |")
    say("| --- | --- | --- | --- | --- | --- |")
    for key in ("conservative", "balanced", "aggressive"):
        p = rp.profile_from_key(key)
        w = rows[key]["w"]
        hold = bt.run_fixed_weight_rebalance_backtest(test_h, w, 1_000_000.0, 0.0, "D",
                                                       trade_actions=actions, max_weight=None)
        mxb, ob, nb, mxe, od, nd = bar_weights(hold, p.max_weight)
        trim_hold = int((hold.trade_records["reason"] == "RISK_CAP_TRIM").sum()) if not hold.trade_records.empty else 0
        trim_new = int((rows[key]["sig"].trade_records["reason"] == "RISK_CAP_TRIM").sum()) if not rows[key]["sig"].trade_records.empty else 0
        say(f"| {p.name.split('（')[0]} | 舊版（唔封頂） | {mxb:.2%} | {ob} / {nb} | {trim_hold} "
            f"| {pct(hold.metrics['total_return'] * 100)} |")
        say(f"| {p.name.split('（')[0]} | 新版（封頂 + 修剪） | {rows[key]['mxb']:.2%} "
            f"| {rows[key]['ob']} / {rows[key]['nb']} | {trim_new} "
            f"| {pct(rows[key]['sig'].metrics['total_return'] * 100)} |")

    # ---------- ML 樣本外 ----------
    say("\n### ML 樣本外（2025）\n")
    try:
        summary = Path("reports_2025/ml_oos_2025.csv")
        if summary.exists():
            d = pd.read_csv(summary, encoding="utf-8-sig")
            rmse_col = [c for c in d.columns if "RMSE" in c][0]
            r2_col = [c for c in d.columns if "R²" in c][0]
            say(f"- 平均 RMSE（5 日）：**{d[rmse_col].mean():.4f}**")
            say(f"- 平均 R²（2025）：**{d[r2_col].mean():+.4f}**")
            say(f"- 訓練樣本 {int(d['訓練樣本'].iloc[0])} 日、測試樣本 {int(d['測試樣本 (2025)'].iloc[0])} 日"
                f"（逐隻 {len(d)} 隻）")
            say(f"- R² 為正只有 "
                f"{int((d[r2_col] > 0).sum())} / {len(d)} 隻")
        else:
            say("- reports_2025/ml_oos_2025.csv 唔存在，請先跑 `python backtest_2025.py`")
    except Exception as exc:
        say(f"- 讀 ml_oos_2025.csv 失敗：{exc}")

    # ---------- 波動率模型 ----------
    say("\n### 波動率模型（walk-forward）\n")
    fc = vb.predict_volatility(train, include_rf=True)
    say("| 模型 | 平均 R² | 平均 QLIKE | QLIKE 勝 naive |")
    say("| --- | --- | --- | --- |")
    say(f"| **HAR-RV** | **{fc.oos_mean_r2:+.3f}** | **{fc.oos_mean_qlike:+.3f}** "
        f"| **{fc.beats_naive_count} / {fc.n_tickers}** |")
    if "RF OOS R²" in fc.detail:
        say(f"| RandomForest | {fc.detail['RF OOS R²'].mean():+.3f} "
            f"| {fc.detail['RF QLIKE'].mean():+.3f} | — |")
    say(f"| naive（22 日已實現波動） | {fc.oos_mean_r2_naive:+.3f} "
        f"| {fc.oos_mean_qlike_naive:+.3f} | — |")

    # ---------- HAR Σ 接回組合 ----------
    # 口徑：固定權重（唔用訊號），同「三個風險等級」表的固定權重欄可比。
    # μ 完全唔動，所以權重變化只可以歸因於風險估計變了。
    say("\n### 把 HAR 波動接回組合（2025 實測，固定權重）\n")
    cov_fc = vb.covariance_from_vol(cov, fc.forecast)
    say("| 等級 | 歷史 Σ | HAR Σ | 預測組合波動（歷史 → HAR） |")
    say("| --- | --- | --- | --- |")
    for key in ("conservative", "balanced", "aggressive"):
        p = rp.profile_from_key(key)
        wb = po.optimize_portfolio(mu, cov, objective=p.objective,
                                   max_weight=p.max_weight, risk_free=du.RISK_FREE_RATE)
        wa = po.optimize_portfolio(mu, cov_fc, objective=p.objective,
                                   max_weight=p.max_weight, risk_free=du.RISK_FREE_RATE)
        rb = bt.run_fixed_weight_rebalance_backtest(
            test_h, wb.weights, 1_000_000.0, 0.0, "D", max_weight=p.max_weight)
        ra = bt.run_fixed_weight_rebalance_backtest(
            test_h, wa.weights, 1_000_000.0, 0.0, "D", max_weight=p.max_weight)
        say(f"| {p.name.split('（')[0]} "
            f"| {pct(rb.metrics['total_return'] * 100)}（MDD {rb.metrics['max_drawdown'] * 100:.2f}%） "
            f"| {pct(ra.metrics['total_return'] * 100)}（MDD {ra.metrics['max_drawdown'] * 100:.2f}%） "
            f"| {vb.portfolio_forecast_vol(wb.weights, cov):.2%} → "
            f"{vb.portfolio_forecast_vol(wa.weights, cov_fc):.2%} |")

    # ---------- 風險預算 inverse-vol ----------
    # 口徑同上：固定權重，同 1/N 基準可比（1/N 亦係固定權重、唔用訊號）。
    say("\n### 風險預算（inverse-vol，固定權重）對照\n")
    say("| 上限 | 回報 | MDD |")
    say("| --- | --- | --- |")
    for cap in (0.15, 0.20, 0.25):
        iv = vb.inverse_vol_weights(fc.forecast, cap)
        r = bt.run_fixed_weight_rebalance_backtest(test_h, iv, 1_000_000.0, 0.0, "D",
                                                    max_weight=cap)
        say(f"| {cap:.0%} | {pct(r.metrics['total_return'] * 100)} "
            f"| {r.metrics['max_drawdown'] * 100:.2f}% |")
    say(f"\n> 1/N 係 {pct(m1['total_return'] * 100)}（MDD {m1['max_drawdown'] * 100:.2f}%），"
        f"三個風險預算版本全部低過等權重，但回撤細。這是取捨，不是「更好」。")

    text = "\n".join(out)
    print(text)
    Path("reports_2025").mkdir(exist_ok=True)
    Path("reports_2025/readme_numbers.md").write_text(text, encoding="utf-8")
    print(f"\n[OK] 寫入 reports_2025/readme_numbers.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
