"""重新生成 README 裏面所有 2025 回測數字。

用法：
    .venv\\Scripts\\python.exe make_report.py

輸出：螢幕上印一段可以直接貼入 README 的 markdown（表格 + 數字），
      同時寫 reports_2025/readme_numbers.md。
每個數字都由現行 code 即時計算，冇手抄。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import backtest_2025 as b25
import backtest_utils as bt
import data_utils as du
import portfolio_optimizer as po
import risk_profile as rp
import trade_rules as tr
import volatility as vb


def _make_stdout_forgiving() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def git_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=10,
        ).stdout.strip() or "nogit"
    except Exception:  # noqa: BLE001
        return "nogit"


def pct(x) -> str:
    return "N/A" if x is None or (isinstance(x, float) and x != x) else f"{x:+.2f}%"


def bar_weights(res, cap):
    dp = res.daily_portfolio
    cols = [c for c in dp.columns if c.endswith("_weight")]
    if dp.empty or not cols:
        return 0.0, 0, 0, 0.0, 0, 0
    w = dp[cols]
    mx_bar = float(w.max().max())
    over_bar = int((w > cap + 1e-9).any(axis=1).sum())
    eod = w.groupby(dp.index.date).last()
    mx_eod = float(eod.max().max())
    over_day = int((eod > cap + 1e-9).any(axis=1).sum())
    return mx_bar, over_bar, len(dp), mx_eod, over_day, len(eod)


def main() -> int:
    _make_stdout_forgiving()
    parser = argparse.ArgumentParser(description="重新生成 README 內所有 2025 回測數字")
    parser.add_argument("--data-dir", default=str(ROOT / "data"), help="本地 JSON 數據目錄")
    parser.add_argument("--out", default=str(ROOT / "reports_2025" / "readme_numbers.md"), help="輸出 markdown 路徑")
    args = parser.parse_args()

    out: list[str] = []
    say = out.append

    train = du.load_locked_prices(data_dir=args.data_dir).prices
    test_d = du.load_test_prices(data_dir=args.data_dir).prices
    test_h = du.load_test_hourly_prices(data_dir=args.data_dir).prices
    volume = du.load_locked_volume(data_dir=args.data_dir)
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
    hsi = du.load_hsi_prices(data_dir=args.data_dir)
    hsi_ret = float(hsi.iloc[-1] / hsi.iloc[0] - 1.0)
    say(f"| ^HSI 恆生指數 | **{pct(hsi_ret * 100)}** | 價格指數，**唔計股息** |")
    hsi_tr = du.load_hsi_total_prices(data_dir=args.data_dir)
    tr_ret = float(hsi_tr.iloc[-1] / hsi_tr.iloc[0] - 1.0)
    say(f"| 2800.HK 盈富基金（調整價） | **{pct(tr_ret * 100)}** | 總回報代理，**含股息再投資** |")
    n = len(test_h.columns)
    eq = pd.Series([1.0 / n] * n, index=test_h.columns)
    r_1n = bt.run_fixed_weight_rebalance_backtest(test_h, eq, 1_000_000.0, 0.0, "D",
                                                  max_weight=None)
    m1 = r_1n.metrics
    say(f"| 等權重 1/N（固定權重再平衡） | **{pct(m1['total_return'] * 100)}** "
        f"| 唔用訊號，每隻 {100.0 / n:.1f}%，MDD {m1['max_drawdown'] * 100:.2f}% |")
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

    # ---------- ML 樣本外（即時由現行 code 計算，唔依賴外部 CSV）----------
    say("\n### ML 樣本外（2025）\n")
    ml_oos = b25.ml_out_of_sample(train, test_d)
    if not ml_oos.empty:
        say(f"- 平均 RMSE（5 日）：**{ml_oos['測試集 RMSE (5 日)'].mean():.4f}**")
        say(f"- 平均 R²（2025）：**{ml_oos['測試集 R²'].mean():+.4f}**")
        tr_min, tr_max = int(ml_oos["訓練樣本"].min()), int(ml_oos["訓練樣本"].max())
        te_min, te_max = int(ml_oos["測試樣本 (2025)"].min()), int(ml_oos["測試樣本 (2025)"].max())
        tr_txt = f"{tr_min}" if tr_min == tr_max else f"{tr_min}–{tr_max}"
        te_txt = f"{te_min}" if te_min == te_max else f"{te_min}–{te_max}"
        say(f"- 訓練樣本 {tr_txt} 日、測試樣本 {te_txt} 日（逐隻 {len(ml_oos)} 隻）")
        say(f"- R² 為正只有 {int((ml_oos['測試集 R²'] > 0).sum())} / {len(ml_oos)} 隻")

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
    say("\n### 把 HAR 波動接回組合（2025 實測，固定權重）\n")
    cov_fc = vb.covariance_from_vol(cov, fc.forecast)
    say("| 等級 | 歷史 Σ（實測波動） | HAR Σ（實測波動） | 預測組合波動（歷史 → HAR） |")
    say("| --- | --- | --- | --- |")
    for key in ("conservative", "balanced", "aggressive"):
        p = rp.profile_from_key(key)
        wb_w = rows[key]["w"]
        rb = rows[key]["fixed"]
        wa = po.optimize_portfolio(mu, cov_fc, objective=p.objective,
                                   max_weight=p.max_weight, risk_free=du.RISK_FREE_RATE)
        ra = bt.run_fixed_weight_rebalance_backtest(
            test_h, wa.weights, 1_000_000.0, 0.0, "D", max_weight=p.max_weight)
        say(f"| {p.name.split('（')[0]} "
            f"| {pct(rb.metrics['total_return'] * 100)}（MDD {rb.metrics['max_drawdown'] * 100:.2f}%，波動 {rb.metrics['annualized_volatility']:.2%}） "
            f"| {pct(ra.metrics['total_return'] * 100)}（MDD {ra.metrics['max_drawdown'] * 100:.2f}%，波動 {ra.metrics['annualized_volatility']:.2%}） "
            f"| {vb.portfolio_forecast_vol(wb_w, cov):.2%} → "
            f"{vb.portfolio_forecast_vol(wa.weights, cov_fc):.2%} |")

    # ---------- 風險預算 inverse-vol ----------
    say("\n### 風險預算（inverse-vol，固定權重）對照\n")
    say("| 上限 | 回報 | MDD |")
    say("| --- | --- | --- |")
    iv_results = []
    for p in rp.RISK_PROFILES.values():
        cap = p.max_weight
        iv = vb.inverse_vol_weights(fc.forecast, cap)
        r = bt.run_fixed_weight_rebalance_backtest(test_h, iv, 1_000_000.0, 0.0, "D",
                                                    max_weight=cap)
        iv_results.append((cap, r.metrics["total_return"], r.metrics["max_drawdown"]))
        say(f"| {cap:.0%} | {pct(r.metrics['total_return'] * 100)} "
            f"| {r.metrics['max_drawdown'] * 100:.2f}% |")
    lower_ret = sum(1 for _, ret_v, _ in iv_results if ret_v < m1["total_return"])
    smaller_mdd = sum(1 for _, _, mdd_v in iv_results if mdd_v > m1["max_drawdown"])
    say(f"\n> 1/N 係 {pct(m1['total_return'] * 100)}（MDD {m1['max_drawdown'] * 100:.2f}%）；"
        f"風險預算版本中有 {lower_ret}/{len(iv_results)} 個回報低於 1/N、{smaller_mdd}/{len(iv_results)} 個回撤較細。這是取捨，不是「更好」。")

    text = "\n".join(out)
    print(text)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(f"\n[OK] 寫入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
