"""階段 2 驗收腳本：不開 Streamlit，直接驗證問卷分檔與 Markowitz 優化器。

用法（PowerShell / cmd 皆可）：
    python check_portfolio.py            # 用 yfinance 真實數據
    python check_portfolio.py --mock     # 強制模擬數據（離線可用）
    python check_portfolio.py --out reports

全部檢查通過時 exit code = 0，否則 = 1。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data_utils as du
import portfolio_charts as pcharts
import portfolio_optimizer as po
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


def check_questionnaire_bands(checks: list[bool]) -> None:
    print("\n--- 問卷分檔 ---")
    cases = {5: "conservative", 9: "conservative", 10: "balanced", 14: "balanced", 15: "aggressive", 20: "aggressive"}
    for score, expected in cases.items():
        actual = rp.classify(score).key
        checks.append(
            _check(f"總分 {score:>2} 分 -> {expected}", actual == expected, f"實際 {actual}")
        )

    lowest = rp.total_score({q.key: min(s for _, s in q.options) for q in rp.QUESTIONS})
    highest = rp.total_score({q.key: max(s for _, s in q.options) for q in rp.QUESTIONS})
    checks.append(_check("全選最低分 = 5", lowest == 5, f"{lowest}"))
    checks.append(_check("全選最高分 = 20", highest == 20, f"{highest}"))
    checks.append(_check("問卷題數 >= 5", len(rp.QUESTIONS) >= 5, f"{len(rp.QUESTIONS)} 題"))


def main() -> int:
    _make_stdout_forgiving()

    parser = argparse.ArgumentParser(description="階段 2 Markowitz 優化自檢")
    parser.add_argument("--start", default=du.DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    print("=" * 78)
    print(f"載入數據：start={args.start} end={args.end or 'today'} force_mock={args.mock}")
    print("=" * 78)

    data = du.fetch_market_data(start=args.start, end=args.end, force_mock=args.mock)
    prices = data.prices
    if prices.empty or prices.shape[1] < 2:
        print("數據不足，驗收失敗。")
        return 1

    returns = du.daily_returns(prices)
    mean_returns = du.annualized_mean_returns(returns)
    cov_matrix = du.annualized_covariance(returns)
    print(f"數據來源: {data.source} | 資產 {prices.shape[1]} 隻 | 樣本 {len(prices)} 個交易日")

    checks: list[bool] = []
    check_questionnaire_bands(checks)

    print("\n--- 三個風險等級的優化結果 ---")
    results = {}
    for key, profile in rp.RISK_PROFILES.items():
        result = po.optimize_portfolio(
            mean_returns, cov_matrix, profile.objective, profile.max_weight
        )
        results[key] = result
        v = po.validate_weights(result.weights_array, profile.max_weight)
        perf = result.performance
        mdd = po.portfolio_max_drawdown(returns, result.weights)

        print(f"\n[{profile.name}] objective={profile.objective} cap={profile.max_weight:.0%}")
        print("  權重:", result.weights[result.weights > 1e-4].round(4).to_dict())
        print(
            f"  預期收益 {perf['annual_return']:.4f} | 年化波動 {perf['annual_volatility']:.4f}"
            f" | Sharpe {perf['sharpe']:.3f} | 樣本內 MDD {mdd:.4f}"
        )

        checks.append(_check(f"{profile.name} SLSQP 求解成功", bool(result.success), result.message[:50]))
        checks.append(_check(f"{profile.name} 權重和 = 1", bool(v["sum_to_one"]), f"sum={v['sum']:.10f}"))
        checks.append(_check(f"{profile.name} 不做空（w >= 0）", bool(v["no_short"]), f"min={v['min_weight']:.2e}"))
        checks.append(
            _check(
                f"{profile.name} 單資產不超上限 {profile.max_weight:.0%}",
                bool(v["within_cap"]),
                f"max={v['max_weight_observed']:.4f}",
            )
        )
        checks.append(_check(f"{profile.name} 三個約束全部滿足", bool(v["all_ok"])))
        checks.append(_check(f"{profile.name} 權重索引對齊資產池", list(result.weights.index) == list(mean_returns.index)))

    print("\n--- 目標函數最優性（同一上限 30%）---")
    same_cap = 0.30
    per_objective = {
        objective: po.optimize_portfolio(mean_returns, cov_matrix, objective, same_cap)
        for objective in po.OBJECTIVES
    }
    min_var_vol = per_objective["min_variance"].performance["annual_volatility"]
    other_vols = [
        per_objective[o].performance["annual_volatility"] for o in ("max_sharpe", "max_return")
    ]
    checks.append(
        _check(
            "min_variance 的波動最低",
            all(min_var_vol <= v + 1e-9 for v in other_vols),
            f"min_var={min_var_vol:.4f} vs {[round(v, 4) for v in other_vols]}",
        )
    )
    max_ret = per_objective["max_return"].performance["annual_return"]
    other_rets = [per_objective[o].performance["annual_return"] for o in ("min_variance", "max_sharpe")]
    checks.append(
        _check(
            "max_return 的預期收益最高",
            all(max_ret >= r - 1e-9 for r in other_rets),
            f"max_ret={max_ret:.4f} vs {[round(r, 4) for r in other_rets]}",
        )
    )
    if per_objective["min_variance"].performance["annual_volatility"] > 0:
        sharpe_of_min_var = per_objective["min_variance"].performance["sharpe"]
        sharpe_of_max = per_objective["max_sharpe"].performance["sharpe"]
        checks.append(
            _check(
                "max_sharpe 的 Sharpe 不低於 min_variance 解",
                sharpe_of_max >= sharpe_of_min_var - 1e-6 or not np.isfinite(sharpe_of_min_var),
                f"{sharpe_of_max:.4f} vs {sharpe_of_min_var:.4f}",
            )
        )

    print("\n--- 有效前沿（隨機權重散點）---")
    scatter = po.random_portfolios(mean_returns, cov_matrix, n_samples=4000, max_weight=0.30)
    checks.append(_check("散點數量 = 4000", len(scatter) == 4000, f"{len(scatter)}"))
    checks.append(_check("散點欄位齊全", set(scatter.columns) == {"annual_return", "annual_volatility", "sharpe"}))
    checks.append(_check("散點無 NaN", not scatter.isna().any().any()))
    checks.append(_check("散點波動全部為正", bool((scatter["annual_volatility"] > 0).all())))
    checks.append(
        _check(
            "散點分布合理（波動 5%-120%）",
            bool((scatter["annual_volatility"].between(0.05, 1.20)).all()),
            f"{scatter['annual_volatility'].min():.3f}-{scatter['annual_volatility'].max():.3f}",
        )
    )

    envelope = po.efficient_frontier_envelope(scatter)
    checks.append(_check("有效前沿包絡線有資料點", len(envelope) > 5, f"{len(envelope)} 點"))

    markers = po.frontier_markers(mean_returns, cov_matrix, 0.30, "max_sharpe")
    checks.append(_check("三個標記點齊全", len(markers) == 3, f"{[m['label'] for m in markers]}"))
    best_scatter_sharpe = float(scatter["sharpe"].max())
    marker_sharpes = {m["label"]: m["sharpe"] for m in markers}
    checks.append(
        _check(
            "優化器算出的最佳 Sharpe 不差於隨機散點最佳值",
            marker_sharpes.get("Max Sharpe", float("-inf")) >= best_scatter_sharpe - 1e-6,
            f"optimiser={marker_sharpes.get('Max Sharpe'):.4f} vs random={best_scatter_sharpe:.4f}",
        )
    )
    checks.append(
        _check(
            "最小方差點的波動接近散點下界（容許 25% 差距）",
            markers[0]["annual_volatility"]
            <= scatter["annual_volatility"].min() * 1.25,
            f"min_var={markers[0]['annual_volatility']:.4f} vs scatter_min={scatter['annual_volatility'].min():.4f}",
        )
    )

    print("\n--- 樣本內累計曲線 ---")
    weights = results["balanced"].weights
    nav = po.cumulative_curve(returns, weights)
    checks.append(_check("累計曲線起點 = 100", abs(float(nav.iloc[0]) - 100.0) < 1e-6, f"{float(nav.iloc[0]):.6f}"))
    checks.append(_check("累計曲線無 NaN", not nav.isna().any()))
    checks.append(_check("累計曲線長度 = 樣本日數 + 1（含起點）", len(nav) == len(returns) + 1, f"{len(nav)} vs {len(returns)} + 1"))
    mdd = po.portfolio_max_drawdown(returns, weights)
    checks.append(_check("最大回撤為負值且在 (-1, 0]", -1.0 < mdd <= 0.0, f"{mdd:.4f}"))

    print("\n--- 不可行約束的保險機制 ---")
    small_mu = mean_returns.iloc[:4]
    small_cov = cov_matrix.iloc[:4, :4]
    degraded = po.optimize_portfolio(small_mu, small_cov, "min_variance", 0.20)
    checks.append(_check("4 隻資產 + 20% 上限自動放寬上限", bool(degraded.notes), str(degraded.notes)[:70]))
    checks.append(
        _check(
            "放寬後仍滿足權重和 = 1",
            abs(degraded.weights.sum() - 1.0) < 1e-8,
            f"{degraded.weights.sum():.10f}",
        )
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "11_weights_pie.png": pcharts.weight_pie_chart(
            results["balanced"].weights, title="Recommended weights — Balanced"
        ),
        "12_efficient_frontier.png": pcharts.efficient_frontier_chart(
            scatter, markers, envelope
        ),
        "13_cumulative_curve.png": pcharts.cumulative_curve_chart(
            po.comparison_curve_set(returns, results["balanced"].weights)
        ),
        "14_drawdown.png": pcharts.drawdown_chart(nav),
    }
    for filename, fig in figures.items():
        path = out_dir / filename
        fig.savefig(path, bbox_inches="tight")
        pcharts.plt.close(fig)
        print(f"圖表已儲存    : {path.resolve()}")

    weights_csv = out_dir / "stage2_weights.csv"
    pd.DataFrame({k: r.weights for k, r in results.items()}).to_csv(weights_csv, encoding="utf-8-sig")
    print(f"權重已儲存    : {weights_csv.resolve()}")

    passed = all(checks)
    print("\n" + ("[OK] 全部檢查通過（階段 2 驗收成功）" if passed else "[NG] 有檢查未通過，請看上面 FAIL 項目"))
    print(f"    通過 {sum(checks)} / {len(checks)} 項")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
