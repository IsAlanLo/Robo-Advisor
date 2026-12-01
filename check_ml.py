"""階段 3 驗收腳本：不開 Streamlit，直接驗證 ML 特徵工程、時間切分與預測流程。

用法（PowerShell / cmd 皆可）：
    python check_ml.py            # 用本地鎖定 JSON 真實數據
    python check_ml.py --mock     # 強制模擬數據（離線可用）
    python check_ml.py --out reports

全部檢查通過時 exit code = 0，否則 = 1。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

import data_utils as du
import ml_enhance as ml
import portfolio_charts as pcharts
import portfolio_optimizer as po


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

    parser = argparse.ArgumentParser(description="階段 3 ML 增強自檢")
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

    returns = du.daily_returns(prices)
    history_annual = du.annualized_mean_returns(returns)
    cov_matrix = du.annualized_covariance(returns)
    print(f"數據來源: {data.source} | 資產 {prices.shape[1]} 隻 | 樣本 {len(prices)} 個交易日")

    checks: list[bool] = []

    # ------------------------------------------------------------------
    # 1) 特徵工程：無未來函數
    # ------------------------------------------------------------------
    print("\n--- 特徵工程 ---")
    ticker = prices.columns[-1]
    series = prices[ticker].dropna()
    frame = ml.build_feature_frame(series, horizon=5)

    print(f"驗證標的: {ticker} | 特徵矩陣 {frame.shape}")
    checks.append(_check("特徵欄位齊全（9 個）", len(ml.FEATURE_COLUMNS) == 9, f"{ml.FEATURE_COLUMNS}"))
    checks.append(_check("特徵全部存在於矩陣", set(ml.FEATURE_COLUMNS).issubset(frame.columns)))

    manual_lag1 = series.pct_change().shift(1)
    checks.append(
        _check(
            "ret_lag_1 = 昨日收益（shift(1)）",
            bool(np.allclose(frame["ret_lag_1"].dropna(), manual_lag1.dropna())),
        )
    )
    manual_lag20 = series.pct_change().shift(20)
    checks.append(
        _check(
            "ret_lag_20 = 20 日前收益（shift(20)）",
            bool(np.allclose(frame["ret_lag_20"].dropna(), manual_lag20.dropna())),
        )
    )
    manual_target = series.shift(-5) / series - 1.0
    checks.append(
        _check(
            "target = 未來 5 日收益（shift(-5)）",
            bool(np.allclose(frame["target"].dropna(), manual_target.dropna())),
        )
    )
    checks.append(_check("target 最後 5 行為 NaN（無未來數據）", bool(frame["target"].tail(5).isna().all())))
    checks.append(
        _check("最新一行特徵完整（可用來預測）", bool(frame[ml.FEATURE_COLUMNS].iloc[-1].notna().all()))
    )
    rsi_values = frame["rsi_14"].dropna()
    checks.append(
        _check(
            "RSI14 落在 0–100",
            bool(rsi_values.between(0.0, 100.0).all()),
            f"{rsi_values.min():.1f}–{rsi_values.max():.1f}",
        )
    )
    checks.append(
        _check("20 日滾動波動為正", bool((frame["vol_20"].dropna() > 0).all()))
    )
    ma_ratio = frame["ma5_ma20_ratio"].dropna()
    checks.append(
        _check("MA5/MA20 比率在合理區間（0.5–2.0）", bool(ma_ratio.between(0.5, 2.0).all()),
               f"{ma_ratio.min():.3f}–{ma_ratio.max():.3f}")
    )
    # 未來函數檢查：特徵只能用 t 及之前的價格 → 把最後 5 天價格刪掉，前面的特徵不應改變
    truncated = ml.build_feature_frame(series.iloc[:-5], horizon=5)
    common = frame.index.intersection(truncated.index)
    same_features = np.allclose(
        frame.loc[common, ml.FEATURE_COLUMNS].dropna().to_numpy(),
        truncated.loc[common, ml.FEATURE_COLUMNS].dropna().to_numpy(),
    )
    checks.append(_check("刪掉未來 5 日價格後，歷史特徵完全不受影響（無未來函數）", bool(same_features)))

    # ------------------------------------------------------------------
    # 2) 時間切分（含 horizon 隔離帶）+ 模型參數
    # ------------------------------------------------------------------
    print("\n--- 訓練/測試切分與模型參數 ---")
    usable = frame.dropna(subset=ml.FEATURE_COLUMNS + ["target"])
    split = int(len(usable) * ml.TRAIN_RATIO)
    train = usable.iloc[:max(0, split - ml.HORIZON)]
    test = usable.iloc[split:]
    checks.append(_check("切分點位於 80% / 20% 且訓練集扣走 horizon 隔離帶",
                         abs(split / len(usable) - 0.8) < 0.01 and len(train) == split - ml.HORIZON,
                         f"{len(train)} / {len(test)} (purge={ml.HORIZON})"))
    checks.append(
        _check(
            "按時間順序切分且無 5 日 target 重疊（purge gap >= horizon）",
            bool(train.index.max() < test.index.min())
            and (usable.index.get_loc(test.index.min()) - usable.index.get_loc(train.index.max())) > ml.HORIZON,
            f"{train.index.max().date()} < {test.index.min().date()}",
        )
    )
    checks.append(
        _check("訓練集與測試集索引無重疊", len(train.index.intersection(test.index)) == 0)
    )

    default_model = RandomForestRegressor(
        n_estimators=ml.N_ESTIMATORS, max_depth=ml.MAX_DEPTH, random_state=ml.RANDOM_STATE
    )
    params = default_model.get_params()
    checks.append(_check("n_estimators = 120", params["n_estimators"] == 120, str(params["n_estimators"])))
    checks.append(_check("max_depth = 3", params["max_depth"] == 3, str(params["max_depth"])))
    checks.append(_check("random_state = 42", params["random_state"] == 42, str(params["random_state"])))
    checks.append(_check("bootstrap/splitter 未改動（無 shuffle 餘地）", params["bootstrap"] is True))

    # ------------------------------------------------------------------
    # 3) 手動重現一次訓練，核對模組輸出的 RMSE 與預測
    # ------------------------------------------------------------------
    print("\n--- 獨立重現單隻股票的訓練與預測 ---")
    model = RandomForestRegressor(n_estimators=120, max_depth=3, random_state=42)
    model.fit(train[ml.FEATURE_COLUMNS].to_numpy(float), train["target"].to_numpy(float))
    manual_pred = model.predict(test[ml.FEATURE_COLUMNS].to_numpy(float))
    manual_rmse = float(np.sqrt(mean_squared_error(test["target"].to_numpy(float), manual_pred)))
    manual_5d_raw = float(model.predict(frame[ml.FEATURE_COLUMNS].dropna().iloc[[-1]].to_numpy(float))[0])
    manual_5d = ml.clip_pred_5d(manual_5d_raw)  # ml_enhance 對 5 日預測截尾到 ±1.2%
    manual_annual = manual_5d * ml.ANNUALISE_FACTOR

    predictions = ml.predict_annual_returns(prices, history_returns=history_annual)
    detail = predictions.detail
    module_rmse = float(detail.loc[ticker, "測試集 RMSE (5 日)"])
    module_5d = float(detail.loc[ticker, "ML 5 日預測"])
    module_annual = float(detail.loc[ticker, "ML 年化預測"])

    checks.append(_check("模組 RMSE 與手動重現一致", abs(module_rmse - manual_rmse) < 1e-10,
                         f"{module_rmse:.6f} vs {manual_rmse:.6f}"))
    checks.append(_check("模組 5 日預測與手動重現一致", abs(module_5d - manual_5d) < 1e-10,
                         f"{module_5d:.6f} vs {manual_5d:.6f}"))
    module_5d_raw = float(detail.loc[ticker, "ML 5 日預測（原始）"])
    checks.append(_check("原始 5 日預測與手動重現一致", abs(module_5d_raw - manual_5d_raw) < 1e-10,
                         f"{module_5d_raw:.6f} vs {manual_5d_raw:.6f}"))
    checks.append(_check("年化 = 已截尾 5 日預測 × 250/5（×50）", abs(module_annual - module_5d * 50.0) < 1e-10,
                         f"{module_annual:.4f} vs {module_5d * 50.0:.4f}"))
    checks.append(_check("ANNUALISE_FACTOR = 50", ml.ANNUALISE_FACTOR == 50.0, str(ml.ANNUALISE_FACTOR)))
    checks.append(_check("年化預測已截尾到 ±60%", bool((detail["ML 年化預測"].dropna().between(-0.60, 0.60)).all()),
                         f"min={detail['ML 年化預測'].min():.2%} max={detail['ML 年化預測'].max():.2%}"))
    checks.append(_check("RMSE 為正的有限值", np.isfinite(module_rmse) and module_rmse > 0,
                         f"{module_rmse:.6f}"))

    # ------------------------------------------------------------------
    # 4) 全部股票 + 可復現性
    # ------------------------------------------------------------------
    print("\n--- 全部股票的預測結果（5 日收益尺度）---")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(detail.round(4).to_string())

    checks.append(_check("每隻股票都有預測值", detail["ML 年化預測"].notna().all(),
                         f"{int(detail['ML 年化預測'].notna().sum())}/{len(detail)}"))
    checks.append(_check("年化預測與 5 日預測的 50 倍關係成立",
                         bool(np.allclose(detail["ML 年化預測"].dropna() / detail["ML 5 日預測"].dropna(), 50.0))))
    checks.append(_check("ML 收益索引與資產池一致",
                         list(predictions.annual_returns.index) == list(prices.columns)))
    checks.append(_check("平均 RMSE 已計算", np.isfinite(predictions.mean_rmse),
                         f"{predictions.mean_rmse:.4f}"))
    print(f"平均測試集 RMSE: {predictions.mean_rmse:.4f} | 平均 R²: {predictions.mean_r2:.4f}")
    print("（R² 接近 0 或為負是正常結果：日線特徵對 5 日收益幾乎沒有解釋力）")

    repeat = ml.predict_annual_returns(prices, history_returns=history_annual)
    checks.append(_check("固定 random_state 下結果可復現",
                         bool(np.allclose(predictions.annual_returns.to_numpy(float),
                                          repeat.annual_returns.to_numpy(float)))))

    # ------------------------------------------------------------------
    # 5) fallback：樣本不足
    # ------------------------------------------------------------------
    print("\n--- Fallback（樣本不足）---")
    short = prices.iloc[-100:]
    short_pred = ml.predict_annual_returns(short)
    checks.append(_check("短樣本觸發 fallback", len(short_pred.fallback) == len(short.columns),
                         f"{len(short_pred.fallback)}/{len(short.columns)}"))
    short_history = du.annualized_mean_returns(du.daily_returns(short))
    fallback_matches_history = np.allclose(
        short_pred.annual_returns.reindex(short_history.index).to_numpy(float),
        short_history.to_numpy(float),
        equal_nan=True,
    )
    checks.append(_check("fallback 值 = 該股票的歷史年化平均收益", bool(fallback_matches_history)))
    checks.append(_check("fallback 狀態有寫入 detail", short_pred.detail["狀態"].str.startswith("fallback").all()))

    # ------------------------------------------------------------------
    # 6) ML 收益餵給 Markowitz
    # ------------------------------------------------------------------
    print("\n--- ML 收益作為 Markowitz 輸入 ---")
    for objective, cap in (("min_variance", 0.20), ("max_sharpe", 0.30), ("max_return", 0.45)):
        result = po.optimize_portfolio(predictions.annual_returns, cov_matrix, objective, cap)
        valid = po.validate_weights(result.weights_array, cap)
        checks.append(
            _check(
                f"ML 版 {objective} 三項約束成立",
                bool(valid["all_ok"]),
                f"sum={valid['sum']:.6f}, max={valid['max_weight_observed']:.4f}",
            )
        )

    comparison = ml.portfolio_comparison(history_annual, predictions.annual_returns, cov_matrix, "max_sharpe", 0.30)
    print("\n歷史收益版 vs ML 收益版：")
    print(comparison.round(4).to_string(index=False))
    checks.append(_check("對比表含兩種收益輸入", len(comparison) == 2))
    checks.append(
        _check(
            "兩版權重不同（ML 確實改變了最優解）",
            not np.allclose(
                po.optimize_portfolio(history_annual, cov_matrix, "max_sharpe", 0.30).weights.to_numpy(float),
                po.optimize_portfolio(predictions.annual_returns, cov_matrix, "max_sharpe", 0.30).weights.to_numpy(float),
            ),
        )
    )

    weights_diff = ml.weights_comparison(history_annual, predictions.annual_returns, cov_matrix, "max_sharpe", 0.30)
    checks.append(_check("權重對照表欄位齊全",
                         {"歷史收益版權重", "ML 收益版權重", "差異（百分點）"}.issubset(weights_diff.columns)))

    compare_table = ml.compare_with_history(predictions.annual_returns, history_annual)
    checks.append(_check("收益對比表欄位齊全",
                         {"歷史年化收益", "ML 年化預測", "差異（ML − 歷史）"}.issubset(compare_table.columns)))

    importance = ml.feature_importance_table(predictions)
    checks.append(_check("特徵重要性表有 9 個特徵", len(importance) == 9, f"{len(importance)}"))
    checks.append(_check("特徵重要性合計 ≈ 1",
                         abs(float(importance["平均特徵重要性"].sum()) - 1.0) < 1e-6,
                         f"{importance['平均特徵重要性'].sum():.6f}"))

    # ------------------------------------------------------------------
    # 輸出
    # ------------------------------------------------------------------
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = pcharts.ml_vs_history_chart(history_annual, predictions.annual_returns)
    path = out_dir / "21_ml_vs_history.png"
    fig.savefig(path, bbox_inches="tight")
    pcharts.plt.close(fig)
    print(f"\n圖表已儲存    : {path.resolve()}")

    csv_path = out_dir / "stage3_ml_predictions.csv"
    compare_table.to_csv(csv_path, encoding="utf-8-sig")
    print(f"預測已儲存    : {csv_path.resolve()}")

    passed = all(checks)
    print("\n" + ("[OK] 全部檢查通過（階段 3 驗收成功）" if passed else "[NG] 有檢查未通過，請看上面 FAIL 項目"))
    print(f"    通過 {sum(checks)} / {len(checks)} 項")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
