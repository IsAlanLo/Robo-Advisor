"""2025 年樣本外驗證 (walk-forward / out-of-sample backtest)。

問題：用同一段數據訓練又用同一段數據回測，結果會樂觀偏誤 (look-ahead /
in-sample bias)。正確做法係時間切分：

  訓練期 (TRAIN)：2020-01-01 → 2024-12-31
    - 用嚟估計 mu / Sigma、做 Markowitz 優化、訓練 RandomForest。
  測試期 (TEST)：2025-01-01 → 2025-12-31
    - 完全唔參與訓練。只用嚟量度訓練好咗的組合 / 模型喺未見過的年份表現如何。
    - 如果 2025 年表現合理 (流程跑得通、數字有限、唔係離譜)，先至可以話
      呢個方法「work」；如果 2025 年蝕錢，唔代表程式錯，代表模型喺 2025 年
      唔 work——報告要誠實寫出嚟，唔可以只揀好睇的年份。

**絕對唔可以用 2025 年數據訓練。** 本腳本用程式結構保證呢一點：
  - mu / Sigma / 權重 / ML 模型全部只用 train_prices 計出嚟；
  - test_prices 只會傳入「評估」函數 (固定權重累計曲線、ML 測試集 RMSE、
    以及滾動回測入面「t 及之前」的歷史——滾動回測每一次再平衡都只用
    <= t 的價格，t 之後的 2025 年數據永遠唔會用嚟決定 t 日的權重)；
  - 兩個 JSON 檔分開儲存，檔名已經寫明邊個係 train、邊個係 test。

用法：
    python backtest_2025.py            # 本地鎖定 JSON 真實數據（由 download_data.py 生成）
    python backtest_2025.py --mock     # 離線模擬數據 (seed=42)，同樣按日期切分
    python backtest_2025.py --out reports_2025

輸出 (預設 reports_2025/)：
    train_prices_2020_2024.json / test_prices_2025.json  (同時存喺 data/)
    walkforward_2025_summary.json   全部數字摘要
    fixed_weights_2025.csv          固定權重 (train 計出) 喺 2025 年的表現
    ml_oos_2025.csv                 ML 喺 2025 年的樣本外 RMSE / R2 (逐隻股票)
    daily_portfolio_2025.csv        滾動再平衡回測 2025 年段的每日市值
    trade_records_2025.csv          滾動回測 2025 年段的交易 (只計 2025 年內的交易)

全部檢查通過時 exit code = 0，否則 = 1。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import backtest_utils as bt
import data_utils as du
import ml_enhance as ml
import portfolio_optimizer as po
import risk_profile as rp

TRAIN_START = du.TRAIN_START
TRAIN_END = du.TRAIN_END
TEST_START = du.TEST_START
TEST_END = du.TEST_END


def _make_stdout_forgiving() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def fixed_weight_2025(weights: pd.Series, test_prices: pd.DataFrame, initial: float) -> dict:
    """固定權重 (train 計出) 套落 2025 年價格，計累計表現。只用 test 價格做評估。"""
    test_returns = du.daily_returns(test_prices)
    if test_returns.empty:
        return {
            "final_value": float(initial),
            "total_return": 0.0,
            "annualized_return": float("nan"),
            "annualized_volatility": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": 0.0,
        }
    w = weights.reindex(test_returns.columns).fillna(0.0).to_numpy(dtype=float)
    daily_ret = test_returns.to_numpy(dtype=float) @ w
    nav_after = pd.Series(initial * np.cumprod(1.0 + daily_ret), index=test_returns.index)
    anchor = pd.Series([float(initial)], index=[test_prices.index[0]])
    nav = pd.concat([anchor, nav_after])
    final_val = float(nav_after.iloc[-1])
    total_ret = float(final_val / initial - 1.0)
    years = max(len(test_returns) / du.TRADING_DAYS, 1e-9)
    ann_ret = float((final_val / initial) ** (1.0 / years) - 1.0) if initial > 0 and final_val > 0 else float("nan")
    vol = float(np.std(daily_ret, ddof=1) * np.sqrt(du.TRADING_DAYS)) if len(daily_ret) > 1 else float("nan")
    sharpe = float((np.mean(daily_ret) * du.TRADING_DAYS - du.RISK_FREE_RATE) / vol) if vol and vol > 0 else float("nan")
    return {
        "final_value": final_val,
        "total_return": total_ret,
        "annualized_return": ann_ret,
        "annualized_volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": float(po.max_drawdown(nav)),
    }


def ml_out_of_sample(train_prices: pd.DataFrame, test_prices: pd.DataFrame) -> pd.DataFrame:
    """ML 樣本外測試：模型只喺 train 訓練，喺 test 上量 RMSE / R2。
    特徵同 target 的建立方法同 ml_enhance.build_feature_frame 完全一樣，
    test 的特徵只用 test 價格 (頭 20 日會因 rolling 而缺失，屬正常)。"""
    cols = ["名稱", "測試集 RMSE (5 日)", "測試集 R²", "訓練樣本", "測試樣本 (2025)", "狀態"]
    rows = []
    for ticker in train_prices.columns:
        if ticker not in test_prices.columns:
            continue
        train_frame = ml.build_feature_frame(train_prices[ticker].dropna(), horizon=ml.HORIZON)
        test_frame = ml.build_feature_frame(test_prices[ticker].dropna(), horizon=ml.HORIZON)
        train_usable = train_frame.dropna(subset=ml.FEATURE_COLUMNS + ["target"])
        test_usable = test_frame.dropna(subset=ml.FEATURE_COLUMNS + ["target"])
        if len(train_usable) < ml.MIN_ROWS or len(test_usable) < 5:
            rows.append({"股票代碼": ticker, "名稱": du.ASSET_UNIVERSE.get(ticker, ""),
                         "測試集 RMSE (5 日)": float("nan"),
                         "測試集 R²": float("nan"), "訓練樣本": len(train_usable),
                         "測試樣本 (2025)": len(test_usable), "狀態": "樣本不足"})
            continue
        model = RandomForestRegressor(
            n_estimators=ml.N_ESTIMATORS, max_depth=ml.MAX_DEPTH, random_state=ml.RANDOM_STATE
        )
        model.fit(train_usable[ml.FEATURE_COLUMNS].to_numpy(float),
                  train_usable["target"].to_numpy(float))
        pred = model.predict(test_usable[ml.FEATURE_COLUMNS].to_numpy(float))
        actual = test_usable["target"].to_numpy(float)
        rmse = float(np.sqrt(mean_squared_error(actual, pred)))
        try:
            r2 = float(r2_score(actual, pred))
        except Exception:  # noqa: BLE001
            r2 = float("nan")
        rows.append({"股票代碼": ticker, "名稱": du.ASSET_UNIVERSE.get(ticker, ""),
                     "測試集 RMSE (5 日)": rmse, "測試集 R²": r2,
                     "訓練樣本": len(train_usable), "測試樣本 (2025)": len(test_usable),
                     "狀態": "ok"})
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="股票代碼"))
    return pd.DataFrame(rows).set_index("股票代碼")


def _json_clean(obj):
    """將 NaN / Inf 轉成 None，確保輸出符合標準 JSON（allow_nan=False）。"""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_clean(v) for v in obj]
    return obj


def main() -> int:
    _make_stdout_forgiving()
    parser = argparse.ArgumentParser(description="2025 年樣本外驗證 (train 2020-2024, test 2025)")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--out", default="reports_2025")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--initial-capital", type=float, default=1_000_000.0)  # 2026-11-11 使用者鎖定
    parser.add_argument("--fee-rate", type=float, default=0.0)  # V2: 使用者要求，唔計手續費
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    import contextlib
    import tempfile

    ctx_mgr = (
        tempfile.TemporaryDirectory(prefix="fintech_mock_data_")
        if args.mock
        else contextlib.nullcontext(args.data_dir)
    )
    with ctx_mgr as active_data_dir:
        data_dir = Path(active_data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        if args.mock:
            print(f"--mock：用臨時數據目錄 {data_dir}（跑完自動清理，唔會掂真實 data/ 檔案）")
        checks: list[bool] = []

        # --- 1) 載入本地 JSON (train / test 分開) ---
        print("=" * 78)
        print("1) 載入 yfinance 本地 JSON 數據 (train / test 分開)")
        print("=" * 78)
        train_path = data_dir / "train_prices_2020_2024.json"
        test_path = data_dir / "test_prices_2025.json"
        train_data = du.load_locked_prices(force_mock=args.mock, data_dir=str(data_dir))
        test_data = du.load_test_prices(force_mock=args.mock, data_dir=str(data_dir))
        train_prices, test_prices = train_data.prices, test_data.prices
        if args.mock:
            train_path.write_text(du.prices_to_json(train_prices, source="mock"), encoding="utf-8")
            test_path.write_text(du.prices_to_json(test_prices, source="mock"), encoding="utf-8")
        print(f"Train: {train_data.source} {train_prices.shape} {train_data.start} → {train_data.end} → {train_path}")
        print(f"Test : {test_data.source} {test_prices.shape} {test_data.start} → {test_data.end} → {test_path}")
        checks.append(_check("Train / test 日期無重疊", bool(train_prices.index.max() < test_prices.index.min()),
                             f"{train_prices.index.max().date()} < {test_prices.index.min().date()}"))
        checks.append(_check("Train / test 資產池一致", list(train_prices.columns) == list(test_prices.columns)))
        reloaded_train = du.load_prices_json(train_path)
        reloaded_test = du.load_prices_json(test_path)
        roundtrip_ok = (
            reloaded_train.shape == train_prices.shape
            and reloaded_test.shape == test_prices.shape
            and bool(np.allclose(reloaded_train.to_numpy(float), train_prices.to_numpy(float)))
            and bool(np.allclose(reloaded_test.to_numpy(float), test_prices.to_numpy(float)))
        )
        checks.append(_check("JSON 檔可以讀返出嚟而且同載入結果一致", roundtrip_ok))
        train_prices = reloaded_train
        test_prices = reloaded_test

        # --- 2) 訓練：只用 train ---
        print("\n" + "=" * 78)
        print("2) 訓練 (只用 2020-2024，絕對唔用 2025)")
        print("=" * 78)
        train_returns = du.daily_returns(train_prices)
        mu_train = du.annualized_mean_returns(train_returns)
        cov_train = du.annualized_covariance(train_returns)
        ml_train = ml.predict_annual_returns(train_prices, history_returns=mu_train)
        print(f"歷史 mu (train)：{mu_train.round(4).to_dict()}")
        print(f"ML 年化預測 (train 訓練，截尾 ±60%)：{ml_train.annual_returns.round(4).to_dict()}")
        checks.append(_check("ML 年化預測已截尾到 ±60%",
                             bool(ml_train.annual_returns.between(-0.60, 0.60).all())))
        checks.append(_check("ML 年化預測全部為有限值",
                             bool(np.isfinite(ml_train.annual_returns.to_numpy(dtype=float)).all())))

        # --- 3) 固定權重：train 權重 → 2025 評估 ---
        print("\n" + "=" * 78)
        print("3) 固定權重樣本外測試：train 計出的權重，套落 2025 年")
        print("=" * 78)
        fixed_rows = []
        for profile in rp.RISK_PROFILES.values():
            for label, mu in (("歷史收益版", mu_train), ("ML 收益版", ml_train.annual_returns)):
                result = po.optimize_portfolio(mu, cov_train, objective=profile.objective,
                                               max_weight=profile.max_weight)
                perf = fixed_weight_2025(result.weights, test_prices, args.initial_capital)
                fixed_rows.append({"風險等級": profile.name, "收益輸入": label,
                                   "期末市值": perf["final_value"], "累計收益": perf["total_return"],
                                   "年化收益": perf["annualized_return"],
                                   "年化波動": perf["annualized_volatility"],
                                   "Sharpe": perf["sharpe"], "最大回撤": perf["max_drawdown"],
                                   "持有檔數": int((result.weights > 1e-4).sum())})
        n = len(test_prices.columns)
        equal_weights = pd.Series(np.full(n, 1.0 / n), index=test_prices.columns)
        eq = fixed_weight_2025(equal_weights, test_prices, args.initial_capital)
        fixed_rows.append({"風險等級": "基準", "收益輸入": "等權重 1/N",
                           "期末市值": eq["final_value"], "累計收益": eq["total_return"],
                           "年化收益": eq["annualized_return"], "年化波動": eq["annualized_volatility"],
                           "Sharpe": eq["sharpe"], "最大回撤": eq["max_drawdown"], "持有檔數": n})
        fixed_df = pd.DataFrame(fixed_rows)
        print(fixed_df.round(4).to_string(index=False))
        checks.append(_check("固定權重 2025 年期末市值全部有限",
                             bool(np.isfinite(fixed_df["期末市值"]).all())))
        checks.append(_check("固定權重 2025 年最大回撤介於 (-1, 0]",
                             bool(((fixed_df["最大回撤"] > -1.0) & (fixed_df["最大回撤"] <= 0.0)).all())))
        fixed_df.to_csv(out_dir / "fixed_weights_2025.csv", index=False, encoding="utf-8-sig")

        # --- 4) ML 樣本外測試：train 訓練 → 2025 評估 ---
        print("\n" + "=" * 78)
        print("4) ML 樣本外測試：train 訓練，2025 評估 RMSE / R2")
        print("=" * 78)
        ml_oos = ml_out_of_sample(train_prices, test_prices)
        print(ml_oos.round(4).to_string())
        print(f"平均 RMSE (2025)：{ml_oos['測試集 RMSE (5 日)'].mean():.4f} | "
              f"平均 R² (2025)：{ml_oos['測試集 R²'].mean():.4f}")
        print("（R² 接近 0 或為負是正常結果：日線特徵對 5 日收益幾乎沒有解釋力，"
              "報告要誠實寫出嚟。）")
        rmse_valid = ml_oos["測試集 RMSE (5 日)"].dropna()
        checks.append(_check("ML 樣本外 RMSE 有有效值且全部有限",
                             len(rmse_valid) > 0 and bool(np.isfinite(rmse_valid).all())))
        ml_oos.to_csv(out_dir / "ml_oos_2025.csv", encoding="utf-8-sig")

        # --- 5) 滾動再平衡：train+test 合併，但只報告 2025 年段 ---
        print("\n" + "=" * 78)
        print("5) 滾動再平衡 (walk-forward)：每次再平衡只用 <= t 的價格")
        print("   報告只計 2025 年段，起始值 = 2024-12-31 總值")
        print("=" * 78)
        combined = pd.concat([train_prices, test_prices]).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        rolling_rows = []
        for profile in rp.RISK_PROFILES.values():
            config = bt.BacktestConfig(initial_capital=args.initial_capital,
                                       rebalance_freq="D", fee_rate=args.fee_rate)
            result = bt.run_rebalance_backtest(combined, profile, config)
            daily = result.daily_portfolio
            anchor_row = daily.loc[daily.index <= train_prices.index.max(), "total_value"]
            start_date = anchor_row.index[-1]
            start_value = float(anchor_row.iloc[-1])
            seg = daily[daily.index >= test_prices.index.min()]
            final_value = float(seg["total_value"].iloc[-1])
            seg_anchored = pd.concat([pd.Series([start_value], index=[start_date]), seg["total_value"]])
            seg_ret = seg_anchored.pct_change().dropna()
            vol = float(seg_ret.std(ddof=1) * np.sqrt(du.TRADING_DAYS)) if len(seg_ret) > 1 else float("nan")
            sharpe = float((seg_ret.mean() * du.TRADING_DAYS - du.RISK_FREE_RATE) / vol) if vol and vol > 0 else float("nan")
            trades_2025 = result.trade_records[pd.to_datetime(result.trade_records["date"]) >= test_prices.index.min()] \
                if not result.trade_records.empty else result.trade_records
            rolling_rows.append({"風險等級": profile.name, "2025 起始市值": start_value,
                                 "2025 期末市值": final_value,
                                 "2025 累計收益": final_value / start_value - 1.0 if start_value else float("nan"),
                                 "2025 年化波動": vol, "2025 Sharpe": sharpe,
                                 "2025 最大回撤": float(po.max_drawdown(seg_anchored)),
                                 "2025 交易次數": int(len(trades_2025)),
                                 "2025 手續費": float(trades_2025["fee"].sum()) if not trades_2025.empty else 0.0})
            if profile.key == "balanced":
                seg.to_csv(out_dir / "daily_portfolio_2025.csv", index_label="date", encoding="utf-8-sig")
                trades_2025.to_csv(out_dir / "trade_records_2025.csv", index=False, encoding="utf-8-sig")
        rolling_df = pd.DataFrame(rolling_rows)
        print(rolling_df.round(4).to_string(index=False))
        checks.append(_check("滾動回測 2025 年期末市值全部有限",
                             bool(np.isfinite(rolling_df["2025 期末市值"]).all())))

        # --- 摘要 JSON ---
        summary = _json_clean({
            "train": {"start": TRAIN_START, "end": TRAIN_END, "days": int(len(train_prices)),
                      "source": train_data.source, "file": str(train_path)},
            "test": {"start": TEST_START, "end": TEST_END, "days": int(len(test_prices)),
                     "source": test_data.source, "file": str(test_path)},
            "initial_capital": args.initial_capital,
            "note": "2025 data was NEVER used for training (mu / Sigma / weights / ML). "
                    "2025 was used only for evaluation.",
            "fixed_weights_2025": fixed_df.round(6).to_dict(orient="records"),
            "ml_oos_2025_mean_rmse": float(ml_oos["測試集 RMSE (5 日)"].mean()),
            "ml_oos_2025_mean_r2": float(ml_oos["測試集 R²"].mean()),
            "rolling_2025": rolling_df.round(6).to_dict(orient="records"),
        })
        (out_dir / "walkforward_2025_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"\n摘要已儲存：{(out_dir / 'walkforward_2025_summary.json').resolve()}")
        print(f"JSON 數據：{train_path.resolve()} / {test_path.resolve()}")

        passed = all(checks)
        print("\n" + ("[OK] 2025 樣本外驗證流程通過" if passed else "[NG] 有檢查未通過"))
        print(f"    通過 {sum(checks)} / {len(checks)} 項")
        print("提醒：通過只代表流程無漏洩、數字有限；2025 年賺定蝕要睇上面張表，"
              "蝕錢唔等於程式錯。")
        return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
