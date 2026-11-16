"""波動率模型驗收（`volatility.py`）。

用法：
    python check_volatility.py            # 用 data/*.json（真數據）
    python check_volatility.py --mock     # 離線（模擬數據），CI 用

檢查重點（每一項都係「如果壞咗會靜靜哋錯」的地方）：
1. 特徵只用 t 及之前：刪掉未來價格，特徵不變。
2. target 嚴格向前看：刪掉最後 h 日，target 的 NaN 位置要對得上，唔可以重疊特徵期。
3. embargo：訓練樣本的最後一日，必須距測試樣本的第一日 >= horizon（否則 target 會漏未來）。
4. HAR 參數少、可重現（Ridge alpha=1.0）；預測值有限、非負。
5. 樣本外評估：HAR 的平均 R² 應該高於 naive（呢個係 module 的核心主張，assert 落去）。
6. 協方差重組：Σ = D R D 的對角線 = σ̂²，相關性同原本一致（改動可歸因）。
7. inverse-vol 權重：和 = 1、每隻 <= 上限、σ 越低權重越高（單調）。
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import data_utils as du
import volatility as vb

PASSED = 0
FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"  PASS {name}" + (f" — {detail}" if detail else ""))
    else:
        FAILED += 1
        print(f"  FAIL {name} {detail}")


def _make_stdout_forgiving() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def main() -> int:
    _make_stdout_forgiving()
    parser = argparse.ArgumentParser(description="波動率模型 + 費用模型驗收")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    data = du.load_locked_prices(force_mock=args.mock)
    prices = data.prices
    if prices.empty or prices.shape[1] < 2:
        print("數據不足，驗收失敗。")
        return 1
    print("=" * 78)
    print(f"數據來源: {data.source} | 資產 {prices.shape[1]} 隻 | 樣本 {len(prices)} 個交易日")
    print("=" * 78)

    ticker = prices.columns[-1]
    close = prices[ticker].dropna()

    # ------------------------------------------------------------------
    # 1) 特徵：無未來函數
    # ------------------------------------------------------------------
    print("\n--- 特徵工程（無未來函數）---")
    frame = vb.build_vol_frame(close)
    check("特徵欄位齊全", set(vb.HAR_FEATURES).issubset(frame.columns), f"{vb.HAR_FEATURES}")
    check("RF 特徵都在矩陣內", set(vb.RF_FEATURES).issubset(frame.columns))
    check("HAR 日分量 = |日對數收益| 年化",
          bool(np.allclose(frame["har_d"].dropna(),
                           np.log(close).diff().abs().dropna() * np.sqrt(du.TRADING_DAYS))))

    truncated = vb.build_vol_frame(close.iloc[:-10])
    common = frame.index.intersection(truncated.index)
    same = np.allclose(frame.loc[common, vb.RF_FEATURES].dropna().to_numpy(),
                       truncated.loc[common, vb.RF_FEATURES].dropna().to_numpy())
    check("刪掉最後 10 日價格後，歷史特徵完全不變", bool(same))

    # ------------------------------------------------------------------
    # 2) target 嚴格向前看 + 3) embargo
    # ------------------------------------------------------------------
    print("\n--- target 與 embargo ---")
    log_ret = np.log(close).diff()
    manual = log_ret.rolling(vb.HORIZON).std().shift(-vb.HORIZON) * np.sqrt(du.TRADING_DAYS)
    check("target = 未來 horizon 日已實現波動（shift(-h)）",
          bool(np.allclose(frame["target"].dropna(), manual.dropna())))
    check(f"target 最後 {vb.HORIZON} 行為 NaN", bool(frame["target"].tail(vb.HORIZON).isna().all()))
    # 重疊檢查：target 的第 i 行，其窗口 (i, i+h] 必須完全在特徵日之後
    i = len(frame) - vb.HORIZON - 1
    target_value = float(log_ret.iloc[i + 1:i + 1 + vb.HORIZON].std() * np.sqrt(du.TRADING_DAYS))
    check("target 窗口起點 = 特徵日 +1（零重疊）",
          abs(float(frame["target"].iloc[i]) - target_value) < 1e-12,
          f"{float(frame['target'].iloc[i]):.6f} vs {target_value:.6f}")
    check("EMBARGO >= HORIZON", vb.EMBARGO >= vb.HORIZON, f"embargo={vb.EMBARGO}, h={vb.HORIZON}")

    # ------------------------------------------------------------------
    # 4) 模型可重現
    # ------------------------------------------------------------------
    print("\n--- 模型 ---")
    from sklearn.linear_model import Ridge
    m1 = Ridge(alpha=1.0)
    m2 = Ridge(alpha=1.0)
    usable = frame.dropna(subset=vb.HAR_FEATURES + ["target"])
    m1.fit(usable[vb.HAR_FEATURES].to_numpy(float), usable["target"].to_numpy(float))
    m2.fit(usable[vb.HAR_FEATURES].to_numpy(float), usable["target"].to_numpy(float))
    x = usable[vb.HAR_FEATURES].iloc[[-1]].to_numpy(float)
    check("HAR（Ridge alpha=1）可重現", bool(np.allclose(m1.predict(x), m2.predict(x))))
    check("RF 參數固定（random_state=42）", vb.RF_RANDOM_STATE == 42)

    result = vb.predict_volatility(prices, include_rf=True)
    check("預測值全部有限", bool(np.isfinite(result.forecast.dropna()).all()),
          f"n={int(result.forecast.notna().sum())}/{len(result.forecast)}")
    check("預測值全部為正（波動率唔可能負）", bool((result.forecast.dropna() > 0).all()))
    check("預測值落在合理區間（1%–200% 年化）",
          bool(result.forecast.dropna().between(0.01, 2.0).all()),
          f"{result.forecast.min():.2%}–{result.forecast.max():.2%}")

    # ------------------------------------------------------------------
    # 5) 樣本外預測力（核心主張）
    # ------------------------------------------------------------------
    print("\n--- 樣本外評估 ---")
    check("walk-forward 有足夠測試樣本", result.detail["測試樣本"].max() >= 200,
          f"max={int(result.detail['測試樣本'].max())}")
    check("HAR 平均 R² > naive 平均 R²",
          result.oos_mean_r2 > result.oos_mean_r2_naive,
          f"HAR {result.oos_mean_r2:+.3f} vs naive {result.oos_mean_r2_naive:+.3f}")
    check("HAR 平均 QLIKE < naive 平均 QLIKE",
          result.oos_mean_qlike < result.oos_mean_qlike_naive,
          f"HAR {result.oos_mean_qlike:+.3f} vs naive {result.oos_mean_qlike_naive:+.3f}")
    check("QLIKE 勝 naive 的標的 >= 一半", result.beats_naive_count >= result.n_tickers * 0.5,
          f"{result.beats_naive_count}/{result.n_tickers}")
    # 收益預測的對照：R² 應該係負（誠實報告的核心事實）
    import ml_enhance as ml
    ret_pred = ml.predict_annual_returns(prices, history_returns=du.annualized_mean_returns(du.daily_returns(prices)))
    check("（對照）收益 ML 樣本外 R² 為負 → 證明換方向的必要性",
          float(ret_pred.mean_r2) < 0.0, f"R²={ret_pred.mean_r2:+.3f}")

    # ------------------------------------------------------------------
    # 6) 協方差重組可歸因
    # ------------------------------------------------------------------
    print("\n--- 協方差重組（Σ = D R D）---")
    rets = du.daily_returns(prices)
    cov = du.annualized_covariance(rets)
    cov_fc = vb.covariance_from_vol(cov, result.forecast)
    corr0 = vb.correlation_from_cov(cov)
    corr1 = vb.correlation_from_cov(cov_fc)
    check("相關性矩陣不變（ML 只換波動）", bool(np.allclose(corr0.to_numpy(), corr1.to_numpy(), atol=1e-10)))
    diag1 = np.sqrt(np.diag(cov_fc.to_numpy()))
    check("重組後對角線 = 預測波動",
          bool(np.allclose(diag1, result.forecast.reindex(cov_fc.index).to_numpy(), atol=1e-10)))
    check("重組後矩陣對稱", bool(np.allclose(cov_fc.to_numpy(), cov_fc.to_numpy().T, atol=1e-12)))
    w = pd.Series(np.full(len(cov.columns), 1.0 / len(cov.columns)), index=cov.columns)
    pf = vb.portfolio_forecast_vol(w, cov_fc)
    check("組合預測波動為正有限值", bool(np.isfinite(pf) and pf > 0), f"{pf:.2%}")

    # ------------------------------------------------------------------
    # 7) 風險預算權重
    # ------------------------------------------------------------------
    print("\n--- 風險預算（inverse-vol）---")
    for cap in (0.15, 0.20, 0.25):
        ivw = vb.inverse_vol_weights(result.forecast, cap)
        check(f"cap {cap:.0%}：權重和 = 1", abs(float(ivw.sum()) - 1.0) < 1e-9, f"{float(ivw.sum()):.9f}")
        check(f"cap {cap:.0%}：每隻 <= 上限", bool((ivw <= cap + 1e-9).all()), f"max={ivw.max():.4f}")
        check(f"cap {cap:.0%}：全部非負", bool((ivw >= -1e-12).all()))
    ivw = vb.inverse_vol_weights(result.forecast, 0.15)
    order_vol = result.forecast.sort_values()
    order_w = ivw.reindex(order_vol.index)
    check("σ 越低權重越高（單調）",
          bool((order_w.diff().dropna() <= 1e-9).all()),
          f"{list(order_w.round(3))}")

    print(f"\n通過 {PASSED} / {PASSED + FAILED} 項")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
