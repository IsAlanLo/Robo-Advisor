"""ML 增強：用 RandomForestRegressor 預測未來 5 日收益（階段 3）。

流程
----
1. 對每隻股票建立時間序列特徵（只用「當日及之前」的資訊，無未來函數）：
   lag returns 1/2/3/5/10/20、MA5/MA20 比率、20 日滾動波動、RSI14。
2. target = 未來 5 日收益（`price.shift(-5) / price - 1`）。
3. RandomForestRegressor(n_estimators=120, max_depth=3, random_state=42)。
4. 按時間 80/20 切分（前 80% 訓練、後 20% 測試），**不 shuffle**，避免未來函數。
5. 用最新一筆特徵預測未來 5 日收益，再近似年化：`pred_5d * (250 / 5)`。
6. 若樣本不足或訓練失敗，回退到歷史年化平均收益，並在結果中標註 fallback。

重要提醒
--------
ML 預測只作課程原型示範：日線特徵對 5 日收益的解釋力通常極低（測試集 R² 常接近 0
甚至為負），把 5 日預測乘以 50 倍年化會同時放大噪聲，結果可能非常不穩定。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

import data_utils as du

HORIZON = 5                 # 預測未來 5 個交易日的收益
TRAIN_RATIO = 0.8           # 前 80% 訓練、後 20% 測試（按時間順序）
MIN_ROWS = 150              # 可用樣本少於此值 → fallback 到歷史平均收益
MIN_TEST_ROWS = 20          # 測試集樣本少於此值 → 同樣 fallback
ANNUALISE_FACTOR = du.TRADING_DAYS / HORIZON   # 250 / 5 = 50

# 5 日預測截尾 (winsorise，2026-11-10 加入，2026-11-12 恢復——組員版刪咗呢段，
# 但無截尾嗰陣 2025 實測 ML 年化預測出過 -128%（1177.HK）同 +98%（6055.HK），
# 會扭曲 optimizer 嘅權重。截尾到 5 日 ±1.2%（年化 ±60%），detail 同時保留原始值。）
ML_PRED_5D_CLIP_LOW = -0.012
ML_PRED_5D_CLIP_HIGH = 0.012
ML_ANNUAL_CLIP_LOW = ML_PRED_5D_CLIP_LOW * ANNUALISE_FACTOR   # -60%
ML_ANNUAL_CLIP_HIGH = ML_PRED_5D_CLIP_HIGH * ANNUALISE_FACTOR  # +60%


def clip_pred_5d(value: float) -> float:
    """把 5 日預測截尾到 [ML_PRED_5D_CLIP_LOW, ML_PRED_5D_CLIP_HIGH]。"""
    return float(min(max(float(value), ML_PRED_5D_CLIP_LOW), ML_PRED_5D_CLIP_HIGH))

N_ESTIMATORS = 120
MAX_DEPTH = 3
RANDOM_STATE = 42

LAG_WINDOWS: tuple[int, ...] = (1, 2, 3, 5, 10, 20)
RSI_WINDOW = 14
VOL_WINDOW = 20
MA_SHORT = 5
MA_LONG = 20

FEATURE_COLUMNS: List[str] = (
    [f"ret_lag_{lag}" for lag in LAG_WINDOWS]
    + ["ma5_ma20_ratio", "vol_20", "rsi_14"]
)

FEATURE_LABELS_ZH: Dict[str, str] = {
    "ret_lag_1": "1 日 lag 收益",
    "ret_lag_2": "2 日 lag 收益",
    "ret_lag_3": "3 日 lag 收益",
    "ret_lag_5": "5 日 lag 收益",
    "ret_lag_10": "10 日 lag 收益",
    "ret_lag_20": "20 日 lag 收益",
    "ma5_ma20_ratio": "MA5 / MA20 比率",
    "vol_20": "20 日滾動波動",
    "rsi_14": "RSI14",
}


# ---------------------------------------------------------------------------
# 特徵工程
# ---------------------------------------------------------------------------
def compute_rsi(prices: pd.Series, window: int = RSI_WINDOW) -> pd.Series:
    """Wilder RSI。數值落在 0–100，50 代表中性；完全沒有波動時給 50。"""
    series = pd.Series(prices).astype(float)
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask(avg_loss <= 0, 100.0)                       # 期間全部上漲
    rsi = rsi.mask((avg_gain <= 0) & (avg_loss <= 0), 50.0)    # 完全沒有波動
    return rsi.clip(0.0, 100.0)


def build_feature_frame(prices: pd.Series, horizon: int = HORIZON) -> pd.DataFrame:
    """對單隻股票建立特徵矩陣 + target。

    所有特徵只使用 `t` 當日及之前的價格（`shift(正數)` / `rolling(...)`），
    target 才是向前看 `horizon` 日，因此不存在未來函數。
    """
    if horizon < 1:
        raise ValueError(f"horizon 必須 >= 1，收到 {horizon}")
    series = pd.Series(prices).astype(float).sort_index()
    series = series.where(series > 0)
    returns = series.pct_change(fill_method=None)
    frame = pd.DataFrame(index=series.index)

    for lag in LAG_WINDOWS:
        frame[f"ret_lag_{lag}"] = returns.shift(lag)

    ma_short = series.rolling(MA_SHORT).mean()
    ma_long = series.rolling(MA_LONG).mean().replace(0.0, np.nan)
    frame["ma5_ma20_ratio"] = ma_short / ma_long

    frame["vol_20"] = returns.rolling(VOL_WINDOW).std(ddof=1)
    frame["rsi_14"] = compute_rsi(series, RSI_WINDOW)

    frame["target"] = series.shift(-horizon) / series - 1.0
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame


# ---------------------------------------------------------------------------
# 結果容器
# ---------------------------------------------------------------------------
@dataclass
class MLPredictions:
    """一次 ML 預測的完整結果。"""

    annual_returns: pd.Series            # index = ticker，可直接作為 Markowitz 的 μ
    detail: pd.DataFrame                 # 每隻股票的預測與診斷
    horizon: int = HORIZON
    used_ml: List[str] = field(default_factory=list)
    fallback: List[str] = field(default_factory=list)
    message: str = ""
    feature_importance: Optional[pd.DataFrame] = None

    @property
    def has_fallback(self) -> bool:
        return bool(self.fallback)

    @property
    def mean_rmse(self) -> float:
        if self.detail.empty or "測試集 RMSE (5 日)" not in self.detail.columns:
            return float("nan")
        values = self.detail["測試集 RMSE (5 日)"].dropna()
        return float(values.mean()) if len(values) else float("nan")

    @property
    def mean_r2(self) -> float:
        if self.detail.empty or "測試集 R²" not in self.detail.columns:
            return float("nan")
        values = self.detail["測試集 R²"].dropna()
        return float(values.mean()) if len(values) else float("nan")


# ---------------------------------------------------------------------------
# 主流程：逐隻股票訓練 + 預測
# ---------------------------------------------------------------------------
def predict_annual_returns(
    prices: pd.DataFrame,
    horizon: int = HORIZON,
    train_ratio: float = TRAIN_RATIO,
    min_rows: int = MIN_ROWS,
    min_test_rows: int = MIN_TEST_ROWS,
    history_returns: Optional[pd.Series] = None,
) -> MLPredictions:
    """對資產池每隻股票訓練一個 RandomForest，回傳年化預測收益。

    時間切分設有 `horizon` 日 purge/embargo 隔離帶，防止訓練集末尾樣本的前瞻目標
    （`shift(-horizon)`）與測試集重疊。任何樣本不足或訓練異常都會回退到歷史年化平均收益。
    """
    if horizon < 1:
        raise ValueError(f"horizon 必須 >= 1，收到 {horizon}")
    detail_cols = [
        "名稱", "ML 5 日預測", "ML 5 日預測（原始）", "ML 年化預測",
        "測試集 RMSE (5 日)", "測試集 R²", "訓練樣本", "測試樣本", "狀態",
    ]
    if prices is None or prices.empty or len(prices.columns) == 0:
        return MLPredictions(
            annual_returns=pd.Series(dtype=float, name="ML 年化預測"),
            detail=pd.DataFrame(columns=detail_cols, index=pd.Index([], name="股票代碼")),
            horizon=horizon,
            message="價格數據為空，無法進行 ML 預測。",
        )

    if history_returns is None:
        history_returns = du.annualized_mean_returns(du.daily_returns(prices))

    annualise_factor = du.TRADING_DAYS / float(horizon)
    clip_low = ML_ANNUAL_CLIP_LOW / annualise_factor
    clip_high = ML_ANNUAL_CLIP_HIGH / annualise_factor

    rows: List[Dict[str, object]] = []
    annual: Dict[str, float] = {}
    importances: List[pd.Series] = []
    used_ml: List[str] = []
    fallback: List[str] = []

    for ticker in prices.columns:
        series = prices[ticker].dropna()
        hist_value = float(history_returns.get(ticker, np.nan))
        frame = build_feature_frame(series, horizon=horizon)
        usable = frame.dropna(subset=FEATURE_COLUMNS + ["target"])

        def _fallback(reason: str, rmse: float = float("nan"), r2: float = float("nan")) -> None:
            annual[ticker] = hist_value
            fallback.append(ticker)
            rows.append(
                {
                    "股票代碼": ticker,
                    "名稱": du.ASSET_UNIVERSE.get(ticker, ""),
                    "ML 5 日預測": np.nan,
                    "ML 5 日預測（原始）": np.nan,
                    "ML 年化預測": hist_value,
                    "測試集 RMSE (5 日)": rmse,
                    "測試集 R²": r2,
                    "訓練樣本": 0,
                    "測試樣本": 0,
                    "狀態": f"fallback：{reason}",
                }
            )

        if len(usable) < min_rows:
            _fallback(f"可用樣本僅 {len(usable)} 筆（< {min_rows}）")
            continue

        split = int(len(usable) * train_ratio)
        # Purge gap = horizon：避免訓練集最後 horizon 行的前瞻 target 與測試集重疊
        train = usable.iloc[: max(0, split - horizon)]
        test = usable.iloc[split:]

        if len(train) < min_rows * 0.5 or len(test) < min_test_rows:
            _fallback(f"訓練/測試樣本不足（{len(train)} / {len(test)}）")
            continue

        model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=RANDOM_STATE,
        )
        try:
            model.fit(train[FEATURE_COLUMNS].to_numpy(dtype=float), train["target"].to_numpy(dtype=float))
            test_pred = model.predict(test[FEATURE_COLUMNS].to_numpy(dtype=float))
            rmse = float(np.sqrt(mean_squared_error(test["target"].to_numpy(dtype=float), test_pred)))
            try:
                r2 = float(r2_score(test["target"].to_numpy(dtype=float), test_pred))
            except Exception:                             # noqa: BLE001
                r2 = float("nan")

            latest_features = frame[FEATURE_COLUMNS].dropna()
            if latest_features.empty:
                _fallback("最新特徵不足，無法預測", rmse=rmse, r2=r2)
                continue

            pred_raw = float(model.predict(latest_features.iloc[[-1]].to_numpy(dtype=float))[0])
            if not np.isfinite(pred_raw):
                _fallback("預測值非有限數", rmse=rmse, r2=r2)
                continue
        except Exception as exc:                      # noqa: BLE001 - 單隻失敗不影響整體
            _fallback(f"訓練／預測失敗（{type(exc).__name__}）")
            continue

        pred_h = float(min(max(pred_raw, clip_low), clip_high))
        pred_annual = pred_h * annualise_factor
        annual[ticker] = pred_annual
        used_ml.append(ticker)
        importances.append(
            pd.Series(model.feature_importances_, index=FEATURE_COLUMNS, name=ticker)
        )
        rows.append(
            {
                "股票代碼": ticker,
                "名稱": du.ASSET_UNIVERSE.get(ticker, ""),
                "ML 5 日預測": pred_h,
                "ML 5 日預測（原始）": pred_raw,
                "ML 年化預測": pred_annual,
                "測試集 RMSE (5 日)": rmse,
                "測試集 R²": r2,
                "訓練樣本": len(train),
                "測試樣本": len(test),
                "狀態": "ok",
            }
        )

    detail = (
        pd.DataFrame(rows).set_index("股票代碼")
        if rows
        else pd.DataFrame(columns=detail_cols, index=pd.Index([], name="股票代碼"))
    )
    annual_series = pd.Series(annual, dtype=float).reindex(prices.columns).rename("ML 年化預測")

    importance_table = None
    if importances:
        importance_table = pd.DataFrame(importances).mean(axis=0).to_frame("平均特徵重要性")
        importance_table.index.name = "特徵"

    message = (
        f"ML 預測完成：{len(used_ml)} 隻使用 RandomForest，{len(fallback)} 隻回退到歷史平均收益。"
        if fallback
        else f"ML 預測完成：全部 {len(used_ml)} 隻使用 RandomForest（n_estimators={N_ESTIMATORS}, "
        f"max_depth={MAX_DEPTH}, random_state={RANDOM_STATE}）。"
    )

    return MLPredictions(
        annual_returns=annual_series,
        detail=detail,
        horizon=horizon,
        used_ml=used_ml,
        fallback=fallback,
        message=message,
        feature_importance=importance_table,
    )


# ---------------------------------------------------------------------------
# 對比與展示
# ---------------------------------------------------------------------------
def compare_with_history(ml_annual: pd.Series, history_annual: pd.Series) -> pd.DataFrame:
    """ML 年化預期收益 vs 歷史年化收益的對照表。"""
    history = history_annual.rename("歷史年化收益")
    ml = ml_annual.reindex(history.index).rename("ML 年化預測")
    table = pd.concat([history, ml], axis=1)
    table.insert(0, "名稱", [du.ASSET_UNIVERSE.get(t, "") for t in table.index])
    table["差異（ML − 歷史）"] = table["ML 年化預測"] - table["歷史年化收益"]
    table.index.name = "股票代碼"
    return table


def portfolio_comparison(
    history_annual: pd.Series,
    ml_annual: pd.Series,
    cov_matrix: pd.DataFrame,
    objective: str,
    max_weight: float,
    risk_free: float = du.RISK_FREE_RATE,
) -> pd.DataFrame:
    """同一風險等級下，「歷史收益版」與「ML 收益版」的推薦組合指標對照。"""
    import portfolio_optimizer as po   # 延遲 import，避免循環依賴

    rows = []
    for label, mean_returns in (
        ("歷史平均收益版", history_annual),
        ("ML 預測收益版", ml_annual),
    ):
        result = po.optimize_portfolio(
            mean_returns,
            cov_matrix,
            objective=objective,
            max_weight=max_weight,
            risk_free=risk_free,
        )
        perf = result.performance
        rows.append(
            {
                "收益輸入": label,
                "預期年化收益": perf["annual_return"],
                "年化波動": perf["annual_volatility"],
                "Sharpe": perf["sharpe"],
                "最大單一權重": float(result.weights.max()),
                "持有檔數": int((result.weights > 1e-4).sum()),
            }
        )
    return pd.DataFrame(rows)


def weights_comparison(
    history_annual: pd.Series,
    ml_annual: pd.Series,
    cov_matrix: pd.DataFrame,
    objective: str,
    max_weight: float,
    risk_free: float = du.RISK_FREE_RATE,
    min_weight: float = 1e-4,
) -> pd.DataFrame:
    """兩種收益輸入下的權重對照表（只列出至少一邊持有的標的）。"""
    import portfolio_optimizer as po

    hist_result = po.optimize_portfolio(history_annual, cov_matrix, objective, max_weight, risk_free)
    ml_result = po.optimize_portfolio(ml_annual, cov_matrix, objective, max_weight, risk_free)

    table = pd.DataFrame(
        {
            "名稱": [du.ASSET_UNIVERSE.get(t, "") for t in hist_result.weights.index],
            "歷史收益版權重": hist_result.weights,
            "ML 收益版權重": ml_result.weights.reindex(hist_result.weights.index),
        }
    )
    table["差異（百分點）"] = (table["ML 收益版權重"] - table["歷史收益版權重"]) * 100.0
    table = table[(table["歷史收益版權重"] > min_weight) | (table["ML 收益版權重"] > min_weight)]
    table = table.sort_values("歷史收益版權重", ascending=False)
    table.index.name = "股票代碼"
    return table


def feature_importance_table(predictions: MLPredictions) -> pd.DataFrame:
    """把特徵重要性加上中文標籤，方便 UI 顯示。"""
    if predictions.feature_importance is None or predictions.feature_importance.empty:
        return pd.DataFrame(columns=["特徵", "說明", "平均特徵重要性"])
    table = predictions.feature_importance.reset_index()
    table["說明"] = table["特徵"].map(FEATURE_LABELS_ZH).fillna("")
    return table.sort_values("平均特徵重要性", ascending=False).reset_index(drop=True)
