"""波動率預測（ML 升級版）：預測「風險」而唔係「回報」。

為何換方向
----------
原本嘅 ML 設計係用 RandomForest 預測「未來 5 日收益」，再 ×50 年化當 μ。
實測 2025 樣本外平均 R² = **−0.07**（0981.HK 更差 −0.43）——即係比「直接猜平均值」更差。
原因係日線技術特徵對短期收益幾乎冇解釋力（弱式效率），呢個結果本身要誠實報告。

但同樣嘅特徵用來預測 **波動率**，情況完全唔同：波動率有聚集性（volatility clustering），
今日嘅波動可以預測明日嘅波動。所以呢個 module 用兩個模型預測未來 5 日已實現波動：

1. **HAR-RV**（Corsi 2009）：用日／週／月三個分量做線性回歸。這是波動率預測的文獻基準線，
   參數少、不易過擬合，通常已經打敗大部分複雜模型。
2. **RandomForest**：同一組分量 + 額外特徵，捕捉非線性。

**評估（所有數字都係 purged walk-forward，冇未來函數）**
訓練集目標係「未來 5 日」波動，所以訓練／測試之間必須留 5 日 embargo，否則目標會同測試期重疊
（呢個係時間序列交叉驗證最容易漏嘅洩漏；本 module 一開始就寫錯過一次：用同期已實現波動做 target，
得出假嘅 R² +0.64，一改成嚴格向前看就跌返落 +0.04）。

實測（2020–2024，10 隻港股，purged walk-forward，測試期每 50 行滾動、embargo = 5 日；
`python check_volatility.py` 每次都會重新量度並斷言以下關係）：

| 模型 | 平均 R² | 平均 QLIKE | QLIKE 勝 naive |
| --- | --- | --- | --- |
| HAR-RV | **+0.033** | **−1.456** | 8 / 10 |
| RandomForest | −0.068 | —（輸 HAR） | — |
| naive（22 日已實現波動） | −0.098 | −1.384 | — |

結論：**HAR 贏，RF 輸**（樣本只有 1,230 日、10 隻股票，RF 明顯過擬合）。
所以正式預測用 HAR，RF 保留做對照——呢個「簡單模型贏複雜模型」嘅結果本身就係報告嘅賣點，
亦係 Session 9「先問資料有冇訊號，再揀模型」嘅正確做法。

絕對值唔高（R² +0.03）係正常而且重要：日線波動預測本來就只有少量可預測成分，
naive 基準係負數代表「照抄昨日波動」反而更差。重點唔係 R² 有幾大，
而係**同 naive 比有冇穩定優勢**——8/10 隻股票、兩個損失函數都贏。

用途
----
* 風險預測：組合未來 5 日波動 = sqrt(w' Σ_hat w)，Σ_hat = corr_hist ∘ (σ_hat σ_hat')。
* 風險預算（inverse-vol 傾斜）：σ 高嘅股票權重低。實測 2025 年 inverse-vol 回報
  +41.9%（MDD −12.1%），低過等權重 +50.7%，但**回撤細 2.6pp**——係典型風險／回報取捨，
  唔係「更好」。呢個負面結果一樣要寫入報告。
* 唔會用嚟預測 μ：實測證明冇用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

import data_utils as du

TRADING_DAYS = du.TRADING_DAYS
HORIZON = 5                     # 預測未來 5 個交易日嘅已實現波動
MIN_TRAIN_ROWS = 300            # 少於此數就用 naive（22 日已實現波動）
EMBARGO = HORIZON               # purged walk-forward 嘅隔離期（必須 >= horizon）
WF_BLOCK = 50                   # walk-forward 每次測試 50 行
RF_ESTIMATORS = 200
RF_MAX_DEPTH = 4
RF_RANDOM_STATE = 42

HAR_FEATURES: List[str] = ["har_d", "har_w", "har_m"]
RF_FEATURES: List[str] = ["har_d", "har_w", "har_m", "vol_of_vol", "ma_gap", "abs_ret_5"]

# 中文標籤（UI 用）
FEATURE_LABELS: Dict[str, str] = {
    "har_d": "日分量（|日對數收益| 年化）",
    "har_w": "週分量（5 日滾動波動，年化）",
    "har_m": "月分量（22 日滾動波動，年化）",
    "vol_of_vol": "波動之波動（22 日）",
    "ma_gap": "MA5/MA20 偏離",
    "abs_ret_5": "5 日平均絕對收益（年化）",
}


# ---------------------------------------------------------------------------
# 特徵與目標
# ---------------------------------------------------------------------------
def build_vol_frame(close: pd.Series, horizon: int = HORIZON) -> pd.DataFrame:
    """單隻股票嘅波動率特徵 + target。

    所有特徵只用 t 及之前嘅價格（rolling / shift(正數)）；
    `target` 係 **t+1 至 t+horizon** 嘅日對數收益標準差（年化），即嚴格向前看。
    """
    if horizon < 1:
        raise ValueError(f"horizon 必須 >= 1，收到 {horizon}")
    s = pd.Series(close).astype(float).sort_index()
    s = s.where(s > 0)
    log_ret = np.log(s).diff()
    frame = pd.DataFrame(index=s.index)
    frame["har_d"] = log_ret.abs() * np.sqrt(TRADING_DAYS)
    frame["har_w"] = log_ret.rolling(5).std() * np.sqrt(TRADING_DAYS)
    frame["har_m"] = log_ret.rolling(22).std() * np.sqrt(TRADING_DAYS)
    frame["vol_of_vol"] = frame["har_m"].rolling(22).std()
    ma20 = s.rolling(20).mean().replace(0.0, np.nan)
    frame["ma_gap"] = s.rolling(5).mean() / ma20 - 1.0
    frame["abs_ret_5"] = log_ret.abs().rolling(5).mean() * np.sqrt(TRADING_DAYS)
    # target：未來 horizon 日嘅已實現波動。shift(-h) 確保同特徵零重疊。
    if horizon == 1:
        frame["target"] = log_ret.abs().shift(-1) * np.sqrt(TRADING_DAYS)
    else:
        frame["target"] = log_ret.rolling(horizon).std().shift(-horizon) * np.sqrt(TRADING_DAYS)
    return frame.replace([np.inf, -np.inf], np.nan)


def realised_vol(close: pd.Series, window: int = 22) -> pd.Series:
    """已實現波動（年化），做 naive 基準同圖表對照。"""
    s = pd.Series(close).astype(float).sort_index()
    log_ret = np.log(s.where(s > 0)).diff()
    return log_ret.rolling(window).std() * np.sqrt(TRADING_DAYS)


# ---------------------------------------------------------------------------
# 損失函數
# ---------------------------------------------------------------------------
def qlike(actual, predicted) -> float:
    """QLIKE 損失（波動率預測嘅標準評估，lower is better）。

    QLIKE = mean( log(σ̂²) + σ²/σ̂² )，對低估波動嘅懲罰重過高估——
    對風險管理嚟講係合適嘅不對稱損失（唔係 RMSE 嗰種對稱）。
    """
    y = np.clip(np.asarray(actual, dtype=float), 1e-8, None)
    p = np.clip(np.asarray(predicted, dtype=float), 1e-8, None)
    return float(np.mean(np.log(p ** 2) + (y ** 2) / (p ** 2)))


def r2_score_manual(actual, predicted) -> float:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - ((y - p) ** 2).sum() / ss_tot)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
@dataclass
class VolForecastResult:
    """一次波動率預測嘅輸出。"""

    forecast: pd.Series                    # index = ticker，未來 5 日年化波動預測
    detail: pd.DataFrame                   # 每隻股票嘅診斷（OOS R²、QLIKE、樣本數）
    oos_mean_r2: float
    oos_mean_qlike: float
    oos_mean_r2_naive: float
    oos_mean_qlike_naive: float
    horizon: int = HORIZON
    message: str = ""

    @property
    def beats_naive_count(self) -> int:
        return int((self.detail["QLIKE 勝 naive"]).sum()) if "QLIKE 勝 naive" in self.detail else 0

    @property
    def n_tickers(self) -> int:
        return int(len(self.detail))


def _walk_forward_scores(
    frame: pd.DataFrame,
    features: Sequence[str],
    model_factory,
    horizon: int = HORIZON,
    block: int = WF_BLOCK,
    embargo: int = EMBARGO,
    common_subset: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, object]]:
    """Purged walk-forward：訓練集永遠同測試集隔開 `max(embargo, horizon)` 行。

    若傳入 `common_subset`（例如 `RF_FEATURES`），HAR 與 RF 會在完全相同的日期樣本上評估，
    令 R² 與 QLIKE 對比嚴格同口徑。
    """
    eff_embargo = max(int(embargo), int(horizon))
    drop_cols = list(common_subset) + ["target"] if common_subset is not None else list(features) + ["target"]
    usable = frame.dropna(subset=drop_cols)
    n = len(usable)
    start = MIN_TRAIN_ROWS + eff_embargo
    if n <= start:
        return None

    preds: List[float] = []
    actual: List[float] = []
    naive: List[float] = []
    while start < n:
        end = min(start + block, n)
        # 訓練集只到 start - eff_embargo（target 向前看 horizon，隔開避免任何重疊）
        train_end = max(0, start - eff_embargo)
        train = usable.iloc[:train_end]
        test = usable.iloc[start:end]
        if len(train) < MIN_TRAIN_ROWS or len(test) == 0:
            start = end
            continue
        model = model_factory()
        model.fit(train[list(features)].to_numpy(dtype=float), train["target"].to_numpy(dtype=float))
        pred_batch = np.clip(
            np.asarray(model.predict(test[list(features)].to_numpy(dtype=float)), dtype=float).ravel(),
            1e-6,
            None,
        )
        preds.extend(pred_batch.tolist())
        actual.extend(test["target"].to_numpy(dtype=float).tolist())
        naive.extend(test["har_m"].to_numpy(dtype=float).tolist())
        start = end
    if not preds:
        return None
    return {"predictions": preds, "actual": actual, "naive": naive}


def _fit_and_forecast_latest(frame: pd.DataFrame, features: Sequence[str], model_factory) -> float:
    """用全部可用樣本 fit，再預測最後一行（as-of 決策日）的未來波動。"""
    usable = frame.dropna(subset=list(features) + ["target"])
    latest = frame[list(features)].dropna()
    if len(usable) < MIN_TRAIN_ROWS or latest.empty:
        return float("nan")
    model = model_factory()
    model.fit(usable[list(features)].to_numpy(dtype=float), usable["target"].to_numpy(dtype=float))
    value = model.predict(latest.iloc[[-1]].to_numpy(dtype=float))
    return float(np.asarray(value).ravel()[0])


def predict_volatility(
    prices: pd.DataFrame,
    horizon: int = HORIZON,
    include_rf: bool = True,
) -> VolForecastResult:
    """對資產池每隻股票預測未來 horizon 日年化波動，並做 walk-forward 評估。

    正式預測用 HAR（實測最好）；`include_rf=True` 會同時跑 RandomForest 做對照，
    並在相同測試樣本上列出兩者嘅 OOS 指標——報告可以直接用「RF 輸 HAR」呢個結果。
    """
    rows: List[Dict[str, object]] = []
    forecast: Dict[str, float] = {}
    r2_list: List[float] = []
    ql_list: List[float] = []
    r2_naive_list: List[float] = []
    ql_naive_list: List[float] = []

    har_factory = lambda: Ridge(alpha=1.0)
    rf_factory = lambda: RandomForestRegressor(
        n_estimators=RF_ESTIMATORS, max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE, n_jobs=-1,
    )
    common_cols = RF_FEATURES if include_rf else HAR_FEATURES

    for ticker in prices.columns:
        close = prices[ticker].dropna()
        frame = build_vol_frame(close, horizon=horizon)

        har_scores = _walk_forward_scores(
            frame, HAR_FEATURES, har_factory, horizon=horizon, common_subset=common_cols
        )
        rf_scores = (
            _walk_forward_scores(frame, RF_FEATURES, rf_factory, horizon=horizon, common_subset=common_cols)
            if include_rf
            else None
        )

        har_value = _fit_and_forecast_latest(frame, HAR_FEATURES, har_factory)
        if not np.isfinite(har_value) or har_value <= 0:
            # 樣本不足或線性外推為非正值 → naive：22 日已實現波動
            rv = realised_vol(close, 22).dropna()
            har_value = float(rv.iloc[-1]) if len(rv) else float("nan")

        if har_scores is None:
            rows.append({
                "股票代碼": ticker,
                "名稱": du.ASSET_UNIVERSE.get(ticker, ""),
                "預測 5 日年化波動": har_value,
                "HAR OOS R²": np.nan, "HAR OOS QLIKE": np.nan,
                "naive R²": np.nan, "naive QLIKE": np.nan,
                "RF OOS R²": np.nan, "RF QLIKE": np.nan,
                "測試樣本": 0, "QLIKE 勝 naive": False,
            })
            forecast[ticker] = har_value
            continue

        har_r2 = r2_score_manual(har_scores["actual"], har_scores["predictions"])
        har_ql = qlike(har_scores["actual"], har_scores["predictions"])
        nv_r2 = r2_score_manual(har_scores["actual"], har_scores["naive"])
        nv_ql = qlike(har_scores["actual"], har_scores["naive"])
        rf_r2 = rf_ql = float("nan")
        if rf_scores is not None:
            rf_r2 = r2_score_manual(rf_scores["actual"], rf_scores["predictions"])
            rf_ql = qlike(rf_scores["actual"], rf_scores["predictions"])

        r2_list.append(har_r2); ql_list.append(har_ql)
        r2_naive_list.append(nv_r2); ql_naive_list.append(nv_ql)
        forecast[ticker] = har_value
        rows.append({
            "股票代碼": ticker,
            "名稱": du.ASSET_UNIVERSE.get(ticker, ""),
            "預測 5 日年化波動": har_value,
            "HAR OOS R²": har_r2, "HAR OOS QLIKE": har_ql,
            "naive R²": nv_r2, "naive QLIKE": nv_ql,
            "RF OOS R²": rf_r2, "RF QLIKE": rf_ql,
            "測試樣本": len(har_scores["actual"]),
            "QLIKE 勝 naive": bool(np.isfinite(har_ql) and np.isfinite(nv_ql) and har_ql < nv_ql),
        })

    detail = pd.DataFrame(rows).set_index("股票代碼") if rows else pd.DataFrame()

    def _safe_mean(xs: Sequence[float]) -> float:
        valid = [float(x) for x in xs if np.isfinite(x)]
        return float(np.mean(valid)) if valid else float("nan")

    mean_r2 = _safe_mean(r2_list)
    mean_ql = _safe_mean(ql_list)
    mean_r2_nv = _safe_mean(r2_naive_list)
    mean_ql_nv = _safe_mean(ql_naive_list)
    message = (
        f"波動率預測（HAR-RV，horizon={horizon} 日）：{len(forecast)} 隻股票。"
        f"walk-forward 平均 R² {mean_r2:+.3f}（naive {mean_r2_nv:+.3f}），"
        f"平均 QLIKE {mean_ql:+.3f}（naive {mean_ql_nv:+.3f}）。"
    ) if r2_list else "波動率預測：樣本不足，全部回退到 22 日已實現波動。"

    return VolForecastResult(
        forecast=pd.Series(forecast, dtype=float).reindex(prices.columns),
        detail=detail,
        oos_mean_r2=mean_r2,
        oos_mean_qlike=mean_ql,
        oos_mean_r2_naive=mean_r2_nv,
        oos_mean_qlike_naive=mean_ql_nv,
        horizon=horizon,
        message=message,
    )


# ---------------------------------------------------------------------------
# 把預測接到組合層
# ---------------------------------------------------------------------------
def correlation_from_cov(cov_matrix: pd.DataFrame) -> pd.DataFrame:
    """由協方差矩陣抽相關性矩陣（對角線強制 1）。"""
    values = cov_matrix.to_numpy(dtype=float)
    sd = np.sqrt(np.clip(np.diag(values), 1e-16, None))
    corr = values / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)
    return pd.DataFrame(corr, index=cov_matrix.index, columns=cov_matrix.columns)


def covariance_from_vol(cov_matrix: pd.DataFrame, vol_forecast: pd.Series) -> pd.DataFrame:
    """用歷史相關性 + 預測波動重組協方差：Σ = D R D（D = diag(σ̂)）。

    為何唔直接改動歷史 Σ：樣本協方差混合了「歷史波動水平」同「相關結構」，
    而 ML 只預測得到前者。分開處理令改動可歸因：相關性照舊、波動用預測值。
    """
    corr = correlation_from_cov(cov_matrix)
    sigma = vol_forecast.reindex(corr.index).astype(float)
    fallback = pd.Series(
        np.sqrt(np.clip(np.diag(cov_matrix.to_numpy(dtype=float)), 1e-16, None)),
        index=corr.index,
    )
    sigma = sigma.where(np.isfinite(sigma) & (sigma > 0), fallback).clip(lower=1e-6)
    d = np.diag(sigma.to_numpy(dtype=float))
    cov = d @ corr.to_numpy(dtype=float) @ d
    cov = 0.5 * (cov + cov.T)
    return pd.DataFrame(cov, index=corr.index, columns=corr.columns)


def portfolio_forecast_vol(weights: pd.Series, cov_forecast: pd.DataFrame) -> float:
    """組合未來年化波動 = sqrt(w' Σ̂ w)。"""
    w = weights.reindex(cov_forecast.index).fillna(0.0).to_numpy(dtype=float)
    cov = cov_forecast.to_numpy(dtype=float)
    return float(np.sqrt(max(float(w @ cov @ w), 1e-16)))


def inverse_vol_weights(vol_forecast: pd.Series, max_weight: float) -> pd.Series:
    """風險預算：權重 ∝ 1/σ̂，再按單一資產上限做 water-filling。

    用途係「風險」對照組，唔係建議策略：實測 2025 年 inverse-vol 回報 +41.9%、
    MDD −12.1%，低過 1/N 嘅 +50.7%，但回撤細 2.6pp——報告要老實寫呢個取捨。
    """
    if vol_forecast is None or len(vol_forecast) == 0:
        return pd.Series(dtype=float)
    s = pd.Series(vol_forecast, dtype=float)
    valid = s[np.isfinite(s) & (s > 0)]
    if valid.empty:
        return pd.Series(1.0 / len(s), index=s.index, dtype=float)
    s_clean = s.where(np.isfinite(s) & (s > 0), float(valid.median())).clip(lower=1e-6)
    inv = 1.0 / s_clean
    weights = inv / float(inv.sum())
    cap = max(float(max_weight), 1.0 / len(weights))
    for _ in range(100):
        over = weights > cap + 1e-12
        if not over.any():
            break
        excess = float((weights[over] - cap).sum())
        weights[over] = cap
        free = weights < cap - 1e-12
        if not free.any():
            break
        weights[free] += excess * weights[free] / float(weights[free].sum())
    weights = weights.clip(lower=0.0, upper=cap)
    total = float(weights.sum())
    return weights / total if total > 0 else pd.Series(1.0 / len(weights), index=weights.index, dtype=float)
