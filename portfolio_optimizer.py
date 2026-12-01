"""Markowitz 組合優化（階段 2）。

核心約束（三個目標函數共用）
--------------------------
* 權重和 = 1（等式約束）
* 不做空：w_i >= 0（下界）
* 單一資產上限：w_i <= max_weight（上界）
* 求解器：scipy.optimize.minimize(method="SLSQP")

三個目標函數
------------
* min_variance : min  w' Σ w
* max_sharpe   : max  (w' μ - r_f) / sqrt(w' Σ w)
* max_return   : max  w' μ

本模組只依賴 numpy / pandas / scipy，不 import streamlit，方便用 CLI 腳本驗收。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import data_utils as du

OBJECTIVES = ("min_variance", "max_sharpe", "max_return")

OBJECTIVE_LABELS: Dict[str, str] = {
    "min_variance": "最小變異數 Min Variance",
    "max_sharpe": "最大 Sharpe Max Sharpe",
    "max_return": "最大預期收益 Max Return",
}

# 圖表內用英文標籤，避免 matplotlib 沒有中文字體時出現「豆腐格」
OBJECTIVE_LABELS_EN: Dict[str, str] = {
    "min_variance": "Min Variance",
    "max_sharpe": "Max Sharpe",
    "max_return": "Max Return",
}

WEIGHT_TOLERANCE = 1e-8


# ---------------------------------------------------------------------------
# 組合表現函數
# ---------------------------------------------------------------------------
def _align_inputs(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    weights: Sequence[float] | None = None,
) -> tuple[List[str], np.ndarray, np.ndarray, np.ndarray | None]:
    tickers = list(mean_returns.index)
    mu = mean_returns.to_numpy(dtype=float)
    cov_aligned = cov_matrix.reindex(index=tickers, columns=tickers)
    cov = cov_aligned.to_numpy(dtype=float)
    if weights is None:
        return tickers, mu, cov, None
    if isinstance(weights, pd.Series):
        w = weights.reindex(tickers).fillna(0.0).to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    return tickers, mu, cov, w


def portfolio_performance(
    weights: Sequence[float],
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free: float = du.RISK_FREE_RATE,
) -> Dict[str, float]:
    """組合的預期年化收益、年化波動與 Sharpe。"""
    _, mu, cov, w = _align_inputs(mean_returns, cov_matrix, weights)
    if w is None or w.size == 0:
        return {"annual_return": float("nan"), "annual_volatility": float("nan"), "sharpe": float("nan")}

    annual_return = float(w @ mu)
    variance = float(w @ cov @ w)
    annual_volatility = float(np.sqrt(variance)) if np.isfinite(variance) and variance > 0 else (0.0 if np.isfinite(variance) else float("nan"))
    sharpe = float((annual_return - risk_free) / annual_volatility) if np.isfinite(annual_volatility) and annual_volatility > 0 else float("nan")

    return {
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "sharpe": sharpe,
    }


def portfolio_daily_returns(
    returns: pd.DataFrame,
    weights: Sequence[float],
) -> pd.Series:
    """固定權重下的組合日收益率序列（不做再平衡，等同每日再平衡到固定權重的近似）。"""
    if returns.empty:
        return pd.Series(dtype=float, index=returns.index, name="portfolio")
    if isinstance(weights, pd.Series):
        w = weights.reindex(returns.columns).fillna(0.0).to_numpy(dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    values = returns.to_numpy(dtype=float) @ w
    return pd.Series(values, index=returns.index, name="portfolio")


def cumulative_curve(
    returns: pd.DataFrame,
    weights: Sequence[float],
    base: float = 100.0,
) -> pd.Series:
    """固定權重組合的樣本內累積淨值曲線。

    序列首點固定為 base（相當於第一個交易日開盤前的淨值），
    之後每日乘以 (1 + 組合日收益)，因此 nav.iloc[-1] / base - 1 就是樣本內累計收益。
    """
    daily = portfolio_daily_returns(returns, weights)
    if daily.empty:
        return pd.Series(dtype=float, name="portfolio_value")
    growth = (1.0 + daily).cumprod().to_numpy(dtype=float) * base
    first_idx = daily.index[0]
    start_idx = first_idx - pd.Timedelta(days=1) if isinstance(first_idx, pd.Timestamp) else 0
    start_point = pd.Series([base], index=[start_idx])
    curve = pd.concat([start_point, pd.Series(growth, index=daily.index)])
    return curve.rename("portfolio_value")


def max_drawdown(nav: pd.Series) -> float:
    """最大回撤（負數，例如 -0.35 代表 -35%）。"""
    series = pd.Series(nav).dropna()
    if series.empty:
        return float("nan")
    peak = series.cummax().replace(0.0, np.nan)
    return float((series / peak - 1.0).min())


def portfolio_max_drawdown(returns: pd.DataFrame, weights: Sequence[float]) -> float:
    """樣本內固定權重組合的最大回撤。"""
    return max_drawdown(cumulative_curve(returns, weights))


# ---------------------------------------------------------------------------
# 權重投影（把 SLSQP 的數值解拉回可行域）
# ---------------------------------------------------------------------------
def cap_and_normalise(
    weights: Sequence[float],
    max_weight: float,
    tol: float = WEIGHT_TOLERANCE,
    max_iter: int = 200,
) -> np.ndarray:
    """把任意權重投影到 {w >= 0, sum(w) = 1, w <= max_weight}。

    超出上限的部分按「剩餘空間」比例分配給其他資產，反覆迭代直到收斂。
    若 max_weight * n < 1（約束本身不可行），會先放寬上限到 1/n 以保證有解。
    """
    w = np.asarray(weights, dtype=float).copy()
    n = w.size
    if n == 0:
        return np.array([], dtype=float)
    cap = max(float(max_weight), 1.0 / n)   # 可行性保險

    w = np.where(np.isfinite(w), w, 0.0)
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0:
        w = np.full(n, 1.0 / n)
    w = w / w.sum()

    for _ in range(max_iter):
        over = w > cap + tol
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        room = np.where(w < cap - tol)[0]
        if room.size == 0:
            return np.full(n, 1.0 / n)
        space = cap - w[room]
        w[room] = w[room] + excess * space / space.sum()

    w = np.clip(w, 0.0, cap)
    total = float(w.sum())
    if total <= 0:
        return np.full(n, 1.0 / n)
    if abs(total - 1.0) > tol:
        w = w / total
    if np.any(w > cap + tol):
        excess = float((w[w > cap] - cap).sum())
        w[w > cap] = cap
        room = np.where(w < cap - tol)[0]
        if room.size:
            space = cap - w[room]
            w[room] = w[room] + excess * space / space.sum()
            w = np.clip(w, 0.0, cap)
            s = float(w.sum())
            if s > 0:
                w = w / s
        else:
            return np.full(n, 1.0 / n)
    return w if w.sum() > 0 else np.full(n, 1.0 / n)


# ---------------------------------------------------------------------------
# 優化器
# ---------------------------------------------------------------------------
@dataclass
class OptimizationResult:
    """一次優化的完整結果。"""

    weights: pd.Series                 # index = ticker
    objective: str
    max_weight: float
    effective_max_weight: float
    success: bool
    message: str
    performance: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def weights_array(self) -> np.ndarray:
        return self.weights.to_numpy(dtype=float)


def _objective_and_jac(
    objective: str,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free: float,
):
    cov_sym = 0.5 * (cov + cov.T)

    if objective == "min_variance":
        return (
            lambda w: float(w @ cov_sym @ w),
            lambda w: 2.0 * (cov_sym @ w),
        )

    if objective == "max_sharpe":
        def neg_sharpe(w: np.ndarray) -> float:
            ret = float(w @ mu)
            var = float(w @ cov_sym @ w)
            vol = float(np.sqrt(var if np.isfinite(var) and var > 1e-16 else 1e-16))
            return -(ret - risk_free) / vol

        def neg_sharpe_jac(w: np.ndarray) -> np.ndarray:
            excess = float(w @ mu) - risk_free
            cov_w = cov_sym @ w
            var = float(w @ cov_w)
            if not np.isfinite(var) or var <= 1e-16:
                return -mu / 1e-8
            vol = np.sqrt(var)
            return -(mu * vol - excess * (cov_w / vol)) / var

        return neg_sharpe, neg_sharpe_jac

    if objective == "max_return":
        return (lambda w: -float(w @ mu)), (lambda w: -mu)

    raise ValueError(f"未知的目標函數：{objective}（可選 {OBJECTIVES}）")


def _solve_max_return_closed_form(mu: np.ndarray, cap: float) -> np.ndarray:
    """線性目標 max(w @ mu) 在 {0 <= w <= cap, sum(w) = 1} 的精確閉式解。"""
    n = mu.size
    w = np.zeros(n, dtype=float)
    remaining = 1.0
    for idx in np.argsort(-mu, kind="mergesort"):
        alloc = min(cap, remaining)
        w[idx] = alloc
        remaining -= alloc
        if remaining <= 1e-15:
            break
    return cap_and_normalise(w, cap)


def optimize_portfolio(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    objective: str = "max_sharpe",
    max_weight: float = 0.30,
    risk_free: float = du.RISK_FREE_RATE,
) -> OptimizationResult:
    """求解 Markowitz 最優權重。

    任何數值問題都不會拋出例外：失敗時回退到「上限內的等權重組合」，並在 notes 說明。
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective 必須是 {OBJECTIVES} 之一，收到 {objective!r}")

    tickers, mu, cov, _ = _align_inputs(mean_returns, cov_matrix)
    n = len(tickers)
    if n == 0:
        raise ValueError("mean_returns 為空，無法執行組合優化")

    notes: List[str] = []
    effective_cap = float(max_weight)
    if effective_cap * n < 1.0 - 1e-12:
        effective_cap = 1.0 / n
        notes.append(
            f"單資產上限 {max_weight:.0%} × {n} 隻 = {max_weight * n:.2f} < 1，約束不可行；"
            f"已自動放寬上限到 {effective_cap:.2%}。"
        )

    x0 = np.full(n, 1.0 / n)                 # 可行起點（因 effective_cap >= 1/n）
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(cov))):
        notes.append("輸入收益或協方差矩陣含 NaN／Inf，回退到上限內的等權重組合。")
        weights = cap_and_normalise(x0, effective_cap)
        series = pd.Series(weights, index=pd.Index(tickers, name="股票代碼"), name="權重")
        return OptimizationResult(
            weights=series, objective=objective, max_weight=max_weight,
            effective_max_weight=effective_cap, success=False,
            message="non-finite inputs",
            performance=portfolio_performance(series, mean_returns, cov_matrix, risk_free=risk_free),
            notes=notes,
        )

    solve_objective = objective
    if objective == "max_sharpe" and bool(np.all(mu <= risk_free)):
        solve_objective = "min_variance"
        notes.append(
            f"全部標的預期收益均不高於無風險利率（{risk_free:.1%}），直接最大化負 Sharpe 會偏向高波動資產；"
            "已自動改用最小方差求解。"
        )

    success = False
    message = ""
    raw_weights = x0

    if solve_objective == "max_return":
        raw_weights = _solve_max_return_closed_form(mu, effective_cap)
        success = True
        message = "Optimization terminated successfully (closed-form)"
    else:
        bounds = [(0.0, effective_cap)] * n
        constraints = (
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(n)},
        )
        objective_fn, jac_fn = _objective_and_jac(solve_objective, mu, cov, risk_free)
        try:
            res = minimize(
                objective_fn,
                x0,
                jac=jac_fn,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 500, "ftol": 1e-12},
            )
            message = str(getattr(res, "message", ""))
            raw_weights = np.asarray(res.x, dtype=float)
            success = bool(res.success)
            if not success:
                proj = cap_and_normalise(raw_weights, effective_cap)
                if not np.all(np.isfinite(proj)) or objective_fn(proj) > objective_fn(x0):
                    raw_weights = x0
                    notes.append(f"SLSQP 未收斂且解劣於等權重（{message}），回退到等權重組合。")
                else:
                    notes.append(f"SLSQP 未完全收斂（{message}），已對結果做可行性投影。")
        except Exception as exc:                 # noqa: BLE001 - 數值異常不應讓 UI 崩潰
            message = f"{type(exc).__name__}: {exc}"
            notes.append(f"優化求解失敗（{message}），回退到上限內的等權重組合。")
            raw_weights = x0
            success = False

    weights = cap_and_normalise(raw_weights, effective_cap)
    if not np.all(np.isfinite(weights)):
        weights = cap_and_normalise(np.full(n, 1.0 / n), effective_cap)

    series = pd.Series(weights, index=pd.Index(tickers, name="股票代碼"), name="權重")
    performance = portfolio_performance(series, mean_returns, cov_matrix, risk_free=risk_free)

    return OptimizationResult(
        weights=series,
        objective=objective,
        max_weight=max_weight,
        effective_max_weight=effective_cap,
        success=success,
        message=message,
        performance=performance,
        notes=notes,
    )


def validate_weights(
    weights: Sequence[float],
    max_weight: float,
    tol: float = 1e-6,
) -> Dict[str, object]:
    """檢查權重是否滿足三個約束，回傳檢查明細（供 UI 與驗收腳本使用）。"""
    w = np.asarray(weights, dtype=float)
    cap = max(max_weight, 1.0 / max(len(w), 1))
    checks = {
        "sum_to_one": bool(abs(w.sum() - 1.0) <= tol),
        "no_short": bool((w >= -tol).all()),
        "within_cap": bool((w <= cap + tol).all()),
        "sum": float(w.sum()),
        "min_weight": float(w.min()),
        "max_weight_observed": float(w.max()),
        "cap": float(cap),
    }
    checks["all_ok"] = bool(checks["sum_to_one"] and checks["no_short"] and checks["within_cap"])
    return checks


# ---------------------------------------------------------------------------
# 有效前沿：隨機權重散點近似
# ---------------------------------------------------------------------------
def random_portfolios(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    n_samples: int = 5000,
    max_weight: float = 1.0,
    risk_free: float = du.RISK_FREE_RATE,
    seed: int = 42,
) -> pd.DataFrame:
    """用隨機權重生成可行組合散點（同時滿足單資產上限）。

    兩種抽樣策略混合，令散點雲同時覆蓋「分散型」與「集中型」組合：
    * 稠密：Dirichlet(alpha) 抽樣，權重分散在多數標的上；
    * 稀疏：隨機挑選 k 隻標的（k 從 1/cap 起）再分配權重，覆蓋重倉少數標的的組合。

    回傳欄位：annual_return、annual_volatility、sharpe。
    """
    _, mu, cov, _ = _align_inputs(mean_returns, cov_matrix)
    n = len(mu)
    if n == 0:
        return pd.DataFrame(columns=["annual_return", "annual_volatility", "sharpe"])
    cap = max(float(max_weight), 1.0 / n)
    rng = np.random.default_rng(seed)

    chunks: List[np.ndarray] = []

    # 策略 A：稠密抽樣（alpha 越大越集中在中間，較容易滿足嚴格上限）
    dense_count = 0
    for alpha in (2.0, 4.0, 8.0, 16.0, 32.0):
        if dense_count >= n_samples:
            break
        batch = rng.dirichlet(np.full(n, alpha), size=max(n_samples, 1000))
        accepted = batch[(batch <= cap + 1e-12).all(axis=1)]
        if accepted.size:
            chunks.append(accepted)
            dense_count += len(accepted)

    # 策略 B：稀疏抽樣（覆蓋集中型組合，令散點包住最優解）
    min_holdings = max(2, int(np.ceil(1.0 / cap)))
    if min_holdings <= n:
        sparse_count = 0
        for _ in range(20):
            if sparse_count >= n_samples:
                break
            k = int(rng.integers(min_holdings, n + 1))
            chosen = rng.choice(n, size=k, replace=False)
            batch = np.zeros((1500, n))
            batch[:, chosen] = rng.dirichlet(np.full(k, 1.0), size=1500)
            accepted = batch[(batch <= cap + 1e-12).all(axis=1)]
            if accepted.size:
                chunks.append(accepted)
                sparse_count += len(accepted)

    if chunks:
        weights = np.vstack(chunks)
        rng.shuffle(weights)                 # 打亂，避免圖上出現策略分層
        weights = weights[:n_samples]
    else:                                    # 極端約束下的保險
        weights = np.full((1, n), 1.0 / n)

    returns_vec = weights @ mu
    variances = np.einsum("ij,jk,ik->i", weights, cov, weights, optimize=True)
    vols = np.sqrt(np.clip(variances, 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = np.where(vols > 0, (returns_vec - risk_free) / vols, np.nan)

    return pd.DataFrame(
        {
            "annual_return": returns_vec,
            "annual_volatility": vols,
            "sharpe": sharpes,
        }
    )


def efficient_frontier_envelope(
    scatter: pd.DataFrame,
    n_bins: int = 20,
    min_points: int = 12,
) -> pd.DataFrame:
    """由隨機散點近似有效前沿（每個波動分箱取真實最高收益點，再取單調遞增上包絡）。"""
    empty = pd.DataFrame(columns=["annual_volatility", "annual_return"])
    if scatter.empty:
        return empty

    vols = scatter["annual_volatility"].to_numpy(dtype=float)
    rets = scatter["annual_return"].to_numpy(dtype=float)
    finite = np.isfinite(vols) & np.isfinite(rets)
    vols, rets = vols[finite], rets[finite]
    if vols.size == 0 or vols.max() <= vols.min():
        return empty

    peak_idx = int(np.argmax(rets))
    peak_vol = float(vols[peak_idx])
    lo_vol = float(vols.min())
    hi_vol = peak_vol if peak_vol > lo_vol else float(vols.max())

    eff_mask = (vols >= lo_vol) & (vols <= hi_vol)
    eff_vols, eff_rets = vols[eff_mask], rets[eff_mask]
    if eff_vols.size == 0 or hi_vol <= lo_vol:
        return empty

    bins = np.linspace(lo_vol, hi_vol, n_bins + 1)
    index = np.clip(np.digitize(eff_vols, bins) - 1, 0, n_bins - 1)

    rows = []
    for b in range(n_bins):
        mask = index == b
        if mask.sum() < min(min_points, 3):
            continue
        sub_vols = eff_vols[mask]
        sub_rets = eff_rets[mask]
        best = int(np.argmax(sub_rets))
        rows.append(
            {
                "annual_volatility": float(sub_vols[best]),
                "annual_return": float(sub_rets[best]),
            }
        )
    if not rows:
        return empty
    envelope = pd.DataFrame(rows).sort_values("annual_volatility").reset_index(drop=True)
    keep: List[int] = []
    best_ret = -np.inf
    for idx_row, ret_val in enumerate(envelope["annual_return"].to_numpy(dtype=float)):
        if ret_val > best_ret:
            keep.append(idx_row)
            best_ret = ret_val
    return envelope.iloc[keep].reset_index(drop=True)


def frontier_markers(
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    max_weight: float,
    recommended_objective: str,
    risk_free: float = du.RISK_FREE_RATE,
    recommended_result: Optional["OptimizationResult"] = None,
) -> List[Dict[str, object]]:
    """在有效前沿圖上標出的三個點：最小方差點、最大 Sharpe 點、當前推薦點。

    傳入與 `max_weight` 一致的 `recommended_result` 可避免為同一個目標重複求解 SLSQP。
    """
    markers: List[Dict[str, object]] = []
    can_reuse = (
        recommended_result is not None
        and abs(float(recommended_result.max_weight) - float(max_weight)) <= 1e-9
    )
    solved: Dict[str, OptimizationResult] = {}

    for objective, label, color in (
        ("min_variance", "Min variance", "#1f77b4"),
        ("max_sharpe", "Max Sharpe", "#2ca02c"),
    ):
        if can_reuse and recommended_result is not None and recommended_result.objective == objective:
            result = recommended_result
        else:
            result = optimize_portfolio(
                mean_returns, cov_matrix, objective=objective,
                max_weight=max_weight, risk_free=risk_free,
            )
        solved[objective] = result
        markers.append(
            {
                "label": label,
                "label_zh": OBJECTIVE_LABELS.get(objective, objective),
                "objective": objective,
                "color": color,
                "weight": result.weights,
                "annual_return": result.performance["annual_return"],
                "annual_volatility": result.performance["annual_volatility"],
                "sharpe": result.performance["sharpe"],
            }
        )

    if can_reuse and recommended_result is not None and recommended_result.objective == recommended_objective:
        recommended = recommended_result
    elif recommended_objective in solved:
        recommended = solved[recommended_objective]
    else:
        recommended = optimize_portfolio(
            mean_returns, cov_matrix, objective=recommended_objective,
            max_weight=max_weight, risk_free=risk_free,
        )
    markers.append(
        {
            "label": f"Recommended ({OBJECTIVE_LABELS_EN.get(recommended_objective, recommended_objective)})",
            "label_zh": f"推薦組合（{OBJECTIVE_LABELS.get(recommended_objective, recommended_objective)}）",
            "objective": recommended_objective,
            "color": "#d62728",
            "weight": recommended.weights,
            "annual_return": recommended.performance["annual_return"],
            "annual_volatility": recommended.performance["annual_volatility"],
            "sharpe": recommended.performance["sharpe"],
        }
    )
    return markers


# ---------------------------------------------------------------------------
# 結果整理
# ---------------------------------------------------------------------------
def weights_table(
    weights: pd.Series,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    min_weight: float = 1e-4,
) -> pd.DataFrame:
    """推薦權重表：只列出實際持有（權重 > min_weight）的標的。"""
    vol = pd.Series(
        np.sqrt(np.clip(np.diag(np.asarray(cov_matrix, dtype=float)), 0.0, None)),
        index=cov_matrix.index,
    )
    table = pd.DataFrame(
        {
            "名稱": [du.ASSET_UNIVERSE.get(t, "") for t in weights.index],
            "權重": weights,
            "年化預期收益": mean_returns.reindex(weights.index),
            "年化波動": vol.reindex(weights.index),
        },
        index=weights.index,
    )
    table = table[table["權重"] > min_weight].sort_values("權重", ascending=False)
    table.index.name = "股票代碼"
    return table


def comparison_curve_set(
    returns: pd.DataFrame,
    recommended_weights: pd.Series,
    labels: Optional[Dict[str, str]] = None,
) -> Dict[str, pd.Series]:
    """畫累計曲線用的多條曲線：推薦組合 + 等權重基準。

    圖例用英文（matplotlib 沒有中文字體時的保險），中文說明留給網頁 caption。
    """
    labels = {**{"recommended": "Recommended (fixed weights)", "equal": "Equal weight 1/N"}, **(labels or {})}
    n = returns.shape[1]
    equal_weights = pd.Series(np.full(n, 1.0 / n), index=returns.columns)

    return {
        labels["recommended"]: cumulative_curve(returns, recommended_weights),
        labels["equal"]: cumulative_curve(returns, equal_weights),
    }
