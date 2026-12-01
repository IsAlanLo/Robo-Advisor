"""技術訊號引擎（2026-11-11 新增）：BOLL / MACD / MA5-250 評分制。

指標數式同 eda_charts.kline_figure 完全一致（同一組數字，圖同訊號唔會打架）：
- MA：close.rolling(n).mean()，n = 5/10/20/30/60/120/250
- BOLL (20, 2σ)：mid = MA20，std = rolling(20).std()，upper/lower = mid ± 2σ，
  %B = (close - lower) / (upper - lower)
- MACD (12, 26, 9)：DIF = EMA12 - EMA26，DEA = EMA(DIF, 9)，hist = DIF - DEA
  （ewm adjust=False，同 K 線圖一樣）

評分規則（教科書標準值，冇為任何一年調過參數）：
- MA +1：MA5 > MA10 > MA20 > MA30 > MA60 順排，而且收市價 > MA120、
  收市價 > MA250（MA250 未有數據嗰陣當通過，唔會因為數據唔夠就扣分）；
  MA -1：反向順排，而且收市價 < MA120、收市價 < MA250；其餘 0。
- MACD +1：DIF > DEA；-1：DIF < DEA。
- BOLL +1：%B > 0.8（貼近上軌，強勢）；-1：%B < 0.2（貼近下軌，弱勢）；其餘 0。
  呢度用順勢讀法（上軌 = 強，唔係超買要賣），同趨勢過濾一致。
- 總分 -3..+3；>= +2 強勢，<= -2 弱勢，其餘中性。
- 趨勢過濾（見 backtest_utils）：總分 < 0 嘅股票唔買，目標權重歸零，
  剩低嘅權重按比例重新分配，總和維持 1（唔揸現金，符合「全部資金買股票」）。

注意：全部指標都係 trailing window（只用當日及之前嘅數據），
所以訊號唔會有 look-ahead；喺 2025 年 1 月嗰陣，系統唔知 2025 年係升市。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MA_PERIODS = (5, 10, 20, 30, 60, 120, 250)
BOLL_PERIOD = 20
BOLL_SIGMA = 2.0
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# 趨勢過濾門檻：總分低過呢個數嘅股票唔買。
FILTER_MIN_SCORE = 0


def compute_indicators(close: pd.Series) -> pd.DataFrame:
    """由一日線收市價計出全部指標（同 K 線圖同一組數式）。"""
    close = close.astype(float)
    out = pd.DataFrame(index=close.index)
    out["close"] = close
    for n in MA_PERIODS:
        out[f"MA{n}"] = close.rolling(n).mean()
    mid = close.rolling(BOLL_PERIOD).mean()
    std = close.rolling(BOLL_PERIOD).std()
    out["BOLL_mid"] = mid
    out["BOLL_upper"] = mid + BOLL_SIGMA * std
    out["BOLL_lower"] = mid - BOLL_SIGMA * std
    band_width = (out["BOLL_upper"] - out["BOLL_lower"]).replace(0.0, np.nan)
    out["pct_b"] = (close - out["BOLL_lower"]) / band_width
    ema_fast = close.ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = close.ewm(span=MACD_SLOW, adjust=False).mean()
    out["DIF"] = ema_fast - ema_slow
    out["DEA"] = out["DIF"].ewm(span=MACD_SIGNAL, adjust=False).mean()
    out["MACD_hist"] = out["DIF"] - out["DEA"]
    return out


def score_signals(close: pd.Series) -> pd.DataFrame:
    """由一日線收市價計出每日三項評分 + 總分 + 強弱標籤。"""
    ind = compute_indicators(close)
    ma = pd.Series(0, index=close.index, dtype=int)
    aligned_up = (
        (ind["MA5"] > ind["MA10"])
        & (ind["MA10"] > ind["MA20"])
        & (ind["MA20"] > ind["MA30"])
        & (ind["MA30"] > ind["MA60"])
        & (ind["close"] > ind["MA120"])
        & (ind["MA250"].isna() | (ind["close"] > ind["MA250"]))
    )
    aligned_down = (
        (ind["MA5"] < ind["MA10"])
        & (ind["MA10"] < ind["MA20"])
        & (ind["MA20"] < ind["MA30"])
        & (ind["MA30"] < ind["MA60"])
        & (ind["close"] < ind["MA120"])
        & (ind["MA250"].isna() | (ind["close"] < ind["MA250"]))
    )
    ma = ma.where(~aligned_up, 1).where(~aligned_down, -1)
    macd = pd.Series(0, index=close.index, dtype=int)
    macd = macd.where(~(ind["DIF"] > ind["DEA"]), 1).where(~(ind["DIF"] < ind["DEA"]), -1)
    boll = pd.Series(0, index=close.index, dtype=int)
    boll = boll.where(~(ind["pct_b"] > 0.8), 1).where(~(ind["pct_b"] < 0.2), -1)
    total = ma + macd + boll
    label = pd.Series("中性", index=close.index, dtype=object)
    label = label.where(~(total >= 2), "強勢").where(~(total <= -2), "弱勢")
    out = ind.copy()
    out["ma_score"] = ma
    out["macd_score"] = macd
    out["boll_score"] = boll
    out["total"] = total
    out["label"] = label
    return out


def _to_daily(prices: pd.DataFrame) -> pd.DataFrame:
    if (
        isinstance(prices.index, pd.DatetimeIndex)
        and len(prices.index) > 0
        and bool(((prices.index.hour != 0) | (prices.index.minute != 0)).any())
    ):
        return prices.resample("D").last().dropna(how="all")
    return prices


def panel_scores(prices: pd.DataFrame) -> pd.DataFrame:
    """成個資產池每日總分（index = 日期，columns = 股票代碼），畀回測過濾用。"""
    if prices.empty:
        return pd.DataFrame(index=prices.index, columns=prices.columns)
    daily = _to_daily(prices)
    return pd.DataFrame(
        {ticker: score_signals(daily[ticker])["total"] for ticker in daily.columns},
        index=daily.index,
    )


def panel_signals(prices: pd.DataFrame) -> dict:
    """成個資產池每隻股票嘅詳細訊號表（畀儀表板用）。"""
    if prices.empty:
        return {}
    daily = _to_daily(prices)
    return {ticker: score_signals(daily[ticker]) for ticker in daily.columns}


def latest_signals(prices: pd.DataFrame) -> pd.DataFrame:
    """每隻股票最新一日嘅訊號摘要（儀表板表格用）。"""
    cols = ["收市價", "MA 評分", "MACD 評分", "BOLL 評分", "%B", "總分", "訊號"]
    if prices.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="股票代碼"))
    daily = _to_daily(prices)
    rows = []
    for ticker in daily.columns:
        close = daily[ticker].dropna()
        if close.empty:
            continue
        s = score_signals(close).iloc[-1]
        rows.append(
            {
                "股票代碼": ticker,
                "收市價": float(s["close"]),
                "MA 評分": int(s["ma_score"]),
                "MACD 評分": int(s["macd_score"]),
                "BOLL 評分": int(s["boll_score"]),
                "%B": float(s["pct_b"]),
                "總分": int(s["total"]),
                "訊號": str(s["label"]),
            }
        )
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="股票代碼"))
    return pd.DataFrame(rows).set_index("股票代碼")


def filtered_weights(weights: pd.Series, scores: pd.DataFrame, date) -> pd.Series | None:
    """趨勢過濾：總分 < FILTER_MIN_SCORE 嘅股票權重歸零，剩低按比例重新分配。

    scores 係每日總分表（panel_scores 回傳嗰種）。date 係再平衡日（可能帶鐘數，
    例如小時線 09:30）：若 date 帶有日內時間，僅使用嚴格早於當日（< day）嘅日線收市分數，
    避免同日日內 look-ahead；日線收市再平衡則沿用 <= day。
    回傳 None 代表冇一隻股票合格（嗰日唔再平衡，維持原有持倉）。
    未有分數嘅日子（指標未計得出）當全部合格，唔會無端端唔買。
    """
    if scores is None or scores.empty:
        return weights
    ts = pd.Timestamp(date)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Hong_Kong").tz_localize(None)
    is_intraday = (ts.hour != 0) or (ts.minute != 0) or (ts.second != 0)
    day = ts.normalize()

    idx = pd.DatetimeIndex(scores.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Hong_Kong").tz_localize(None)
    idx_norm = idx.normalize()
    order = np.argsort(idx_norm.to_numpy())
    sorted_idx = idx_norm[order]
    mask = (sorted_idx < day) if is_intraday else (sorted_idx <= day)
    positions = order[mask]
    if len(positions) == 0:
        return weights
    row = scores.iloc[int(positions[-1])].reindex(weights.index).fillna(0)
    # 合格 = 訊號唔差（總分 >= 0）而且目標權重本身 > 0；
    # 如果合格嗰啲目標權重加埋係 0（例如進取型只揸 3 隻，但嗰日 3 隻全部唔合格），
    # 重新分配會除以零，要當成冇一隻合格處理。
    eligible = (row >= FILTER_MIN_SCORE) & (weights.fillna(0.0) > 0)
    if not bool(eligible.any()):
        return None
    w = weights.where(eligible, 0.0)
    return w / w.sum()
