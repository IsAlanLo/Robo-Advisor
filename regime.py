"""三層跟蹤框架（2026-11-11 新增，使用者提供嘅框架）：均線定方向 → BOLL 定位置 → MACD 定動能。

第一層：均線定方向（每日一個模式，三者互斥）
- 多頭跟蹤：MA5 > MA10 > MA20 > MA60，而且收市價 > MA120、> MA250，
  MA120／MA250 走平或向上（斜率 = 今日 MA − 5 個交易日前 MA，>= 0）。
- 空頭跟蹤：MA5 < MA10 < MA20 < MA60，而且收市價 < MA120、< MA250，
  MA120／MA250 向下或走平（斜率 <= 0）。
- 震盪／觀望：其餘所有情況（均線橫向粘合、互相纏繞）。
- 長 MA 未有數據嗰陣（例如 2022 年初 MA250 未夠 250 日）當通過，唔會因為
  數據唔夠就鎖死個模式。

多週期共振：週線（星期五收市價）同樣方法計模式；週線空頭 + 日線多頭 →
日線當震盪（小週期服從大週期）。月線唔用：回測係每日再平衡，月線方向
變化太慢，而且月線 MA250 冇意義。

第二層：BOLL 定位置（順勢入場／迴避極端點）
- 多頭模式：回踩中軌附近止跌 = 低吸位置；中軌被有效跌破（連續 2 日收於中軌下方）
  且唔收回 = 多頭暫停。
- 空頭模式：反彈至中軌附近受阻 = 弱勢延續；只有連續 2 日收於中軌上方先進入
  「弱勢可能修復」觀察（仍然唔買，只係唔賣）。

第三層：MACD 定動能（過濾假位置）
- 零軸上方金叉／紅柱擴張 = 多頭動能健康；零軸上方死叉 = 動能衰竭，收緊。
- 零軸下方金叉 = 預設只係超跌修復，唔構成做多依據（空頭模式下唔會因此買入）。

風控與出場（分層退出，優先級最高）：
- 連續 2 日收於 MA20 下方 → 離場（波段生命線）；收於 MA60 下方 → 離場
  （中期趨勢最後防線）；收於 MA120／MA250 下方而且斜率向下 → 離場（長期總閘門）。
- MA5／MA10 短線規則唔用：框架入面 MA5（減半）同 MA10（短線離場）係針對
  獨立嘅短線倉位，呢個組合唔分短線／波段／中長期倉位——全部倉位都係同一個
  波段至中期組合。如果將短線規則套落成個倉位，正常回踩嗰兩日跌穿 MA10
  就會成倉離場，變相每日 whipsaw；所以短線出場只適用於短線倉位，呢度唔用。

配合呢個 app 嘅兩個必要改動（使用者決定）：
- **唔做空**：空頭模式只係「不抄底」——唔買、唔加倉，唔會開空倉。
  空頭模式下 BOLL 下軌反彈同零軸下方金叉，預設唔係做多依據。
- **唔揸現金**：空頭／震盪模式唔可以轉做現金；被剔走嘅權重會重新分配去
  合資格嘅股票（總和維持 1）；如果冇一隻股票合格，嗰日就唔再平衡，維持原有持倉。

注意：全部指標都係 trailing window（只用當日及之前嘅數據），訊號唔會有 look-ahead。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import portfolio_optimizer as po
import signals as sg

SLOPE_LOOKBACK = 5  # 斜率 = 今日 MA − 5 個交易日前 MA
MID_BREAK_DAYS = 2  # 中軌有效跌破／站回嘅確認日數
BELOW_MA_DAYS = 2  # MA20 有效跌破嘅確認日數


def _slope(series: pd.Series, lookback: int = SLOPE_LOOKBACK) -> pd.Series:
    """均線斜率（今日 − lookback 日前）；未有數據嗰陣係 NaN。"""
    return series - series.shift(lookback)


def compute_features(close: pd.Series) -> pd.DataFrame:
    """由一日線收市價計出框架需要嘅全部特徵（MA／斜率／BOLL／MACD／連續日數）。"""
    close = close.astype(float).sort_index()
    indicators = sg.compute_indicators(close)
    out = indicators[["close"] + [f"MA{n}" for n in sg.MA_PERIODS]].copy()
    out["slope120"] = _slope(out["MA120"])
    out["slope250"] = _slope(out["MA250"])
    boll_columns = ["BOLL_mid", "BOLL_upper", "BOLL_lower", "pct_b"]
    out[boll_columns] = indicators[boll_columns]
    mid = out["BOLL_mid"]
    macd_columns = ["DIF", "DEA", "MACD_hist"]
    out[macd_columns] = indicators[macd_columns]
    # 連續收於某條線下方嘅日數（用 rolling sum 計，唔使逐日 loop）
    below_ma20 = (close < out["MA20"]).astype(int)
    out["below_MA20_days"] = below_ma20.rolling(BELOW_MA_DAYS).sum()
    below_mid = (close < mid).astype(int)
    out["below_mid_days"] = below_mid.rolling(MID_BREAK_DAYS).sum()
    above_mid = (close > mid).astype(int)
    out["above_mid_days"] = above_mid.rolling(MID_BREAK_DAYS).sum()
    # MACD 零軸上方死叉（今日發生）：DIF 由 DEA 上方跌穿，而且 DIF 仲喺零軸之上
    out["death_cross_above_zero"] = (
        (out["DIF"].shift(1) > out["DEA"].shift(1))
        & (out["DIF"] <= out["DEA"])
        & (out["DIF"] > 0)
    )
    return out


def classify_mode(feat: pd.DataFrame) -> pd.Series:
    """第一層：由特徵計出每日模式（bull / bear / range）。"""
    bull = (
        (feat["MA5"] > feat["MA10"])
        & (feat["MA10"] > feat["MA20"])
        & (feat["MA20"] > feat["MA60"])
        & (feat["close"] > feat["MA120"])
        & (feat["MA250"].isna() | (feat["close"] > feat["MA250"]))
        & (feat["slope120"].isna() | (feat["slope120"] >= 0))
        & (feat["slope250"].isna() | (feat["slope250"] >= 0))
    )
    bear = (
        (feat["MA5"] < feat["MA10"])
        & (feat["MA10"] < feat["MA20"])
        & (feat["MA20"] < feat["MA60"])
        & (feat["close"] < feat["MA120"])
        & (feat["MA250"].isna() | (feat["close"] < feat["MA250"]))
        & (feat["slope120"].isna() | (feat["slope120"] <= 0))
        & (feat["slope250"].isna() | (feat["slope250"] <= 0))
    )
    mode = pd.Series("range", index=feat.index, dtype=object)
    mode = mode.where(~bull, "bull").where(~bear, "bear")
    return mode


def weekly_mode(close: pd.Series) -> pd.Series:
    """週線模式（星期五收市價計），ffill 返去每日 index，做大週期方向閘。"""
    close = close.astype(float).sort_index()
    weekly_close = close.resample("W-FRI").last().dropna()
    if weekly_close.empty:
        return pd.Series("range", index=close.index, dtype=object)
    mode_w = classify_mode(compute_features(weekly_close))
    return mode_w.reindex(close.index, method="ffill").fillna("range")


def daily_actions(close: pd.Series) -> pd.DataFrame:
    """三層框架完整動作表：每日每隻股票一個動作（buy / hold / exit）。

    優先級：分層出場 > 空頭不抄底 > 多頭買入／暫停 > 震盪持有。
    """
    feat = compute_features(close)
    mode = classify_mode(feat)
    mode_w = weekly_mode(close)
    # 小週期服從大週期：週線空頭 + 日線多頭 → 當震盪處理。
    mode = mode.where(~((mode_w == "bear") & (mode == "bull")), "range")

    # --- 分層出場（優先級最高，唔理咩模式都適用）---
    # 注意：MA10 短線離場唔計在內——嗰條係針對獨立短線倉位，見上面文件頭註解。
    exit_rule = (
        (feat["below_MA20_days"] >= BELOW_MA_DAYS)
        | (feat["close"] < feat["MA60"])
        | ((feat["close"] < feat["MA120"]) & (feat["slope120"] < 0))
        | ((feat["close"] < feat["MA250"]) & (feat["slope250"] < 0))
    ).fillna(False)

    # --- MACD 收緊：零軸上方死叉（今日或尋日發生）→ 多頭暫停 ---
    # 用 shift(fill_value=False) 唔用 .shift(1).fillna(False)：bool Series shift 之後會變 object dtype，
    # .fillna 再 downcast 會出 FutureWarning（pandas 3.x 會改行為），fill_value 直接避開 NaN。
    death_recent = feat["death_cross_above_zero"] | feat["death_cross_above_zero"].shift(1, fill_value=False)

    action = pd.Series("hold", index=feat.index, dtype=object)
    # 多頭：買入；但中軌有效跌破 2 日 → 暫停；零軸上方死叉 → 暫停。
    bull_buy = (mode == "bull") & (feat["below_mid_days"] < MID_BREAK_DAYS) & (~death_recent.fillna(False))
    action = action.where(~bull_buy, "buy")
    # 空頭：唔買（不抄底）→ 離場；但連續 2 日收於中軌上方（弱勢修復觀察）→ 持有唔賣。
    bear_repair = (mode == "bear") & (feat["above_mid_days"] >= MID_BREAK_DAYS)
    action = action.where(~bear_repair, "hold")
    bear_exit = (mode == "bear") & (~bear_repair)
    action = action.where(~bear_exit, "exit")
    # 分層出場凌駕一切（包括多頭買入同空頭修復持有）。
    action = action.where(~exit_rule, "exit")

    out = feat.copy()
    out["mode"] = mode
    out["weekly_mode"] = mode_w
    out["action"] = action
    return out


def panel_actions(prices: pd.DataFrame) -> pd.DataFrame:
    """成個資產池每日動作表（index = 日期，columns = 股票代碼），畀回測用。"""
    if prices.empty:
        return pd.DataFrame(index=prices.index, columns=prices.columns)
    return pd.DataFrame(
        {ticker: daily_actions(prices[ticker])["action"] for ticker in prices.columns},
        index=prices.index,
    )


def panel_modes(prices: pd.DataFrame) -> pd.DataFrame:
    """成個資產池每日模式表（index = 日期，columns = 股票代碼），畀儀表板用。"""
    if prices.empty:
        return pd.DataFrame(index=prices.index, columns=prices.columns)
    return pd.DataFrame(
        {ticker: daily_actions(prices[ticker])["mode"] for ticker in prices.columns},
        index=prices.index,
    )


def execution_actions(actions: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """把當日收市計出嘅框架動作滯後 lag 日執行（預設 1 日，避免 look-ahead）。"""
    if lag < 0:
        raise ValueError(f"lag 必須 >= 0：{lag}")
    if actions.empty:
        return actions
    return actions.shift(lag).fillna("buy")


def latest_regime(prices: pd.DataFrame) -> pd.DataFrame:
    """每隻股票最新一日嘅模式 + 動作 + BOLL 位置 + MACD 狀態（儀表板表格用）。"""
    cols = ["收市價", "模式", "週線模式", "動作", "BOLL %B", "MACD DIF", "DIF 喺零軸上"]
    if prices.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="股票代碼"))
    rows = []
    for ticker in prices.columns:
        close = prices[ticker].dropna()
        if close.empty:
            continue
        d = daily_actions(close).iloc[-1]
        rows.append(
            {
                "股票代碼": ticker,
                "收市價": float(d["close"]),
                "模式": {"bull": "多頭跟蹤", "bear": "空頭跟蹤", "range": "震盪觀望"}.get(str(d["mode"]), str(d["mode"])),
                "週線模式": {"bull": "多頭", "bear": "空頭", "range": "震盪"}.get(str(d["weekly_mode"]), str(d["weekly_mode"])),
                "動作": {"buy": "買入／持有", "hold": "持有唔加倉", "exit": "離場／唔買"}.get(str(d["action"]), str(d["action"])),
                "BOLL %B": float(d["pct_b"]),
                "MACD DIF": float(d["DIF"]),
                "DIF 喺零軸上": bool(d["DIF"] > 0),
            }
        )
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="股票代碼"))
    return pd.DataFrame(rows).set_index("股票代碼")


def effective_weights(
    base_weights: pd.Series,
    actions: pd.DataFrame,
    date,
    current_weights: pd.Series,
    max_weight: float | None = None,
) -> pd.Series | None:
    """將三層框架嘅動作轉做再平衡日嘅有效權重。

    - buy → 目標權重；hold → 現有權重（唔郁）；exit → 0（賣出，唔係做空）。
    - 剩低未分配嘅資金（exit 釋放 + hold 冇用晒）會分配去 buy 嗰啲，按目標權重比例分；
      如果嗰日冇 buy，就分配去 hold 嗰啲，按目標權重比例分（只係被動頂上去，唔會主動加倉）。
    - 如果全部都係 exit（冇 buy 又冇 hold），回傳 None：嗰日唔再平衡，維持原有持倉
      （唔可以轉做現金，呢個係使用者「全部資金買股票」嘅規則）。
    - 未有動作數據嘅日子（框架未計得出）當全部 buy，唔會無端端唔買。
    """
    if actions is None or actions.empty:
        return base_weights
    ts = pd.Timestamp(date)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Hong_Kong").tz_localize(None)
    is_intraday = (ts.hour != 0) or (ts.minute != 0) or (ts.second != 0)
    day = ts.normalize()

    idx = pd.DatetimeIndex(actions.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Hong_Kong").tz_localize(None)
    idx_norm = idx.normalize()
    order = np.argsort(idx_norm.to_numpy())
    sorted_idx = idx_norm[order]
    mask = (sorted_idx < day) if is_intraday else (sorted_idx <= day)
    positions = order[mask]
    if len(positions) == 0:
        return base_weights

    row = actions.iloc[int(positions[-1])].reindex(base_weights.index).fillna("buy")
    base = base_weights.fillna(0.0).clip(lower=0.0)
    current = current_weights.reindex(base_weights.index).fillna(0.0).clip(lower=0.0)
    eff = pd.Series(0.0, index=base.index, dtype=float)
    eff[row == "hold"] = current[row == "hold"]
    hold_sum = float(eff.sum())
    if hold_sum > 1.0:
        eff = eff / hold_sum
        remainder = 0.0
    else:
        remainder = max(0.0, 1.0 - hold_sum)

    buy_mask = row == "buy"
    if remainder > 1e-12:
        if bool(buy_mask.any()) and float(base[buy_mask].sum()) > 0:
            eff[buy_mask] = base[buy_mask] / float(base[buy_mask].sum()) * remainder
        else:
            hold_mask = row == "hold"
            if bool(hold_mask.any()) and float(base[hold_mask].sum()) > 0:
                eff[hold_mask] = eff[hold_mask] + remainder * base[hold_mask] / float(base[hold_mask].sum())
            else:
                return None

    if max_weight is not None and float(eff.sum()) > 0:
        active = eff > 0
        eff_cap = max(float(max_weight), 1.0 / max(int(active.sum()), 1))
        capped = po.cap_and_normalise(eff[active].to_numpy(dtype=float), eff_cap)
        eff.loc[active] = capped
    return eff
