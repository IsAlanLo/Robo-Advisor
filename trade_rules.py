"""買賣訊號規則引擎（2026-11-11 新增）：BOLL 布林線 + 葛蘭碧八大法則 + MACD 金叉／死叉。

取代舊版「半手規則」：以前係權重偏離超過半手先落單（固定權重再平衡）；
而家改為訊號觸發——BOLL 穿越同葛蘭碧 MA 規則決定買定賣，目標權重只係用嚟決定買幾多。

指標數式同 signals.py / eda_charts.kline_figure 完全一致（同一組數字）：
- MA：close.rolling(n).mean()，n = 5/10/20/60/120/250（用家指定，唔用 MA30）
- BOLL (20, 2σ)：mid = MA20，std = rolling(20).std()，upper/lower = mid ± 2σ
- MACD (12, 26, 9)：DIF = EMA12 - EMA26，DEA = EMA(DIF, 9)
  （ewm adjust=False，同 K 線圖一樣）
- 金叉：DIF 由下向上穿 DEA；死叉：DIF 由上向下穿 DEA。
  用 MACD 代替 TRIX（用家 2026-11-11 確認），TRIX 唔使另外寫。

BOLL 規則（3.1–3.4，用家原文；3.1 已按用家確認改為突破買入）：
- 突破買入（取代 3.1「穿上軌 = 賣出」；用家 2026-11-11 確認行 4.1/4.2）：
  收市價由下向上穿越上軌，而且 MACD 喺低位（DIF < 0）金叉（5 日內），
  視為進入中長期上升通道 → BUY。
  註：成交量確認做唔到——回測價錢序列只有收市價，冇成交量；用 MACD 金叉做確認。
- 3.2 超賣買入：收市價由上向下穿越下軌 → BUY（乖離過大，預期彈升）。
- 3.3 加碼：收市價由下向上穿越中線 → ADD（可能轉多）。
- 3.4 賣出：收市價由上向下穿越中線 → SELL（可能轉空）。
- 4.3/4.4 係上述規則嘅理由（跌穿中線 + MACD 高位死叉 = 賣出；高位窄幅後跌穿下軌 = 賣出），
  唔另立規則；4.4 同 3.2 有衝突（跌穿下軌究竟係超賣買入定係破位賣出），
  呢度跟 3.2（超賣買入），因為 4.4 要先識別「窄幅橫行 + 通道突然開口向下」，
  回測價錢序列做唔到。

葛蘭碧八大法則（多條 MA 版，2026-11-11 用家要求「每條 MA 各自出訊號再合併」）：
MA5、MA10、MA20、MA60、MA120、MA250 各自用同一套八大法則出一個動作，
再用多數票合併：買入票（BUY + ADD）多過賣出票而且 >= 3 張 → BUY（ADD 票多過純 BUY 票就出 ADD）；
賣出票多過買入票而且 >= 3 張 → SELL；其他情況（打和、買入票唔夠 3 張、大多數 HOLD）→ HOLD。
短線 MA（MA5/MA10）反應快但易假突破，長線 MA（MA120/MA250）反應慢但穩陣，
多數票可以互相抵消單一 MA 嘅假訊號。MA20 仍然係 BOLL 中線，但唔再係唯一參考線。
- 買入：
  - G3.1：MA20 由跌轉平／轉升，而且收市價由下向上穿越 MA20 → BUY。
  - G3.2：MA20 持續上升，收市價一度跌近／跌穿 MA20 後又再企返上面 → BUY。
    （G3.1 + G3.2 合併：收市價由下向上穿越 MA20，而且 MA20 唔係下跌緊 → BUY。）
  - G3.3：收市價喺 MA20 上面，跌近 MA20 但冇穿（收市價守得住），之後再升 → ADD。
    （價錢序列只有收市價，冇日內低位；用「收市價貼近 MA20（1% 內）但守得住，之後再升」做近似。）
  - G3.4：收市價遠低於 MA20（乖離過大，偏離 > 5%），預期彈返去 MA20 → BUY。
- 賣出：
  - G3.5：MA20 升完轉平／轉跌，而且收市價由上向下切穿 MA20 → SELL。
  - G3.6：收市價升穿 MA20 後即刻跌返落去，而且 MA20 持續下跌 → SELL。
    （G3.5 + G3.6 合併：收市價由上向下穿越 MA20，而且 MA20 唔係上升緊 → SELL。）
  - G3.7：收市價喺 MA20 下面，升但升唔到 MA20 就回跌 → SELL。
    （用 3 支 bar  pattern：升一日再跌，個頂仲喺 MA20 下面。）
  - G3.8：收市價直線上升，遠高於 MA20（乖離過大，偏離 > 5%），預期跌返去 MA20 → SELL。
    （同 BOLL 突破買入有衝突：有 MACD 金叉確認嘅突破買入會優先，壓過 G3.8 賣出；
     冇確認嘅純超買先至用 G3.8 賣出。）

合併規則（boll_action + granville_action → combined）：
- BOLL 突破買入（有 MACD 金叉確認）優先，壓過葛蘭碧賣出（包括 G3.8）。
- 其餘：兩邊一致就跟；兩邊衝突（一個 BUY、一個 SELL）就 HOLD（唔落單）；
  得一邊有訊號就跟嗰邊；兩邊都冇就 HOLD。
- ADD 當 BUY 計（加碼即係買入）；回測執行嗰陣 ADD 同 BUY 一樣，都係買到目標權重。

注意：全部指標都係 trailing window（只用當日及之前嘅數據），
所以訊號唔會有 look-ahead。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import regime as rg
import signals as sg

# 用家指定嘅 MA 週期（唔用 MA30）
MA_PERIODS = (5, 10, 20, 60, 120, 250)
# 葛蘭碧參考線：MA20（就係 BOLL 中線）
GRANVILLE_MA = 20
# 趨勢閘預設開關：開咗嗰陣，多頭模式（bull）嗰日嘅 SELL 訊號會改為 HOLD（唔好同趨勢對抗）。
REGIME_GATE_DEFAULT = True
# MA 趨勢用幾多日嚟計斜率
MA_SLOPE_LOOKBACK = 5
# MACD 金叉確認窗口：突破上軌嗰陣，金叉喺過去幾多支 bar 內出現都計
GOLDEN_CROSS_LOOKBACK = 5
# 葛蘭碧 3.4 / 3.8 乖離門檻：收市價偏離 MA20 超過 5%
DEVIATION_THRESHOLD = 0.05
# G3.3「跌近 MA20」：收市價同 MA20 差距細過 1% 當貼近
NEAR_MA_THRESHOLD = 0.01

BUY = "BUY"
SELL = "SELL"
ADD = "ADD"
HOLD = "HOLD"


def compute_trade_indicators(close: pd.Series) -> pd.DataFrame:
    """由一日線收市價計出買賣規則用嘅全部指標（沿用 signals.py 嘅數式）。"""
    ind = sg.compute_indicators(close)
    # MA20 斜率（5 日變化）：> 0 上升，< 0 下跌，= 0 走平
    ma20 = ind["MA20"]
    ind["MA20_slope"] = ma20.diff(MA_SLOPE_LOOKBACK)
    # MACD 金叉／死叉（發生嗰日 = True）
    ind["golden_cross"] = (
        (ind["DIF"].shift(1) <= ind["DEA"].shift(1)) & (ind["DIF"] > ind["DEA"])
    )
    ind["dead_cross"] = (
        (ind["DIF"].shift(1) >= ind["DEA"].shift(1)) & (ind["DIF"] < ind["DEA"])
    )
    # 過去 N 支 bar 內有冇金叉（包括今日）
    ind["golden_cross_recent"] = (
        ind["golden_cross"].rolling(GOLDEN_CROSS_LOOKBACK, min_periods=1).max().fillna(0).astype(bool)
    )
    ind["dead_cross_recent"] = (
        ind["dead_cross"].rolling(GOLDEN_CROSS_LOOKBACK, min_periods=1).max().fillna(0).astype(bool)
    )
    return ind


def _cross_up(series: pd.Series, level: pd.Series) -> pd.Series:
    """收市價由下向上穿越 level（上日 <= level，今日 > level）。"""
    return (series.shift(1) <= level.shift(1)) & (series > level)


def _cross_down(series: pd.Series, level: pd.Series) -> pd.Series:
    """收市價由上向下穿越 level（上日 >= level，今日 < level）。"""
    return (series.shift(1) >= level.shift(1)) & (series < level)


def boll_action(close: pd.Series) -> pd.Series:
    """BOLL 規則：每隻股票每日一個動作（BUY / SELL / ADD / HOLD）。

    按收市價最後落喺邊個區域 + 穿越邊條線嚟定，唔會有衝突：
    - 收市價 > 上軌（穿越上軌 + MACD 低位金叉確認）→ BUY（突破買入，取代舊 3.1）
    - 收市價 < 下軌（穿越下軌）→ BUY（3.2 超賣買入）
    - 下軌 <= 收市價 < 中線（穿越中線向下）→ SELL（3.4）
    - 中線 < 收市價 <= 上軌（穿越中線向上）→ ADD（3.3）
    """
    ind = compute_trade_indicators(close)
    out = pd.Series(HOLD, index=close.index, dtype=object)
    close = close.astype(float)
    upper = ind["BOLL_upper"]
    mid = ind["BOLL_mid"]
    lower = ind["BOLL_lower"]
    # 突破買入：穿越上軌 + MACD 低位金叉確認（5 日內有金叉，而且 DIF < 0）
    breakout_buy = (
        _cross_up(close, upper)
        & ind["golden_cross_recent"]
        & (ind["DIF"] < 0)
    )
    # 超賣買入：穿越下軌
    oversold_buy = _cross_down(close, lower)
    # 加碼：穿越中線向上
    add = _cross_up(close, mid)
    # 賣出：穿越中線向下
    sell = _cross_down(close, mid)
    # 優先次序：突破買入 > 超賣買入 > 加碼 > 賣出（同日唔會同時穿越兩條線，
    # 除非一日之內由上軌跌穿下軌，嗰種極端情況跟超賣買入）。
    out = out.where(~sell, SELL)
    out = out.where(~add, ADD)
    out = out.where(~oversold_buy, BUY)
    out = out.where(~breakout_buy, BUY)
    return out


def granville_action(close: pd.Series, ma_period: int = GRANVILLE_MA) -> pd.Series:
    """葛蘭碧八大法則：每隻股票每日一個動作（BUY / SELL / ADD / HOLD）。

    參考線用 MA{ma_period}（預設 MA20，佢就係 BOLL 中線）。MA 斜率用 5 日變化。
    優先次序：新鮮穿越（G3.5/G3.6 跌穿、G3.1/G3.2 升穿）> 失敗反彈（G3.7）>
    超買（G3.8）> 加碼（G3.3）> 超賣買入（G3.4）。
    原因：G3.4（遠低於 MA 買入）同 G3.5/G3.6（跌穿 MA 賣出）會喺同一日撞——
    一日之內由 MA 上面大跌到遠低於 MA，嗰日係新鮮跌穿，趨勢啱啱轉跌，賣出優先；
    G3.4 買入只適用於已經喺 MA 下面、再跌遠嗰啲日子（等反彈）。
    """
    ind = compute_trade_indicators(close)
    out = pd.Series(HOLD, index=close.index, dtype=object)
    close = close.astype(float)
    ma = ind[f"MA{ma_period}"]
    slope = ma.diff(MA_SLOPE_LOOKBACK)
    # --- 買入 ---
    # G3.1 + G3.2：收市價由下向上穿越 MA，而且 MA 唔係下跌緊（走平或上升）
    cross_up_ma = _cross_up(close, ma)
    buy_cross = cross_up_ma & (slope >= 0)
    # G3.3：收市價喺 MA 上面，貼近 MA（1% 內）守得住，之後再升 → 加碼
    # （冇日內低位數據，用收市價貼近 MA 做近似）
    near_ma = (close - ma).abs() / ma < NEAR_MA_THRESHOLD
    add_bounce = (
        (close.shift(1) > ma.shift(1))
        & near_ma.shift(1, fill_value=False)
        & (close > close.shift(1))
        & (close > ma)
    )
    # G3.4：收市價遠低於 MA（乖離 > 5%）→ 買入（預期彈返去）
    deviation = (ma - close) / ma
    buy_oversold = deviation > DEVIATION_THRESHOLD
    # --- 賣出 ---
    # G3.5 + G3.6：收市價由上向下穿越 MA，而且 MA 唔係上升緊（走平或下跌）
    cross_down_ma = _cross_down(close, ma)
    sell_cross = cross_down_ma & (slope <= 0)
    # G3.7：收市價喺 MA 下面，升一日（個頂仲喺 MA 下面）再跌 → 賣出
    # （個頂要貼近 MA（2% 內）先至算「升唔到」——如果個頂離 MA 好遠，
    # 只係普通波動，唔係失敗反彈，唔應該壓過 G3.4 超賣買入。）
    failed_rally = (
        (close.shift(2) < close.shift(1))
        & (close < close.shift(1))
        & (close.shift(1) < ma.shift(1))
        & ((ma.shift(1) - close.shift(1)) / ma.shift(1) < 0.02)
        & (close < ma)
    )
    # G3.8：收市價遠高於 MA（乖離 > 5%）→ 賣出（預期跌返去）
    sell_overbought = ((close - ma) / ma) > DEVIATION_THRESHOLD
    # 優先次序：賣出信號（穿越／失敗反彈／超買）> 買入穿越 > 加碼 > 超賣買入
    # （同日唔會同時出現穿越上同穿越下；超賣買入同超買賣出互斥。）
    out = out.where(~buy_oversold, BUY)
    out = out.where(~add_bounce, ADD)
    out = out.where(~buy_cross, BUY)
    out = out.where(~sell_overbought, SELL)
    out = out.where(~failed_rally, SELL)
    out = out.where(~sell_cross, SELL)
    return out


def granville_multi_ma_action(close: pd.Series) -> pd.Series:
    """葛蘭碧八大法則（多條 MA 版）：MA5、MA10、MA20、MA60、MA120、MA250
    各自用同一套規則出一個動作，再用多數票合併。

    合併規則（6 條 MA，每條一票；ADD 當 BUY 票計）：
    - 買入票（BUY + ADD）多過賣出票，而且買入票 >= 3 → BUY；
      如果買入票入面 ADD 多過 BUY，就出 ADD（加碼）唔係 BUY。
    - 賣出票多過買入票，而且賣出票 >= 3 → SELL。
    - 其他情況（打和、買入票唔夠 3 張、大多數係 HOLD）→ HOLD。
    短線 MA（MA5/MA10）反應快但易假突破，長線 MA（MA120/MA250）反應慢但穩陣，
    多數票可以互相抵消單一 MA 嘅假訊號。
    """
    per_ma = {p: granville_action(close, ma_period=p) for p in MA_PERIODS}
    frame = pd.DataFrame(per_ma, index=close.index)
    buy_votes = (frame == BUY).sum(axis=1) + (frame == ADD).sum(axis=1)
    sell_votes = (frame == SELL).sum(axis=1)
    add_votes = (frame == ADD).sum(axis=1)
    pure_buy_votes = (frame == BUY).sum(axis=1)
    out = pd.Series(HOLD, index=close.index, dtype=object)
    buy_win = (buy_votes > sell_votes) & (buy_votes >= 3)
    sell_win = (sell_votes > buy_votes) & (sell_votes >= 3)
    # 買入贏嗰陣，ADD 票多過純 BUY 票就出 ADD，否則出 BUY。
    out = out.where(~(buy_win & (add_votes > pure_buy_votes)), ADD)
    out = out.where(~(buy_win & (add_votes <= pure_buy_votes)), BUY)
    out = out.where(~sell_win, SELL)
    return out


def combine_actions(boll: pd.Series, granville: pd.Series) -> pd.Series:
    """合併 BOLL 同葛蘭碧兩個動作：
    - BOLL 突破買入（有 MACD 金叉確認）優先，壓過葛蘭碧賣出。
      （呢度唔能夠由兩個動作本身分得出係咪突破買入，所以 caller 要另外處理；
       呢個函數只做一般合併：一致就跟，衝突就 HOLD，得一邊就跟嗰邊。）
    - ADD 當 BUY 計。
    """
    out = pd.Series(HOLD, index=boll.index, dtype=object)
    b = boll.replace({ADD: BUY})
    g = granville.replace({ADD: BUY})
    agree_buy = (b == BUY) & (g == BUY)
    agree_sell = (b == SELL) & (g == SELL)
    only_boll = (b != HOLD) & (g == HOLD)
    only_gran = (g != HOLD) & (b == HOLD)
    out = out.where(~agree_buy, BUY)
    out = out.where(~agree_sell, SELL)
    out = out.where(~only_boll, boll.where(only_boll, HOLD))
    out = out.where(~only_gran, granville.where(only_gran, HOLD))
    # 衝突（一個 BUY、一個 SELL）→ HOLD（上面已經預設 HOLD，唔使再寫）
    return out


def stock_trade_action(close: pd.Series) -> pd.Series:
    """一隻股票每日嘅最終買賣動作（BOLL + 葛蘭碧合併，BOLL 突破買入優先）。
    葛蘭碧用多條 MA 版：MA5/10/20/60/120/250 各自出訊號再多數票合併。"""
    ind = compute_trade_indicators(close)
    b = boll_action(close)
    g = granville_multi_ma_action(close)
    # BOLL 突破買入優先：穿越上軌 + MACD 低位金叉確認 → BUY，壓過葛蘭碧賣出（包括 G3.8）
    breakout_buy = (
        _cross_up(close.astype(float), ind["BOLL_upper"])
        & ind["golden_cross_recent"]
        & (ind["DIF"] < 0)
    )
    combined = combine_actions(b, g)
    combined = combined.where(~breakout_buy, BUY)
    return combined


def apply_regime_gate(actions: pd.DataFrame, modes: pd.DataFrame) -> pd.DataFrame:
    """趨勢閘（方案 B，2026-11-11 用家要求）：隻股票嗰日處於多頭模式（bull）嗰陣，
    BOLL／葛蘭碧嘅 SELL 訊號改為 HOLD——升勢確認咗就唔好同趨勢對抗，
    均值回歸嘅賣出訊號喺升市多數係錯嘅。BUY／ADD／HOLD 唔受影響。
    模式用 regime.py 嘅 panel_modes（日線 MA 排列 + 週線空頭降級），
    模式同訊號都係用嗰日或之前嘅收市價計，冇 look-ahead。
    """
    return actions.where(~((modes == "bull") & (actions == SELL)), HOLD)


def panel_trade_actions(prices: pd.DataFrame, regime_gate: bool = REGIME_GATE_DEFAULT) -> pd.DataFrame:
    """成個資產池每日買賣動作（index = 日期，columns = 股票代碼）。

    價錢係小時線嗰陣，先重抽樣做日線收市價再計訊號（BOLL / MA / MACD 係日線概念），
    回傳嘅 index 係日線日期；回測嗰陣用日期對返每支 bar。
    regime_gate=True（預設）：多頭模式嗰日嘅 SELL 改為 HOLD（見 apply_regime_gate）。
    """
    if prices.empty:
        return pd.DataFrame(index=prices.index, columns=prices.columns)
    # 小時線 → 日線收市價
    daily = prices
    if len(prices.index) and ((prices.index.hour != 0) | (prices.index.minute != 0)).any():
        daily = prices.resample("D").last().dropna(how="all")
    actions = pd.DataFrame(
        {ticker: stock_trade_action(daily[ticker]) for ticker in daily.columns},
        index=daily.index,
    )
    if regime_gate:
        actions = apply_regime_gate(actions, rg.panel_modes(daily))
    return actions


def latest_trade_rules(prices: pd.DataFrame, regime_gate: bool = REGIME_GATE_DEFAULT) -> pd.DataFrame:
    """儀表板用：每隻股票最新一日嘅 BOLL 動作、葛蘭碧動作（多條 MA 各自出訊號＋合併結果）、
    趨勢模式、最終動作（已套用趨勢閘）、收市價、位置。"""
    rows = []
    modes = rg.panel_modes(prices).iloc[-1] if not prices.empty else pd.Series(dtype=object)
    for ticker in prices.columns:
        close = prices[ticker].dropna()
        if close.empty:
            continue
        ind = compute_trade_indicators(close)
        last = ind.iloc[-1]
        b = boll_action(close).iloc[-1]
        g = granville_multi_ma_action(close).iloc[-1]
        final = stock_trade_action(close).iloc[-1]
        mode = str(modes.get(ticker, "range"))
        if regime_gate and mode == "bull" and final == SELL:
            final = HOLD
        per_ma = {p: granville_action(close, ma_period=p).iloc[-1] for p in MA_PERIODS}
        row = {
            "ticker": ticker,
            "close": float(last["close"]),
            "BOLL_upper": float(last["BOLL_upper"]),
            "BOLL_mid": float(last["BOLL_mid"]),
            "BOLL_lower": float(last["BOLL_lower"]),
            "%B": float(last["pct_b"]),
            "MA20": float(last["MA20"]),
            "DIF": float(last["DIF"]),
            "DEA": float(last["DEA"]),
            "BOLL": b,
            "Granville": g,
            "模式": mode,
            "動作": final,
        }
        for p in MA_PERIODS:
            row[f"MA{p}訊號"] = per_ma[p]
        rows.append(row)
    return pd.DataFrame(rows)
