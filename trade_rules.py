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
  **而且當日成交量 > 20 日均量**（2026-11-12 新增：量價配合，冇量嘅突破當假突破忽略），
  視為進入中長期上升通道 → **STRONG_BUY**（回測可以超配 1.15 倍目標權重）。
  註：成交量來自 `data/volume_2020_2025.json`（由 `download_data.py` 下載）；
  冇成交量數據時（檔案缺失／離線 mock）自動跳過量能條件，退化成舊行為。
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
- BOLL 突破買入（有 MACD 金叉 + 量能確認）優先，壓過葛蘭碧賣出（包括 G3.8）。
- 其餘：兩邊一致就跟；兩邊衝突（一個 BUY、一個 SELL）就 HOLD（唔落單）；
  得一邊有訊號就跟嗰邊；兩邊都冇就 HOLD。
- ADD 當 BUY 計（加碼即係買入）。

市場狀態路由（2026-11-12 新增，`panel_trade_actions(regime_gate=True)` 預設開啟）：
- **bull（多頭／單邊升市）**：SELL 訊號改為 HOLD——升勢確認咗就唔好同趨勢對抗。
- **range（震盪市）**：**忽略葛蘭碧 MA 穿越訊號**（震盪市周圍穿越 MA，最易被雙巴），
  只保留 BOLL 的低買高賣訊號（突破上軌 STRONG_BUY／跌穿下軌 BUY／穿中線 ADD／穿中線 SELL）。
- **bear（空頭）**：照舊正常合併（葛蘭碧同 BOLL 都要睇）。

執行層（`backtest_utils._trade_on_signal`，2026-11-12 更新）：
- **STRONG_BUY** → 買到 `目標權重 × 1.15`（容許短暫超配強勢股）。
- **BUY / ADD** → 買到目標權重。
- **SELL** → **減碼 50%**（唔再一次清倉；整手向下取整，唔夠一手就賣一手），
  保留一半倉位應對洗盤。
- **HOLD** → 唔郁。

注意：全部指標都係 trailing window（只用當日及之前嘅數據），
所以訊號唔會有 look-ahead。
"""

from __future__ import annotations

from typing import Optional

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
STRONG_BUY = "STRONG_BUY"   # BOLL 突破上軌 + MACD 低位金叉 + 量能確認（強買，可超配）
SELL = "SELL"
ADD = "ADD"
HOLD = "HOLD"
# 量能確認：突破當日成交量要大過 20 日均量
VOLUME_MA_WINDOW = 20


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


def _volume_confirmed(volume: "pd.Series | None", index: pd.Index) -> "pd.Series | None":
    """量能確認：當日成交量 > 20 日均量（同日及之前計，唔含未來）。

    冇成交量數據（None／空／全 NaN）就回傳 None，代表「唔做量能過濾」，
    呼叫方要當成「全部通過」，令舊數據／離線情境可以照跑。
    """
    if volume is None:
        return None
    vol = pd.Series(volume).astype(float).reindex(index)
    if vol.notna().sum() < VOLUME_MA_WINDOW:
        return None
    vol = vol.ffill()
    vol_ma = vol.rolling(VOLUME_MA_WINDOW, min_periods=VOLUME_MA_WINDOW).mean()
    return (vol > vol_ma).fillna(False)


def _breakout_buy_mask(
    close: pd.Series,
    ind: pd.DataFrame,
    volume: "pd.Series | None" = None,
) -> pd.Series:
    """BOLL 突破買入（強買）的判定 mask：穿越上軌 + MACD 低位金叉 + 量能確認。

    量能條件（2026-11-12 新增）：突破當日成交量必須大過 20 日均量；
    冇量能配合就當成「假突破」，唔出訊號（原本會當普通 BUY）。
    冇成交量數據時自動跳過量能條件，維持舊行為。
    """
    mask = (
        _cross_up(close.astype(float), ind["BOLL_upper"])
        & ind["golden_cross_recent"]
        & (ind["DIF"] < 0)
    )
    confirmed = _volume_confirmed(volume, close.index)
    if confirmed is not None:
        mask = mask & confirmed
    return mask


def _is_intraday_index(index: pd.Index) -> bool:
    """Return True if a DatetimeIndex has any non-midnight timestamps."""
    return isinstance(index, pd.DatetimeIndex) and len(index) > 0 and bool(
        ((index.hour != 0) | (index.minute != 0)).any()
    )


def _to_daily_prices_and_volume(
    prices: pd.DataFrame,
    volume: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Resample intraday prices (and intraday volume if applicable) to daily closes without zero-filling missing dates."""
    daily = prices.resample("D").last().dropna(how="all") if _is_intraday_index(prices.index) else prices
    volume_daily: Optional[pd.DataFrame] = None
    if volume is not None and not volume.empty:
        volume_daily = volume.reindex(columns=daily.columns)
        if _is_intraday_index(volume_daily.index):
            volume_daily = volume_daily.resample("D").sum(min_count=1).reindex(daily.index)
        else:
            volume_daily = volume_daily.reindex(daily.index)
    return daily, volume_daily


def boll_action(
    close: pd.Series,
    volume: "pd.Series | None" = None,
    ind: "pd.DataFrame | None" = None,
) -> pd.Series:
    """BOLL 規則：每隻股票每日一個動作（BUY / SELL / ADD / HOLD）。

    按收市價最後落喺邊個區域 + 穿越邊條線嚟定，唔會有衝突：
    - 收市價 > 上軌（穿越上軌 + MACD 低位金叉確認 + 量能確認）→ BUY（突破買入，取代舊 3.1）
    - 收市價 < 下軌（穿越下軌）→ BUY（3.2 超賣買入）
    - 下軌 <= 收市價 < 中線（穿越中線向下）→ SELL（3.4）
    - 中線 < 收市價 <= 上軌（穿越中線向上）→ ADD（3.3）
    """
    if ind is None:
        ind = compute_trade_indicators(close)
    out = pd.Series(HOLD, index=close.index, dtype=object)
    close = close.astype(float)
    mid = ind["BOLL_mid"]
    lower = ind["BOLL_lower"]
    # 突破買入：穿越上軌 + MACD 低位金叉確認 + 量能確認（volume=None 時跳過量能條件）
    breakout_buy = _breakout_buy_mask(close, ind, volume)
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


def _granville_rules(
    close: pd.Series,
    ma_period: int,
    ind: "pd.DataFrame | None" = None,
) -> list[tuple[pd.Series, str, str]]:
    """共用葛蘭碧條件、動作及名稱，按低至高優先次序排列。"""
    if ind is None:
        ind = compute_trade_indicators(close)
    close = close.astype(float)
    ma_col = f"MA{ma_period}"
    ma = ind[ma_col] if ma_col in ind.columns else close.rolling(ma_period).mean()
    ma_safe = ma.replace(0.0, np.nan)
    ma_prev_safe = ma_safe.shift(1)
    slope = ma.diff(MA_SLOPE_LOOKBACK)
    # --- 買入 ---
    # G3.1 + G3.2：收市價由下向上穿越 MA，而且 MA 唔係下跌緊（走平或上升）
    cross_up_ma = _cross_up(close, ma)
    buy_cross = cross_up_ma & (slope >= 0)
    # G3.3：收市價喺 MA 上面，貼近 MA（1% 內）守得住，之後再升 → 加碼
    # （冇日內低位數據，用收市價貼近 MA 做近似）
    near_ma = (close - ma).abs() / ma_safe < NEAR_MA_THRESHOLD
    add_bounce = (
        (close.shift(1) > ma.shift(1))
        & near_ma.shift(1, fill_value=False)
        & (close > close.shift(1))
        & (close > ma)
    )
    # G3.4：收市價遠低於 MA（乖離 > 5%）→ 買入（預期彈返去）
    deviation = (ma - close) / ma_safe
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
        & ((ma.shift(1) - close.shift(1)) / ma_prev_safe < 0.02)
        & (close < ma)
    )
    # G3.8：收市價遠高於 MA（乖離 > 5%）→ 賣出（預期跌返去）
    sell_overbought = ((close - ma) / ma_safe) > DEVIATION_THRESHOLD
    # 優先次序（低 → 高）：G3.4 超賣 < G3.3 加碼 < G3.8 超買 < G3.7 失敗反彈 < G3.1/3.2 升穿 < G3.5/3.6 跌穿
    return [
        (buy_oversold, BUY, f"遠低於 MA{ma_period}"),
        (add_bounce, ADD, f"貼近 MA{ma_period} 回升"),
        (sell_overbought, SELL, f"遠高於 MA{ma_period}"),
        (failed_rally, SELL, f"升唔到 MA{ma_period}"),
        (buy_cross, BUY, f"上穿 MA{ma_period}"),
        (sell_cross, SELL, f"跌穿 MA{ma_period}"),
    ]


def granville_action(
    close: pd.Series,
    ma_period: int = GRANVILLE_MA,
    ind: "pd.DataFrame | None" = None,
) -> pd.Series:
    """葛蘭碧八大法則：每隻股票每日一個動作（BUY / SELL / ADD / HOLD）。

    參考線用 MA{ma_period}（預設 MA20，佢就係 BOLL 中線）。MA 斜率用 5 日變化。
    優先次序：新鮮穿越（G3.5/G3.6 跌穿、G3.1/G3.2 升穿）> 失敗反彈（G3.7）>
    超買（G3.8）> 加碼（G3.3）> 超賣買入（G3.4）。
    原因：G3.4（遠低於 MA 買入）同 G3.5/G3.6（跌穿 MA 賣出）會喺同一日撞——
    一日之內由 MA 上面大跌到遠低於 MA，嗰日係新鮮跌穿，趨勢啱啱轉跌，賣出優先；
    G3.4 買入只適用於已經喺 MA 下面、再跌遠嗰啲日子（等反彈）。
    """
    out = pd.Series(HOLD, index=close.index, dtype=object)
    for mask, action, _ in _granville_rules(close, ma_period, ind=ind):
        out = out.where(~mask, action)
    return out


def granville_multi_ma_action(
    close: pd.Series,
    ind: "pd.DataFrame | None" = None,
    per_ma: "dict[int, pd.Series] | None" = None,
) -> pd.Series:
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
    if per_ma is None:
        if ind is None:
            ind = compute_trade_indicators(close)
        per_ma = {p: granville_action(close, ma_period=p, ind=ind) for p in MA_PERIODS}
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


def _granville_rule_names(
    close: pd.Series,
    ma_period: int = GRANVILLE_MA,
    ind: "pd.DataFrame | None" = None,
) -> pd.Series:
    """以交易動作共用的條件及優先次序產生葛蘭碧原因文字。"""
    out = pd.Series("", index=close.index, dtype=object)
    for mask, _, name in _granville_rules(close, ma_period, ind=ind):
        out = out.where(~mask, name)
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


def stock_trade_action(
    close: pd.Series,
    volume: "pd.Series | None" = None,
    mode: "pd.Series | None" = None,
    ind: "pd.DataFrame | None" = None,
) -> pd.Series:
    """一隻股票每日嘅最終買賣動作（BOLL + 葛蘭碧合併 + 市場狀態路由）。

    葛蘭碧用多條 MA 版：MA5/10/20/60/120/250 各自出訊號再多數票合併。

    Parameters
    ----------
    close : pd.Series
        收市價。
    volume : pd.Series, optional
        成交量。提供嘅話，BOLL 突破上軌要做量能確認（當日量 > 20 日均量），通過先升格 STRONG_BUY；
        唔提供就唔做量能過濾，突破買入維持普通 BUY。
    mode : pd.Series, optional
        每日市場模式（bull / bear / range，由 `regime.panel_modes` 出）。
        提供嘅話會做 **市場狀態路由**：
        - range（震盪市）：忽略葛蘭碧 MA 穿越訊號（震盪市最易被雙巴），
          只保留 BOLL 的低買高賣訊號；
        - bull / bear：照舊正常合併。
        `bull` 之下嘅 SELL → HOLD 仍然由 `apply_regime_gate` 喺 panel 層處理。

    回傳值：BUY / STRONG_BUY / SELL / ADD / HOLD
    """
    if ind is None:
        ind = compute_trade_indicators(close)
    boll = boll_action(close, volume=volume, ind=ind)
    granville = granville_multi_ma_action(close, ind=ind)
    breakout_buy = _breakout_buy_mask(close, ind, volume)
    vol_checked = _volume_confirmed(volume, close.index) is not None

    combined = combine_actions(boll, granville)

    # 市場狀態路由（2026-11-12 新增）：震盪市只信 BOLL，唔跟葛蘭碧 MA 穿越。
    if mode is not None:
        mode_series = pd.Series(mode).reindex(close.index).ffill()
        is_range = (mode_series == "range").fillna(False)
        combined = combined.where(~is_range, boll)

    # 突破買入優先，壓過葛蘭碧賣出（包括 G3.8）；有量能確認先升格為 STRONG_BUY，冇成交量維持普通 BUY。
    combined = combined.where(~breakout_buy, STRONG_BUY if vol_checked else BUY)
    return combined


def apply_regime_gate(actions: pd.DataFrame, modes: pd.DataFrame) -> pd.DataFrame:
    """趨勢閘（方案 B，2026-11-11 用家要求）：隻股票嗰日處於多頭模式（bull）嗰陣，
    BOLL／葛蘭碧嘅 SELL 訊號改為 HOLD——升勢確認咗就唔好同趨勢對抗，
    均值回歸嘅賣出訊號喺升市多數係錯嘅。BUY／ADD／HOLD 唔受影響。
    模式用 regime.py 嘅 panel_modes（日線 MA 排列 + 週線空頭降級），
    模式同訊號都係用嗰日或之前嘅收市價計，冇 look-ahead。
    """
    return actions.where(~((modes == "bull") & (actions == SELL)), HOLD)


def panel_trade_actions(
    prices: pd.DataFrame,
    volume: Optional[pd.DataFrame] = None,
    regime_gate: bool = REGIME_GATE_DEFAULT,
) -> pd.DataFrame:
    """成個資產池每日買賣動作（index = 日期，columns = 股票代碼）。

    價錢係小時線嗰陣，先重抽樣做日線收市價再計訊號（BOLL / MA / MACD 係日線概念），
    回傳嘅 index 係日線日期；回測嗰陣用日期對返每支 bar。

    Parameters
    ----------
    volume : pd.DataFrame, optional
        成交量（index = 日期，columns = 股票代碼）。提供嘅話：
        - BOLL 突破上軌買入要「當日量 > 20 日均量」先算數，否則當假突破忽略；
        - 通過量能確認嘅突破買入會標記為 `STRONG_BUY`（回測可以超配 1.15 倍目標權重）。
        唔提供就維持舊行為（唔做量能過濾，突破買入當普通 BUY）。
    regime_gate : bool
        True（預設）時做兩層市場狀態處理：
        - bull（多頭）：SELL → HOLD（唔同趨勢對抗）；
        - range（震盪）：忽略葛蘭碧 MA 穿越，只保留 BOLL 訊號（避免被雙巴）。
        兩者都只改「合併後嘅動作」，冇 look-ahead。
    """
    if prices.empty:
        return pd.DataFrame(index=prices.index, columns=prices.columns)
    daily, volume_daily = _to_daily_prices_and_volume(prices, volume)
    modes = rg.panel_modes(daily) if regime_gate else None

    actions = pd.DataFrame(
        {
            ticker: stock_trade_action(
                daily[ticker],
                volume=volume_daily[ticker] if volume_daily is not None else None,
                mode=modes[ticker] if modes is not None else None,
            )
            for ticker in daily.columns
        },
        index=daily.index,
    )
    # 多頭模式：SELL → HOLD（BUY / STRONG_BUY / ADD / HOLD 不受影響）
    if regime_gate and modes is not None:
        actions = apply_regime_gate(actions, modes)
    return actions


def _stock_trade_reason(
    close: pd.Series,
    volume: "pd.Series | None" = None,
    mode: "pd.Series | None" = None,
    regime_gate: bool = REGIME_GATE_DEFAULT,
) -> pd.Series:
    """一隻股票每日買賣原因（一句中文），同 stock_trade_action 對齊。
    HOLD 嗰日係空字串（冇交易，唔使解釋）。
    組成：BOLL 子規則（突破上軌／跌穿下軌／穿中軌）＋ 葛蘭碧投票
    （幾票買入 vs 幾票賣出，邊條 MA 上穿／跌穿，例如「上穿 MA250」）。
    最終動作本身用返 stock_trade_action 計（保證原因對得上動作），
    呢度只係將觸發嗰條規則翻譯做文字。"""
    ind = compute_trade_indicators(close)
    # 最終動作（用返同一組函數 + 共用 ind，保證原因對得上動作又唔重複計指標）
    final = stock_trade_action(close, volume=volume, mode=mode, ind=ind)
    mode_s = pd.Series(mode).reindex(close.index).ffill() if mode is not None else None
    if regime_gate and mode_s is not None:
        final = final.where(~((mode_s == "bull") & (final == SELL)), HOLD)
    is_range = (
        (mode_s == "range").fillna(False)
        if mode_s is not None
        else pd.Series(False, index=close.index)
    )

    # --- BOLL 子規則原因（優先次序同 boll_action 一致：突破 > 超賣 > 加碼 > 賣出）---
    close_f = close.astype(float)
    breakout = _breakout_buy_mask(close_f, ind, volume)
    oversold = _cross_down(close_f, ind["BOLL_lower"])
    add = _cross_up(close_f, ind["BOLL_mid"])
    sell = _cross_down(close_f, ind["BOLL_mid"])
    vol_checked = _volume_confirmed(volume, close.index) is not None
    boll_reason = pd.Series("", index=close.index, dtype=object)
    boll_reason = boll_reason.where(~sell, "收市價跌穿 BOLL 中軌")
    boll_reason = boll_reason.where(~add, "收市價上穿 BOLL 中軌（加碼）")
    boll_reason = boll_reason.where(~oversold, "收市價跌穿 BOLL 下軌（超賣買入）")
    _breakout_txt = (
        "BOLL 突破上軌＋MACD 低位金叉＋量能確認（當日量＞20 日均量）"
        if vol_checked
        else "BOLL 突破上軌＋MACD 低位金叉"
    )
    boll_reason = boll_reason.where(~breakout, _breakout_txt)

    # --- 葛蘭碧投票原因（一次計晒每條 MA 嘅動作同規則名，用 NumPy 陣列組裝避免 .loc 迴圈）---
    per_ma_act: dict[int, pd.Series] = {}
    per_ma_name: dict[int, pd.Series] = {}
    for p in MA_PERIODS:
        act_s = pd.Series(HOLD, index=close.index, dtype=object)
        name_s = pd.Series("", index=close.index, dtype=object)
        for mask, action, name in _granville_rules(close, p, ind=ind):
            act_s = act_s.where(~mask, action)
            name_s = name_s.where(~mask, name)
        per_ma_act[p] = act_s
        per_ma_name[p] = name_s

    frame = pd.DataFrame(per_ma_act, index=close.index)
    buy_votes_arr = ((frame == BUY).sum(axis=1) + (frame == ADD).sum(axis=1)).to_numpy()
    sell_votes_arr = (frame == SELL).sum(axis=1).to_numpy()
    gran_act_arr = granville_multi_ma_action(close, ind=ind, per_ma=per_ma_act).to_numpy()
    per_ma_act_arr = {p: per_ma_act[p].to_numpy() for p in MA_PERIODS}
    per_ma_name_arr = {p: per_ma_name[p].to_numpy() for p in MA_PERIODS}

    final_arr = final.to_numpy()
    boll_reason_arr = boll_reason.to_numpy()
    is_range_arr = is_range.to_numpy(dtype=bool)
    out_arr = [""] * len(close.index)

    for i, f in enumerate(final_arr):
        if f == HOLD:
            continue
        if f == STRONG_BUY:
            out_arr[i] = boll_reason_arr[i]
            continue
        br = boll_reason_arr[i]
        gr = ""
        if not is_range_arr[i]:
            ga = gran_act_arr[i]
            if ga in (BUY, ADD):
                parts = [
                    per_ma_name_arr[p][i]
                    for p in MA_PERIODS
                    if per_ma_act_arr[p][i] in (BUY, ADD) and per_ma_name_arr[p][i]
                ]
                gr = f"葛蘭碧 {int(buy_votes_arr[i])} 票買入 vs {int(sell_votes_arr[i])} 票賣出（{'、'.join(parts)}）"
            elif ga == SELL:
                parts = [
                    per_ma_name_arr[p][i]
                    for p in MA_PERIODS
                    if per_ma_act_arr[p][i] == SELL and per_ma_name_arr[p][i]
                ]
                gr = f"葛蘭碧 {int(sell_votes_arr[i])} 票賣出 vs {int(buy_votes_arr[i])} 票買入（{'、'.join(parts)}）"
        out_arr[i] = f"{br}；{gr}" if (br and gr) else (br or gr)

    return pd.Series(out_arr, index=close.index, dtype=object)


def panel_trade_reasons(
    prices: pd.DataFrame,
    volume: Optional[pd.DataFrame] = None,
    regime_gate: bool = REGIME_GATE_DEFAULT,
) -> pd.DataFrame:
    """成個資產池每日買賣原因（index = 日期，columns = 股票代碼），
    同 panel_trade_actions 對齊（同一組規則、同一日線重抽樣、同一成交量對齊、
    同一市場狀態路由）。每格係一句中文原因，解釋嗰日點解出
    BUY / STRONG_BUY / SELL / ADD；HOLD 嗰格係空字串（冇交易，唔使解釋）。
    用途：K 線圖撳 B／S 標記嗰陣顯示買賣原因（click 先出，唔係 hover tooltip）。
    注意：原因對應嘅係訊號日（收市計出嗰日）；回測執行滯後一日，
    app.py 會將原因同 actions 一齊 shift(1)，先至對得上交易日。"""
    if prices.empty:
        return pd.DataFrame(index=prices.index, columns=prices.columns)
    daily, volume_daily = _to_daily_prices_and_volume(prices, volume)
    modes = rg.panel_modes(daily) if regime_gate else None

    reasons = pd.DataFrame(
        {
            ticker: _stock_trade_reason(
                daily[ticker],
                volume=volume_daily[ticker] if volume_daily is not None else None,
                mode=modes[ticker] if modes is not None else None,
                regime_gate=regime_gate,
            )
            for ticker in daily.columns
        },
        index=daily.index,
    )
    return reasons


def execution_actions(actions: pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """把「t 日收市計出嘅訊號」延後到 t+lag 日先執行（預設延後 1 日）。

    為何要延後：訊號用**當日收市價**計（MA20／BOLL／MACD 都要收市價），
    但回測係按小時 bar 落單——如果同一日 09:30 就用當日 16:00 收市價算出嘅訊號買賣，
    等於偷睇未來（look-ahead bias）。延後一日之後，任何時段落單所用嘅資訊都已经確定。

    回傳：同 index 的動作表，前 lag 行填 HOLD。
    """
    if lag < 0:
        raise ValueError(f"lag 必須 >= 0，不可使用負數造成 look-ahead bias：{lag}")
    if actions.empty:
        return actions
    return actions.shift(lag).fillna(HOLD)


def latest_trade_rules(
    prices: pd.DataFrame,
    volume: Optional[pd.DataFrame] = None,
    regime_gate: bool = REGIME_GATE_DEFAULT,
) -> pd.DataFrame:
    """儀表板用：每隻股票最新一日嘅 BOLL 動作、葛蘭碧動作（多條 MA 各自出訊號＋合併結果）、
    趨勢模式、最終動作（已套用市場狀態路由）、收市價、位置。"""
    if prices.empty:
        return pd.DataFrame()
    daily, volume_daily = _to_daily_prices_and_volume(prices, volume)
    rows = []
    modes_all = rg.panel_modes(daily) if not daily.empty else pd.DataFrame()
    for ticker in daily.columns:
        close = daily[ticker].dropna()
        if close.empty:
            continue
        ind = compute_trade_indicators(close)
        last = ind.iloc[-1]
        last_index = close.index[-1]
        vol_series = (
            volume_daily[ticker].reindex(close.index)
            if (volume_daily is not None and ticker in volume_daily.columns)
            else None
        )
        mode_series = (
            modes_all[ticker].reindex(close.index).ffill()
            if (not modes_all.empty and ticker in modes_all.columns)
            else None
        )
        mode_at_last = (
            str(mode_series.loc[last_index])
            if (mode_series is not None and pd.notna(mode_series.loc[last_index]))
            else "range"
        )
        per_ma_series = {p: granville_action(close, ma_period=p, ind=ind) for p in MA_PERIODS}
        b = boll_action(close, volume=vol_series, ind=ind).loc[last_index]
        g = granville_multi_ma_action(close, ind=ind, per_ma=per_ma_series).loc[last_index]
        final = stock_trade_action(
            close,
            volume=vol_series,
            mode=mode_series if regime_gate else None,
            ind=ind,
        ).loc[last_index]
        if regime_gate and mode_at_last == "bull" and final == SELL:
            final = HOLD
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
            "模式": mode_at_last,
            "動作": final,
        }
        for p in MA_PERIODS:
            row[f"MA{p}訊號"] = per_ma_series[p].loc[last_index]
        rows.append(row)
    return pd.DataFrame(rows)
