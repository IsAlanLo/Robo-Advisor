"""買賣規則驗收（`trade_rules.py`：BOLL + 葛蘭碧 + MACD 金叉／死叉）。

用法：python check_trade_rules.py [--mock]
- --mock：用模擬數據（唔使上網），CI / 離線都跑得。
- 唔加 --mock：用 data/*.json（要先跑 download_data.py）。

檢查項目：
1. BOLL 穿越：穿越下軌 → BUY；穿越中線向上 → ADD；穿越中線向下 → SELL；
   穿越上軌 + MACD 低位金叉 + 量能確認（當日量 > 20 日均量）→ STRONG_BUY（突破買入，取代舊 3.1 賣出）。
2. 葛蘭碧：穿越 MA20（MA 唔跌）→ BUY；貼近 MA20 守得住再升 → ADD；
   遠低於 MA20（> 5%）→ BUY；穿越 MA20 向下（MA 唔升）→ SELL；
   MA20 下面反彈失敗 → SELL；遠高於 MA20（> 5%）→ SELL。
3. 合併：兩邊一致就跟；衝突就 HOLD；突破買入優先，壓過葛蘭碧賣出。
4. 無 look-ahead：截短數據重計， overlapping 嗰段動作唔變。
5. 訊號回測：BUY/ADD 買到目標權重、STRONG_BUY 超配 1.15 倍、SELL 減碼 50%（唔再清倉）、
   HOLD 唔郁；交易原因係 SIGNAL_*；唔用半手門檻；整手同檔位價照舊。
   執行層：訊號滯後一日執行（t 日收市計出、t+1 日先落單）；同一隻股票同一交易日只執行一次動作。
6. 預設關閉等價：唔傳 trade_actions 就係原本嘅固定權重回測（半手規則）。
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import backtest_utils as bt
import data_utils as du
import portfolio_optimizer as po
import risk_profile as rp
import trade_rules as tr

PASSED = 0
FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"  PASS {name}")
    else:
        FAILED += 1
        print(f"  FAIL {name} {detail}")


def _synthetic_close() -> pd.Series:
    """一段人工收市價：有齊穿越上軌／下軌／中線、MA20 穿越、超買超賣嘅走勢。"""
    rng = np.random.default_rng(7)
    n = 300
    dates = pd.bdate_range("2024-01-02", periods=n)
    # 升 → 跌穿中線 → 跌穿下軌 → 彈返上中線 → 再升穿上軌
    px = np.empty(n)
    px[0] = 10.0
    drift = np.concatenate([
        np.full(60, 0.004),    # 升
        np.full(40, -0.006),   # 跌穿中線
        np.full(30, -0.010),   # 跌穿下軌
        np.full(50, 0.006),    # 彈返
        np.full(60, 0.008),    # 再升穿上軌
        np.full(60, -0.002),   # 橫行
    ])
    noise = rng.normal(0, 0.004, n)
    for i in range(1, n):
        px[i] = px[i - 1] * (1 + drift[i - 1] + noise[i])
    return pd.Series(px, index=dates)


def _cost_and_cap_checks(prices: pd.DataFrame, res, label: str = "") -> None:
    """point-in-time 手數、STRONG_BUY 超配封頂（mock 同真數據兩邊都跑）。

    呢兩組檢查同資料來源無關（手數時間表、超配封頂都係程式規則），
    所以 mock 同真數據都要跑。
    """
    # ------------------------------------------------------------------
    # 5) point-in-time 手數（2026-11-16 新增）
    # ------------------------------------------------------------------
    print("\n== point-in-time 手數 ==")
    check("1211.HK 2025-09-18 手數 = 500（改動前）", du.lot_size("1211.HK", "2025-09-18") == 500,
          f"{du.lot_size('1211.HK', '2025-09-18')}")
    check("1211.HK 2025-09-19 手數 = 100（改動當日生效）", du.lot_size("1211.HK", "2025-09-19") == 100,
          f"{du.lot_size('1211.HK', '2025-09-19')}")
    check("0823.HK 2019-12-31 手數 = 500（改動前）", du.lot_size("0823.HK", "2019-12-31") == 500,
          f"{du.lot_size('0823.HK', '2019-12-31')}")
    check("0823.HK 2020-01-02 手數 = 100（改動當日生效）", du.lot_size("0823.HK", "2020-01-02") == 100,
          f"{du.lot_size('0823.HK', '2020-01-02')}")
    check("lot_size 冇 on_date = 最新值（向後兼容）", du.lot_size("1211.HK") == 100)
    if not res.trade_records.empty:
        _bad = [(_t, int(_s), du.lot_size(_t, _d))
                for _d, _t, _s in zip(res.trade_records["date"], res.trade_records["ticker"],
                                      res.trade_records["shares"])
                if int(_s) % du.lot_size(_t, _d) != 0]
        check("真實交易全部符合成交當日手數", not _bad, f"違規 {len(_bad)} 筆")
        # 手數改動嘅方向：三個改動全部係「縮細」，所以舊手數一定係新手數嘅整數倍。
        # 呢個係舊版對照永遠搵唔到違規嘅根因（500 = 5x100、4000 = 4x1000）。
        _shrinks = [(tk, s[0][1], s[1][1]) for tk, s in du.LOT_SIZE_SCHEDULE.items() if len(s) > 1]
        check("手數改動全部係縮細（舊手數係新手數倍數）→ 舊寫法回溯必然漏掉",
              all(old > new and old % new == 0 for _tk, old, new in _shrinks),
              "; ".join(f"{tk} {old}->{new}" for tk, old, new in _shrinks))

        # A) 決定性測試：唔靠回測數據，直接證明 lot_size() 同 LOT_SIZES 喺改動日前唔同值。
        # 只要呢兩者有一日唔同，用 LOT_SIZES 回溯就會用錯手數。
        _pit_pre = du.lot_size("1211.HK", "2025-09-18")
        _pit_post = du.lot_size("1211.HK", "2025-09-19")
        _latest = du.LOT_SIZES.get("1211.HK", 1)
        check("2025-09-18 前一手 ≠ 最新一手（舊寫法會用錯手數）",
              _pit_pre != _latest and _pit_post == _latest,
              f"pit_pre={_pit_pre} pit_post={_pit_post} latest={_latest}")

        # B) 構造測試（唔靠回測數據，mock / 真數據結果一樣）。
        #
        # 造一筆「舊寫法會產生」嘅成交：1211.HK 喺 2025-09-18（當時一手 500 股）買 100 股。
        # 呢筆用 point-in-time 手數審一定捉到（100 % 500 ≠ 0），用最新手數審一定漏
        # （LOT_SIZES["1211.HK"] = 100，100 % 100 = 0）—— 呢個就係 look-ahead 本體。
        #
        # 為何唔用真實回測做反向證明：mock 數據跑出嚟係 0 筆違規（29 筆成交），
        # 真數據係 9 筆（231 筆成交）。同一個測試有時過有時唔過，視乎數據 ——
        # 咁樣就同原本 `or True` 一樣，測試結果唔由邏輯決定。
        _probe = [("2025-09-18", "1211.HK", 100), ("2025-09-19", "1211.HK", 100)]
        _pit_bad = [_p for _p in _probe if _p[2] % du.lot_size(_p[1], _p[0]) != 0]
        _latest_bad = [_p for _p in _probe if _p[2] % du.LOT_SIZES.get(_p[1], 1) != 0]
        check("（反向證明）同一筆 100 股成交：當日手數審出違規、最新手數審唔出",
              len(_pit_bad) == 1 and len(_latest_bad) == 0,
              f"point-in-time 捉到 {len(_pit_bad)} 筆 / 最新手數捉到 {len(_latest_bad)} 筆")

        # 現行 code 嘅真實成交：必須全部合手數（沿用上方 _bad 檢查結果）
        print(f"  [info] 手數：現行 {len(res.trade_records)} 筆成交、{len(_bad)} 筆違規；"
              f"構造測試 point-in-time 捉 {len(_pit_bad)} / 最新手數捉 {len(_latest_bad)}")

    # ------------------------------------------------------------------
    # 7) STRONG_BUY 超配唔可以撞穿上限（2026-11-16 新增）
    # ------------------------------------------------------------------
    print("\n== STRONG_BUY 超配封頂 ==")
    prof = rp.RISK_PROFILES["conservative"]
    _w = pd.Series([1.0 / len(prices.columns)] * len(prices.columns), index=prices.columns)
    _acts = tr.panel_trade_actions(prices)
    if "STRONG_BUY" in set(_acts.stack().unique()):
        _cap = bt.run_fixed_weight_rebalance_backtest(
            prices, _w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D",
            trade_actions=_acts, max_weight=prof.max_weight)
        _wcols = [c for c in _cap.daily_portfolio.columns if c.endswith("_weight")]
        _mx = float(_cap.daily_portfolio[_wcols].max().max())
        check(f"有 max_weight 時單一權重唔超過上限（{prof.max_weight:.0%}）",
              _mx <= prof.max_weight + 0.02, f"max={_mx:.2%}（整手誤差容許 2pp）")
        _nocap = bt.run_fixed_weight_rebalance_backtest(
            prices, _w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D",
            trade_actions=_acts, max_weight=None)
        _mx2 = float(_nocap.daily_portfolio[_wcols].max().max())
        check("（對照）唔封頂時超配會出現（證明 cap 有作用）", _mx2 >= _mx, f"{_mx2:.2%} vs {_mx:.2%}")
    else:
        check("STRONG_BUY 封頂檢查", True, f"{label or 'sample'} 無 STRONG_BUY，跳過")

    # 決定性構造測試：某股票價格急升令權重漂移超過上限（15%），必須觸發 RISK_CAP_TRIM
    _d = pd.bdate_range("2025-01-02", periods=6)
    _syn_px = pd.DataFrame({
        "0941.HK": [10.0, 10.0, 30.0, 30.0, 30.0, 30.0],
        "0005.HK": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
    }, index=_d)
    _syn_w = pd.Series({"0941.HK": 0.14, "0005.HK": 0.86})
    _syn_acts = pd.DataFrame({
        "0941.HK": ["BUY", "HOLD", "HOLD", "HOLD", "HOLD", "HOLD"],
        "0005.HK": ["BUY", "HOLD", "HOLD", "HOLD", "HOLD", "HOLD"],
    }, index=_d)
    _syn_cap = bt.run_fixed_weight_rebalance_backtest(
        _syn_px, _syn_w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D",
        trade_actions=_syn_acts, max_weight=0.15)
    _syn_trim = int((_syn_cap.trade_records["reason"] == "RISK_CAP_TRIM").sum()) if not _syn_cap.trade_records.empty else 0
    check("（構造測試）持倉漂移超過單一資產上限時觸發 RISK_CAP_TRIM", _syn_trim > 0, f"{_syn_trim} 筆")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    print("== BOLL 穿越 ==")
    close = _synthetic_close()
    ind = tr.compute_trade_indicators(close)
    b = tr.boll_action(close)
    # 穿越下軌嗰日應該係 BUY
    cross_down_lower = (close.shift(1) >= ind["BOLL_lower"].shift(1)) & (close < ind["BOLL_lower"])
    idx = cross_down_lower[cross_down_lower].index
    check("穿越下軌 → BUY", len(idx) > 0 and bool((b.loc[idx] == "BUY").all()), f"n={len(idx)}")
    # 穿越中線向上嗰日應該係 ADD（除非同日有更優先嘅 BUY）
    cross_up_mid = (close.shift(1) <= ind["BOLL_mid"].shift(1)) & (close > ind["BOLL_mid"])
    idx = cross_up_mid[cross_up_mid].index
    ok = len(idx) > 0 and bool(((b.loc[idx] == "ADD") | (b.loc[idx] == "BUY")).all())
    check("穿越中線向上 → ADD/BUY", ok, f"n={len(idx)}")
    # 穿越中線向下嗰日應該係 SELL（除非同日跌穿下軌變 BUY）
    cross_down_mid = (close.shift(1) >= ind["BOLL_mid"].shift(1)) & (close < ind["BOLL_mid"])
    idx = cross_down_mid[cross_down_mid].index
    ok = len(idx) > 0 and bool(((b.loc[idx] == "SELL") | (b.loc[idx] == "BUY")).all())
    check("穿越中線向下 → SELL/BUY", ok, f"n={len(idx)}")
    # 突破買入：穿越上軌 + MACD 低位金叉 → BUY（唔係 SELL）
    cross_up_upper = (close.shift(1) <= ind["BOLL_upper"].shift(1)) & (close > ind["BOLL_upper"])
    breakout = cross_up_upper & ind["golden_cross_recent"] & (ind["DIF"] < 0)
    idx = breakout[breakout].index
    if len(idx) > 0:
        check("穿越上軌 + MACD 低位金叉 → BUY", bool((b.loc[idx] == "BUY").all()), f"n={len(idx)}")
    else:
        print("  SKIP 穿越上軌 + MACD 低位金叉 → BUY（合成數據冇呢種情況）")
    check("BOLL 動作只得 BUY/SELL/ADD/HOLD", set(b.unique()) <= {"BUY", "SELL", "ADD", "HOLD"})

    print("== 葛蘭碧八大法則（多條 MA） ==")
    g = tr.granville_multi_ma_action(close)
    check("多條 MA 合併動作只得 BUY/SELL/ADD/HOLD", set(g.unique()) <= {"BUY", "SELL", "ADD", "HOLD"})
    # 每條 MA 各自出訊號：granville_action(ma_period=...) 要接受唔同 MA
    for p in tr.MA_PERIODS:
        gp = tr.granville_action(close, ma_period=p)
        check(f"MA{p} 各自出訊號（只得 BUY/SELL/ADD/HOLD）", set(gp.unique()) <= {"BUY", "SELL", "ADD", "HOLD"})
    # 多數票邏輯：6 條 MA 入面買入票 >= 3 而且多過賣出票 → BUY/ADD；賣出票 >= 3 而且多過買入票 → SELL
    per_ma = pd.DataFrame({p: tr.granville_action(close, ma_period=p) for p in tr.MA_PERIODS}, index=close.index)
    buy_votes = ((per_ma == "BUY") | (per_ma == "ADD")).sum(axis=1)
    sell_votes = (per_ma == "SELL").sum(axis=1)
    buy_win = (buy_votes > sell_votes) & (buy_votes >= 3)
    sell_win = (sell_votes > buy_votes) & (sell_votes >= 3)
    if buy_win.any():
        check("買入票 >= 3 而且多過賣出票 → BUY/ADD", bool(((g[buy_win] == "BUY") | (g[buy_win] == "ADD")).all()), f"n={int(buy_win.sum())}")
    if sell_win.any():
        check("賣出票 >= 3 而且多過買入票 → SELL", bool((g[sell_win] == "SELL").all()), f"n={int(sell_win.sum())}")
    neither = ~(buy_win | sell_win)
    if neither.any():
        check("其他情況（打和／票唔夠）→ HOLD", bool((g[neither] == "HOLD").all()), f"n={int(neither.sum())}")
    # 多數票無 look-ahead
    trunc = close.iloc[:-20]
    g_full = tr.granville_multi_ma_action(close)
    g_trunc = tr.granville_multi_ma_action(trunc)
    common = g_trunc.index.intersection(g_full.index)
    check("多條 MA 合併無 look-ahead", bool((g_trunc.loc[common] == g_full.loc[common]).all()))

    print("== 葛蘭碧八大法則（單條 MA20，對照） ==")
    g20 = tr.granville_action(close, ma_period=20)
    check("MA20 動作只得 BUY/SELL/ADD/HOLD", set(g20.unique()) <= {"BUY", "SELL", "ADD", "HOLD"})
    # 穿越 MA20 向上（MA 唔跌）→ BUY
    ma20 = ind["MA20"]
    slope = ind["MA20_slope"]
    cross_up_ma = (close.shift(1) <= ma20.shift(1)) & (close > ma20)
    idx = (cross_up_ma & (slope >= 0))[lambda s: s].index
    if len(idx) > 0:
        check("穿越 MA20 向上（MA 唔跌）→ BUY", bool((g20.loc[idx] == "BUY").all()), f"n={len(idx)}")
    else:
        print("  SKIP 穿越 MA20 向上（合成數據冇呢種情況）")
    # 遠低於 MA20（> 5%）→ BUY（但係「新鮮跌穿 MA20」嗰日例外：嗰日係 G3.5/G3.6 賣出，
    # 因為趨勢啱啱轉跌；G3.4 買入只適用於已經喺 MA20 下面、再跌遠嗰啲日子）
    cross_down_ma = (close.shift(1) >= ma20.shift(1)) & (close < ma20)
    far_below = ((ma20 - close) / ma20) > tr.DEVIATION_THRESHOLD
    idx = (far_below & ~cross_down_ma)[lambda s: s].index
    if len(idx) > 0:
        check("遠低於 MA20（> 5%，非新鮮跌穿）→ BUY", bool((g20.loc[idx] == "BUY").all()), f"n={len(idx)}")
    else:
        print("  SKIP 遠低於 MA20（合成數據冇呢種情況）")
    # 新鮮跌穿 MA20 嗰日，就算跌到遠低於 MA20，都應該係 SELL（G3.5/G3.6 優先）
    idx2 = (far_below & cross_down_ma)[lambda s: s].index
    if len(idx2) > 0:
        check("新鮮跌穿 MA20（就算遠低於）→ SELL", bool((g20.loc[idx2] == "SELL").all()), f"n={len(idx2)}")
    # 遠高於 MA20（> 5%）→ SELL（除非 BOLL 突破買入優先，呢度只測葛蘭碧本身）
    idx = (((close - ma20) / ma20) > tr.DEVIATION_THRESHOLD)[lambda s: s].index
    if len(idx) > 0:
        check("遠高於 MA20（> 5%）→ SELL", bool((g20.loc[idx] == "SELL").all()), f"n={len(idx)}")
    else:
        print("  SKIP 遠高於 MA20（合成數據冇呢種情況）")

    print("== 合併 ==")
    combined = tr.stock_trade_action(close)
    check("合併動作只得 BUY/SELL/ADD/HOLD", set(combined.unique()) <= {"BUY", "SELL", "ADD", "HOLD"})
    # 兩邊都係 BUY 嗰日，最終一定係 BUY
    both_buy = (b == "BUY") & (g == "BUY")
    if both_buy.any():
        check("BOLL + 葛蘭碧都 BUY → BUY", bool((combined[both_buy] == "BUY").all()))
    # 兩邊都係 SELL 嗰日，最終一定係 SELL
    both_sell = (b == "SELL") & (g == "SELL")
    if both_sell.any():
        check("BOLL + 葛蘭碧都 SELL → SELL", bool((combined[both_sell] == "SELL").all()))
    # 衝突（一個 BUY、一個 SELL）→ HOLD，除非係突破買入優先
    conflict = ((b == "BUY") & (g == "SELL")) | ((b == "SELL") & (g == "BUY"))
    breakout = (b == "BUY") & cross_up_upper & ind["golden_cross_recent"] & (ind["DIF"] < 0)
    conflict_no_breakout = conflict & ~breakout
    if conflict_no_breakout.any():
        check("衝突（非突破）→ HOLD", bool((combined[conflict_no_breakout] == "HOLD").all()))
    else:
        print("  SKIP 衝突 → HOLD（合成數據冇呢種情況）")

    print("== 無 look-ahead ==")
    trunc = close.iloc[:-20]
    full_act = tr.stock_trade_action(close)
    trunc_act = tr.stock_trade_action(trunc)
    common = trunc_act.index.intersection(full_act.index)
    check("截短重計，overlapping 動作唔變", bool((trunc_act.loc[common] == full_act.loc[common]).all()))

    print("== 儀表板最新動作表（回歸：MA20 欄唔可以俾每條 MA 訊號欄覆蓋） ==")
    # 2026-11-11 用家實測 crash：latest_trade_rules 用 MA{p} 做每條 MA 訊號欄名，
    # p=20 嗰陣覆蓋咗原本 float 嘅 MA20 價錢欄，app.py style.format({"MA20": "{:.2f}"})
    # 格式化字串出 ValueError。修正後每條 MA 訊號欄改名做 MA{p}訊號，MA20 欄保持 float。
    panel = pd.DataFrame({"0941.HK": close, "0005.HK": close * 5.0}, index=close.index)
    latest = tr.latest_trade_rules(panel)
    check("MA20 欄係數字（float），唔係字串動作", bool(pd.api.types.is_numeric_dtype(latest["MA20"])))
    for p in tr.MA_PERIODS:
        col = f"MA{p}訊號"
        check(f"{col} 欄存在而且只得 BUY/SELL/ADD/HOLD", col in latest.columns and set(latest[col].unique()) <= {"BUY", "SELL", "ADD", "HOLD"})
    # 用 app.py 同一個 format dict 實際 render Styler（fake-streamlit render test 捉唔到呢個 crash，
    # 因為 fake st.dataframe 唔會真係 render；呢度直接 to_html 先會觸發 ValueError）。
    try:
        html = latest.style.format({"close": "{:.2f}", "BOLL_upper": "{:.2f}", "BOLL_mid": "{:.2f}", "BOLL_lower": "{:.2f}", "%B": "{:.2f}", "MA20": "{:.2f}", "DIF": "{:.2f}", "DEA": "{:.2f}"}).to_html()
        check("儀表板動作表 Styler 實際 render 得到（app.py 嗰個 format dict）", len(html) > 0)
    except Exception as e:
        check(f"儀表板動作表 Styler 實際 render 得到（app.py 嗰個 format dict）", False, str(e))

    print("== 趨勢閘（方案 B：多頭模式嗰日 SELL → HOLD） ==")
    import regime as rg
    # 單元測試：apply_regime_gate 只改 bull + SELL，其他唔郁
    idx = pd.bdate_range("2025-01-02", periods=4)
    acts_u = pd.DataFrame({"A": ["SELL", "BUY", "SELL", "HOLD"], "B": ["SELL", "SELL", "ADD", "SELL"]}, index=idx)
    modes_u = pd.DataFrame({"A": ["bull", "bull", "bear", "range"], "B": ["bull", "range", "bull", "bear"]}, index=idx)
    gated_u = tr.apply_regime_gate(acts_u, modes_u)
    check("bull + SELL → HOLD", bool((gated_u.loc[idx[0], "A"] == "HOLD") and (gated_u.loc[idx[0], "B"] == "HOLD")))
    check("bull + BUY 唔變", bool(gated_u.loc[idx[1], "A"] == "BUY"))
    check("bear/range + SELL 唔變", bool((gated_u.loc[idx[2], "A"] == "SELL") and (gated_u.loc[idx[3], "B"] == "SELL")))
    check("bull + ADD 唔變", bool(gated_u.loc[idx[2], "B"] == "ADD"))
    # 全版對照：市場狀態路由（2026-11-12）
    #   bull  → 只將 SELL 變 HOLD（唔會變出 BUY／SELL，亦唔會將 HOLD 變 SELL）
    #   range → 改用 BOLL 單邊訊號（會出現 BUY／ADD／SELL／HOLD／STRONG_BUY）
    # 所以「只改 SELL→HOLD」只對 bull 日子成立，要分開驗證。
    panel_full = pd.DataFrame({"0941.HK": close, "0005.HK": close * 5.0}, index=close.index)
    ungated = tr.panel_trade_actions(panel_full, regime_gate=False)
    gated = tr.panel_trade_actions(panel_full, regime_gate=True)
    modes_p = rg.panel_modes(panel_full)
    changed = gated != ungated
    bull_mask = modes_p == "bull"
    check("趨勢閘：bull 模式只會將 SELL → HOLD（唔會變出其他動作）",
          bool((((ungated == "SELL") & (gated == "HOLD")) | ~(changed & bull_mask)).all().all()),
          f"n={int((changed & bull_mask).sum().sum())}")

    # range 路由：最終動作一定要係 BOLL 訊號（或 BOLL 突破升級做 STRONG_BUY），
    # 唔可以出現「只有葛蘭碧有、BOLL 冇」嘅動作。
    boll_panel = pd.DataFrame(
        {t: tr.boll_action(panel_full[t]) for t in panel_full.columns}, index=panel_full.index
    )
    range_mask = modes_p == "range"
    range_ok = True
    for t in panel_full.columns:
        target = boll_panel.loc[range_mask[t], t]
        actual = gated.loc[range_mask[t], t]
        mismatch = (actual != target) & ~(actual.eq(tr.STRONG_BUY) & target.ne("HOLD"))
        if bool(mismatch.any()):
            range_ok = False
    check("range 模式只用 BOLL 訊號（忽略葛蘭碧 MA 穿越）", range_ok)
    check("趨勢閘預設開啟（panel_trade_actions 預設 = gated）", bool((tr.panel_trade_actions(panel_full) == gated).all().all()))
    # 趨勢閘無 look-ahead：截短重計，overlapping 動作唔變
    trunc_p = panel_full.iloc[:-20]
    g_full = tr.panel_trade_actions(panel_full, regime_gate=True)
    g_trunc = tr.panel_trade_actions(trunc_p, regime_gate=True)
    common_g = g_trunc.index.intersection(g_full.index)
    check("趨勢閘無 look-ahead", bool((g_trunc.loc[common_g] == g_full.loc[common_g]).all().all()))
    # latest_trade_rules 嘅「動作」欄係 gated，「模式」欄有 bull/bear/range
    latest_g = tr.latest_trade_rules(panel_full, regime_gate=True)
    check("最新動作表有「模式」欄", "模式" in latest_g.columns and set(latest_g["模式"].unique()) <= {"bull", "bear", "range"})
    bull_sell = (latest_g["模式"] == "bull") & (latest_g["Granville"] == "SELL")
    if bull_sell.any():
        check("多頭模式嗰日最終動作唔係 SELL", bool((latest_g.loc[bull_sell, "動作"] != "SELL").all()))

    print("== 買賣原因（撳 B／S 顯示用，2026-11-12 新增） ==")
    panel_r = pd.DataFrame({"0941.HK": close, "0005.HK": close * 5.0}, index=close.index)
    acts_r = tr.panel_trade_actions(panel_r, regime_gate=True)
    reasons_r = tr.panel_trade_reasons(panel_r, regime_gate=True)
    check("原因表同動作表 shape / index / columns 一致",
          reasons_r.shape == acts_r.shape and bool((reasons_r.index == acts_r.index).all())
          and list(reasons_r.columns) == list(acts_r.columns))
    check("非 HOLD 動作一定有原因",
          int(((acts_r != "HOLD") & (reasons_r == "")).sum().sum()) == 0,
          f"n={int(((acts_r != 'HOLD') & (reasons_r == '')).sum().sum())}")
    check("HOLD 一定冇原因",
          int(((acts_r == "HOLD") & (reasons_r != "")).sum().sum()) == 0)
    sb_r = acts_r == "STRONG_BUY"
    if sb_r.sum().sum() > 0:
        check("STRONG_BUY 原因提及 BOLL 突破上軌",
              bool(reasons_r.where(sb_r).stack().str.contains("BOLL 突破上軌").all()),
              f"n={int(sb_r.sum().sum())}")
    else:
        print("  SKIP STRONG_BUY 原因（合成數據冇 STRONG_BUY）")
    # 子規則名同動作方向一致（_granville_rule_names 唔可以同 granville_action 拗撬）
    for p in tr.MA_PERIODS:
        gp = tr.granville_action(close, ma_period=p)
        nm = tr._granville_rule_names(close, ma_period=p)
        buy_names = nm.str.contains("上穿|回升|遠低於")
        sell_names = nm.str.contains("跌穿|升唔到|遠高於")
        ok = bool(((gp == "BUY") & ~buy_names).sum() == 0 and ((gp == "ADD") & ~buy_names).sum() == 0
                  and ((gp == "SELL") & ~sell_names).sum() == 0 and ((gp == "HOLD") & (nm != "")).sum() == 0)
        check(f"MA{p} 子規則名同動作方向一致", ok)
    # 原因無 look-ahead：截短重計，overlapping 原因唔變
    trunc_r = close.iloc[:-20]
    panel_trunc = pd.DataFrame({"0941.HK": trunc_r, "0005.HK": trunc_r * 5.0}, index=trunc_r.index)
    r_full = tr.panel_trade_reasons(panel_r, regime_gate=True)
    r_trunc = tr.panel_trade_reasons(panel_trunc, regime_gate=True)
    common_r = r_trunc.index.intersection(r_full.index)
    check("原因無 look-ahead（截短重計唔變）",
          bool((r_trunc.loc[common_r] == r_full.loc[common_r]).all().all()))

    print("== 訊號回測 ==")
    valid_reasons = {"SIGNAL_BUY", "SIGNAL_ADD", "SIGNAL_SELL_PARTIAL", "SIGNAL_STRONG_BUY",
                     "RISK_CAP_TRIM"}
    if args.mock:
        # 模擬數據：用合成價做兩隻股票
        dates = pd.bdate_range("2025-01-02", periods=120)
        rng = np.random.default_rng(3)
        p1 = 10.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 120)))
        p2 = 50.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.008, 120)))
        prices = pd.DataFrame({"0941.HK": p1, "0005.HK": p2}, index=dates)
        w = pd.Series({"0941.HK": 0.5, "0005.HK": 0.5})
        acts = tr.panel_trade_actions(prices)
        res = bt.run_fixed_weight_rebalance_backtest(
            prices, w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D", trade_actions=acts
        )
        check("訊號回測跑得完（mock）", not res.is_empty)
        check("訊號交易原因係 SIGNAL_*（mock）",
              set(res.trade_records["reason"].unique()) <= valid_reasons if not res.trade_records.empty else True)

        def _lot_ok() -> bool:
            if res.trade_records.empty:
                return True
            for _d, _t, _s in zip(res.trade_records["date"], res.trade_records["ticker"],
                                  res.trade_records["shares"]):
                if int(_s) % du.lot_size(_t, _d) != 0:
                    return False
            return True
        check("整手：所有交易股數都係「成交當日」手數倍數", _lot_ok())
        # 買賣原因（mock）：每單交易都要有原因（mock 冇滯後，原因直接對返交易日）。
        _reasons_m = tr.panel_trade_reasons(prices)
        if not res.trade_records.empty:
            _days_m = pd.to_datetime(res.trade_records["date"]).dt.normalize()
            _has_m = [bool(_reasons_m.loc[d, t]) if d in _reasons_m.index and t in _reasons_m.columns else False
                      for d, t in zip(_days_m, res.trade_records["ticker"])]
            check("每單 mock 交易都有買賣原因", all(_has_m), f"n={len(_has_m)}, missing={_has_m.count(False)}")
        else:
            check("每單 mock 交易都有買賣原因", True, "無交易")
    else:
        train = du.load_locked_prices(force_mock=False)
        test = du.load_test_prices(force_mock=False)
        full_prices = pd.concat([train.prices, test.prices])
        prices = test.prices
        mu = du.annualized_mean_returns(du.daily_returns(train.prices))
        cov = du.annualized_covariance(du.daily_returns(train.prices))
        prof_cons = rp.RISK_PROFILES["conservative"]
        w = po.optimize_portfolio(mu, cov, objective=prof_cons.objective, max_weight=prof_cons.max_weight).weights
        # 2026-11-12：傳入成交量做量能確認（突破上軌要「當日量 > 20 日均量」）；
        # 並且滯後一日執行，同 app.py 的 2025 tab 完全一致。
        volume = du.load_locked_volume(force_mock=False)
        acts_full = tr.execution_actions(tr.panel_trade_actions(full_prices, volume=volume), lag=1)
        acts = acts_full.loc[prices.index]
        res = bt.run_fixed_weight_rebalance_backtest(
            prices, w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D",
            trade_actions=acts, max_weight=prof_cons.max_weight,
        )
        check("訊號回測跑得完", not res.is_empty)
        check("訊號交易原因係 SIGNAL_* 或 RISK_CAP_TRIM",
              set(res.trade_records["reason"].unique()) <= valid_reasons
              if not res.trade_records.empty else True)
        # 買賣原因（2026-11-12 新增）：每單訊號交易都要有原因（RISK_CAP_TRIM 屬風控修剪），
        # 原因要同 app.py 一樣滯後一日（t 日訊號嘅原因，t+1 日執行嗰陣先用得）。
        reasons_full = tr.panel_trade_reasons(full_prices, volume=volume)
        reasons_lagged = reasons_full.shift(1).fillna("").loc[prices.index]
        sig_trades = res.trade_records[res.trade_records["reason"] != "RISK_CAP_TRIM"] if not res.trade_records.empty else res.trade_records
        if not sig_trades.empty:
            _days = pd.to_datetime(sig_trades["date"]).dt.normalize()
            _has = [bool(reasons_lagged.loc[d, t]) if d in reasons_lagged.index and t in reasons_lagged.columns else False
                    for d, t in zip(_days, sig_trades["ticker"])]
            check("每單真實訊號交易都有買賣原因", all(_has), f"n={len(_has)}, missing={_has.count(False)}")
        else:
            check("每單真實訊號交易都有買賣原因", True, "無交易")
        check("訊號回測有交易", len(res.trade_records) > 0, f"n={len(res.trade_records)}")
        # 預設關閉等價：唔傳 trade_actions 就係原本嘅固定權重回測
        res_old = bt.run_fixed_weight_rebalance_backtest(
            prices, w, initial_capital=1_000_000, fee_rate=0.0, rebalance_freq="D"
        )
        check("唔傳 trade_actions 仍係舊回測（原因 REBALANCE）",
              set(res_old.trade_records["reason"].unique()) <= {"REBALANCE"} if not res_old.trade_records.empty else True)
        # 第一日唔係無條件建倉：訊號交易嗰陣，2025-01-02 只會跟訊號，唔會自動買滿。
        jan2 = res.trade_records[res.trade_records["date"] == "2025-01-02"]
        jan2_cash = float(res.daily_portfolio.loc["2025-01-02", "cash"])
        check("第一日（2025-01-02）唔係無條件建倉（現金仍 >= 50%）",
              jan2_cash >= 1_000_000.0 * 0.5, f"n={len(jan2)}, cash={jan2_cash:,.0f}")
        print(f"  [info] 訊號回測 2025 保守型：${res.metrics['final_value']:,.0f}（{res.metrics['total_return']:+.2%}，{len(res.trade_records)} 單）vs 舊回測 ${res_old.metrics['final_value']:,.0f}（{res_old.metrics['total_return']:+.2%}，{len(res_old.trade_records)} 單）")

    # ------------------------------------------------------------------
    # 執行層衞生檢查（2026-11-12 新增，真數據同 mock 都跑）
    # ------------------------------------------------------------------
    print("\n== 執行層衞生檢查 ==")

    # 1) 執行信號必須滯後一日（t 日收市計出、t+1 日先落單，消除 look-ahead）
    sample = pd.DataFrame({"A": ["BUY", "SELL", "ADD", "HOLD"]},
                          index=pd.date_range("2025-01-01", periods=4))
    lagged = tr.execution_actions(sample, lag=1)
    check("執行信號滯後一日（t 日訊號 → t+1 日執行）",
          lagged["A"].tolist() == ["HOLD", "BUY", "SELL", "ADD"], f"{lagged['A'].tolist()}")

    # 2) 同一交易日同一隻股票最多一筆交易（小時線一日 7 個 bar 唔可以重複減碼）
    if not res.trade_records.empty:
        tr_day = res.trade_records.copy()
        tr_day["day"] = pd.to_datetime(tr_day["date"]).dt.date
        per_day = tr_day.groupby(["day", "ticker"]).size()
        check("同一交易日同一股票最多一筆交易", bool(per_day.max() <= 1),
              f"max={int(per_day.max())}")
    else:
        check("同一交易日同一股票最多一筆交易", True, "無交易")

    if not args.mock:
        # 3) 小時線快取唔可以係 mock（曾被 mock-hourly 覆寫，令 2025 回測用假價，實測差 40–93%）
        meta = du.json_metadata(f"data/{du.HOURLY_TEST_FILE}")
        check("小時線 JSON 來源唔係 mock", "mock" not in str(meta.get("source", "")).lower(),
              f"source={meta.get('source')}")

        # 4) 小時線每日最後一支 bar 要同平日線收盤（否則調整股息校正壞咗）
        try:
            hourly = du.load_test_hourly_prices().prices
            daily = du.load_test_prices().prices
            last_bar = hourly.groupby(hourly.index.date).last()
            last_bar.index = pd.to_datetime(last_bar.index)
            common = daily.index.intersection(last_bar.index)
            rel = ((last_bar.loc[common] - daily.loc[common]).abs() / daily.loc[common]).to_numpy()
            check("小時線最後 bar ≈ 日線收盤（最大差 < 1%）", bool(np.nanmax(rel) < 0.01),
                  f"max={np.nanmax(rel):.4%}")
        except Exception as exc:  # noqa: BLE001
            check("小時線最後 bar ≈ 日線收盤（最大差 < 1%）", False, str(exc))

    _cost_and_cap_checks(prices, res, "mock" if args.mock else "real")
    print(f"\n通過 {PASSED} / {PASSED + FAILED} 項")

    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
