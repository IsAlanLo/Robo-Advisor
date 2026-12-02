"""數據層：港股資產池下載、清洗、收益率與風險統計（階段 1）。

設計原則
--------
* 只用 yfinance 抓日線 Close（auto_adjust=True，價格已按股息／拆股調整）。
  2026-11-11 返用 yfinance（之前短暫轉過富途，但富途 K_60M 小時線令 MA5 變階梯狀，
  真實 yfinance 小時線 MA5 平滑——見 DATA_FLOW.md「小時K 均線 MA5」一節）。
* 任何網絡或 API 異常都不會讓程式崩潰：自動回退到「可復現的模擬價格」，
  並以 source="mock" 明確標註，UI 會顯示「模擬數據」警告。
* 對外只回傳純 pandas / numpy 物件，階段 2（Markowitz）與階段 3（ML）
  直接複用同一份數據與同一組統計函數，不需要重寫下載邏輯。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 全域常數（階段 2 / 3 亦會 import 這些常數）
# ---------------------------------------------------------------------------
TRADING_DAYS = 250            # 港股每年約 250 個交易日
RISK_FREE_RATE = 0.03         # 無風險利率預設 3%
# V2 (2026-11-10, 使用者要求)：日期已鎖定，訓練期 2020-01-01 → 2024-12-31，
# 2025 年只作測試，絕對唔可以用 2025 年數據訓練，否則結果係漏洩 (leakage)，
# 唔代表模型真係識得預測未來。
DEFAULT_START = "2020-01-01"
DEFAULT_END = "2024-12-31"
TRAIN_START = "2020-01-01"
TRAIN_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2025-12-31"
MIN_OBSERVATIONS = 60         # 少於此日數視為下載失敗，觸發 mock fallback

# 固定資產池：股票代號（"0981.HK" 格式）-> 中文名稱（附行業標籤）。
# 港股代碼必須是 4 位數字 + .HK（例如 0005.HK，不可寫成 5.HK）。
ASSET_UNIVERSE: Dict[str, str] = {
    "0981.HK": "中芯國際 (半導體)",
    "0005.HK": "匯豐控股 (銀行)",
    "1299.HK": "友邦保險 (保險)",
    "0883.HK": "中國海洋石油 (能源)",
    "0823.HK": "領展房產基金 (房地產)",
    "1177.HK": "中國生物製藥 (醫療保健)",
    "6055.HK": "中煙香港 (煙草消費)",
    "2638.HK": "港燈-SS (公用事業)",
    "0941.HK": "中國移動 (電訊)",
    "1211.HK": "比亞迪股份 (新能源車)",
}

# 固定列順序：清洗後 DataFrame 一律按此順序排列，避免下游優化器權重對錯位。
# 每手股數 (board lot，港交所規定)。買賣必須以「手」為單位，唔可以買碎股 (odd lot)。
# 數值已對照 HKEX 報價頁／公司公告核實：
#   0981 = 500（2016-12 十股合併後）、0823 = 100（2020-01-02 起由 500 改為 100）、
#   1177 = 1,000（2015-11 起由 4,000 改為 1,000）、6055 = 1,000（2019-06 上市）、2638 = 500。
#
# 2026-11-16 修正 point-in-time（之前係 look-ahead）：1211.HK 喺 **2025-09-19** 才由 500 股
# 改為 100 股（比亞迪 2025-08-29 公告，HKEXnews 2025082901562.pdf）。舊版 LOT_SIZES 直接寫
# 100，令 2025 年 1–9 月嘅回測買到「當時唔存在」嘅 100 股手數（實測 4 筆）。
# 而家用 LOT_SIZE_SCHEDULE 記錄「幾時開始用幾多股」，回測按成交日取手數。
# 每條 schedule 係 [(生效日期, 每手股數), ...]，日期遞增；冇特別記錄嘅股票一直是同一個手數。
LOT_SIZE_SCHEDULE = {
    "0981.HK": [("2000-01-01", 500)],
    "0005.HK": [("2000-01-01", 400)],
    "1299.HK": [("2000-01-01", 200)],
    "0883.HK": [("2000-01-01", 1000)],
    "0823.HK": [("2000-01-01", 500), ("2020-01-02", 100)],
    "1177.HK": [("2000-01-01", 4000), ("2015-11-16", 1000)],
    "6055.HK": [("2019-06-01", 1000)],
    "2638.HK": [("2000-01-01", 500)],
    "0941.HK": [("2000-01-01", 500)],
    "1211.HK": [("2000-01-01", 500), ("2025-09-19", 100)],
}

# 向後兼容：最新一手股數（舊程式／報告仍然 import LOT_SIZES）。
# **回測唔應該用呢個 dict**——它唔知成交日期，會令 2025-09-19 之前嘅 1211.HK 用錯 100 股。
# 回測請用 `lot_size(ticker, on_date)`。
#
# 由 LOT_SIZE_SCHEDULE 直接推導，唔好另外手寫一份：兩份一唔同步就會出事
# （舊版真係有第二個手寫 dict 蓋住呢一行，改 schedule 唔會反映到）。
LOT_SIZES = {ticker: sched[-1][1] for ticker, sched in LOT_SIZE_SCHEDULE.items()}


# ---------------------------------------------------------------------------
# yfinance（2026-11-11 返用 yfinance：富途 K_60M 小時線令 MA5 變階梯狀，
# 真實 yfinance 小時線 MA5 平滑——見 DATA_FLOW.md「小時K 均線 MA5」一節）
# ---------------------------------------------------------------------------
# 用法：直接上網抓，唔使開 OpenD。所有價格都用 auto_adjust=True（已調整股息／拆股）。
# 小時線即使開咗 auto_adjust=True，返嚟嘅都係未調整股息嘅 raw 價，要用
# adjust_hourly_with_daily() 用日線調整價逐日校正（見下面）。
def _extract_close(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """把 yfinance 的回傳值統一抽出「調整後收盤價」矩陣。

    yfinance 多標的下載會回傳 MultiIndex 欄位（Price, Ticker）或（Ticker, Price），
    不同版本行為不一致，這裡兩種都兼容。
    """
    if raw is None or len(raw) == 0:
        raise ValueError("yfinance 回傳空 DataFrame")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(map(str, raw.columns.get_level_values(0)))
        level1 = set(map(str, raw.columns.get_level_values(1)))
        if "Close" in level0:
            close = raw.xs("Close", axis=1, level=0)
        elif "Close" in level1:
            close = raw.xs("Close", axis=1, level=1)
        else:
            raise ValueError("yfinance 回傳欄位缺少 Close")
    else:
        if "Close" not in raw.columns:
            raise ValueError("yfinance 回傳欄位缺少 Close")
        close = raw["Close"]

    if isinstance(close, pd.Series):
        close = close.to_frame()

    close = close.copy()
    close.columns = [str(c).strip().upper() for c in close.columns]
    if close.shape[1] == 1 and len(tickers) == 1:
        close.columns = [str(tickers[0]).strip().upper()]
    return close


def fetch_ohlc(
    ticker: str,
    start: str = TRAIN_START,
    end: str = TEST_END,
    force_mock: bool = False,
) -> pd.DataFrame:
    """下載一隻股票的 OHLCV（開／高／低／收／成交量），用嚟畫 K 線圖。
    用 yfinance（auto_adjust=True，已調整股息與拆股），同收盤價來源一致。
    mock 模式用日線收盤價合成：開 = 上日收市，高／低 = 當日收市上下 0.5%，成交量 = 0。
    回傳欄位：Open / High / Low / Close / Volume，index 為交易日。
    """
    ticker = str(ticker).strip().upper()
    if force_mock:
        close = _simulate_close([ticker], start=start, end=end)[ticker]
        prev = close.shift(1).fillna(close.iloc[0])
        return pd.DataFrame({
            "Open": prev,
            "High": np.maximum(prev, close) * 1.005,
            "Low": np.minimum(prev, close) * 0.995,
            "Close": close,
            "Volume": 0.0,
        }, index=close.index)
    import warnings

    import yfinance as yf

    end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hist = yf.Ticker(ticker).history(start=start, end=end_arg, interval="1d", auto_adjust=True)
    if hist is None or len(hist) == 0:
        raise ValueError(f"yfinance 冇 {ticker} 喺 {start} → {end} 嘅 OHLC 數據")
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in hist.columns]
    out = hist[cols].copy()
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("Asia/Hong_Kong").tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out.loc[out.index <= pd.to_datetime(end)]


def _adjust_ohlc_hourly(ohlc_raw: pd.DataFrame, daily_adj_close: pd.Series) -> pd.DataFrame:
    """將小時線 OHLC (raw, 未調整股息) 用日線調整後收盤價校正。
    每日因子 = 日線調整價 / 當日最後一枝 raw 收市價；同一日所有小時 bar 嘅
    Open／High／Low／Close 乘同一個因子（Volume 唔郁）。咁樣日內走勢不變，
    而每日收市價會同日線調整價完全一致（同 adjust_hourly_with_daily 一樣嘅原理，
    但一次過套落四欄，唔係逐欄計唔同因子）。"""
    out = ohlc_raw.copy()
    if out.empty:
        return out
    daily = pd.to_numeric(daily_adj_close, errors="coerce").dropna().copy()
    daily.index = pd.to_datetime(daily.index)
    if getattr(daily.index, "tz", None) is not None:
        daily.index = daily.index.tz_convert("Asia/Hong_Kong").tz_localize(None)
    daily.index = daily.index.normalize()
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()

    day_factors: dict = {}
    for day in pd.to_datetime(out.index.date).unique():
        day = pd.Timestamp(day)
        if day not in daily.index:
            continue
        mask = out.index.date == day.date()
        last_raw = float(out.loc[mask, "Close"].iloc[-1])
        adj = float(daily.loc[day])
        if np.isfinite(last_raw) and last_raw > 0 and np.isfinite(adj) and adj > 0:
            day_factors[day.date()] = adj / last_raw
    if day_factors:
        f = pd.Series(
            [day_factors.get(ts.date(), np.nan) for ts in out.index],
            index=out.index,
            dtype=float,
        ).ffill().bfill().fillna(1.0)
        for col in ["Open", "High", "Low", "Close"]:
            if col in out.columns:
                out[col] = out[col].astype(float) * f
    return out


def fetch_ohlc_hourly(
    ticker: str,
    start: str = TEST_START,
    end: str = TEST_END,
    force_mock: bool = False,
) -> pd.DataFrame:
    """下載一隻股票 2025 年嘅小時線 OHLCV，用嚟畫小時 K 線圖。
    yfinance 1h 每日 7 枝，以開始時間標記（09:30 / 10:30 / 11:30 / 12:30 / 13:30 / 14:30 / 15:30），
    最後一枝（15:30，覆蓋 15:30–16:00）嘅收市價即係 16:00 收市價。
    yfinance 1h 返嚟嘅係 raw 價（未調整股息），要用 _adjust_ohlc_hourly() 用日線調整價逐日校正，
    先至同日線／回測價格同一個口徑。mock 模式用日線收盤價合成（開 = 上一小時收市，
    高／低 = 當日收市上下 0.5%，成交量 = 0）。
    回傳欄位：Open / High / Low / Close / Volume，index 為小時時間戳。
    """
    ticker = str(ticker).strip().upper()
    if force_mock:
        daily = _simulate_close([ticker], start=start, end=end)[ticker]
        hourly_close = _daily_to_hourly_mock(daily.to_frame(ticker))[ticker]
        prev = hourly_close.shift(1).fillna(hourly_close.iloc[0])
        return pd.DataFrame({
            "Open": prev,
            "High": np.maximum(prev, hourly_close) * 1.005,
            "Low": np.minimum(prev, hourly_close) * 0.995,
            "Close": hourly_close,
            "Volume": 0.0,
        }, index=hourly_close.index)
    import warnings

    import yfinance as yf

    end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hist = yf.Ticker(ticker).history(start=start, end=end_arg, interval="1h", auto_adjust=False)
    if hist is None or len(hist) == 0:
        raise ValueError(f"yfinance 冇 {ticker} 喺 {start} → {end} 嘅小時線 OHLC 數據")
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in hist.columns]
    out = hist[cols].copy()
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("Asia/Hong_Kong").tz_localize(None)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    # 校正股息：1h 係 raw 價，用日線調整價逐日校正（見 _adjust_ohlc_hourly）。
    daily_adj = clean_prices(_download_close([ticker], start=start, end=end), [ticker])
    if ticker in daily_adj.columns:
        out = _adjust_ohlc_hourly(out, daily_adj[ticker])
    return out.loc[out.index < pd.to_datetime(end) + pd.Timedelta(days=1)]


def _write_text_atomic(path, text: str) -> None:
    """Write text atomically via a temporary sibling file so concurrent readers never see truncated JSON."""
    import os
    import tempfile
    from pathlib import Path as _Path

    target = _Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _ohlc_json_path(ticker: str, hourly: bool, data_dir: str = "data"):
    from pathlib import Path as _Path

    name = f"ohlc_hourly_{ticker}.json" if hourly else f"ohlc_{ticker}.json"
    return _Path(data_dir) / name


def ohlc_to_json(df: pd.DataFrame, ticker: str, start: str, end: str, source: str) -> str:
    """把 OHLC DataFrame 轉成 JSON 字串（日K 日期用 %Y-%m-%d，小時K 統一用 %Y-%m-%d %H:%M）。"""
    import json

    has_time = any((ts.hour or ts.minute) for ts in df.index)
    fmt = "%Y-%m-%d %H:%M" if has_time else "%Y-%m-%d"
    rows = []
    for ts, row in df.iterrows():
        rows.append({
            "date": ts.strftime(fmt),
            "Open": float(row["Open"]),
            "High": float(row["High"]),
            "Low": float(row["Low"]),
            "Close": float(row["Close"]),
            "Volume": float(row["Volume"]),
        })
    payload = {"ticker": ticker, "start": start, "end": end, "source": source, "ohlc": rows}
    return json.dumps(payload, ensure_ascii=False, indent=2)


def ohlc_from_json(text: str) -> pd.DataFrame:
    """由 ohlc_to_json() 的 JSON 字串還原 OHLC DataFrame。"""
    import json

    payload = json.loads(text)
    rows = payload.get("ohlc", [])
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"], format="ISO8601")
    frame = frame.set_index("date").sort_index()
    frame.index.name = "Date"
    return frame[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def _hourly_has_intraday_variation(df: pd.DataFrame) -> bool:
    """檢查小時線係咪真實數據：真實小時線每日最少有 2 個唔同收市價
    （2025 年 0941.HK 實測：每日 2–7 個，冇一日得 1 個，MA5 最長平坦段得 3 支 bar）。
    Mock 數據將日收盤價重複做 7 支，每日得 1 個收市價，令 MA5 變成階梯狀（28.6% 平坦，
    最長平坦段好長）。如果超過一半日子得 1 個收市價，就當係 mock／壞數據，唔用快取。"""
    if df.empty or "Close" not in df.columns:
        return False
    per_day = df["Close"].groupby(df.index.date).nunique()
    if len(per_day) == 0:
        return False
    return float((per_day <= 1).mean()) <= 0.5


def load_ohlc_cached(
    ticker: str,
    start: str = TRAIN_START,
    end: str = TEST_END,
    force_mock: bool = False,
    data_dir: str = "data",
) -> pd.DataFrame:
    """讀本地日K OHLC 快取（data/ohlc_<ticker>.json），冇檔先至由 yfinance 下載並存檔。
    快取按（ticker, start, end）認；壞檔或唔啱請求就重新下載。force_mock 時唔讀唔寫檔。
    第一次開某隻股票會下載一次（存檔），之後開 app（甚至 restart）都直接讀檔，唔使再上網。
    快取一定要係 yfinance 來源（source == "yfinance"），唔係就當冇，重新下載——防止舊嘅
    mock／壞快取一直俾人用落去（MA5 會變階梯狀）。
    """
    import json

    ticker = str(ticker).strip().upper()
    if force_mock:
        return fetch_ohlc(ticker, start=start, end=end, force_mock=True)
    path = _ohlc_json_path(ticker, hourly=False, data_dir=data_dir)
    if path.exists():
        try:
            text = path.read_text(encoding="utf-8")
            payload = json.loads(text)
            if (payload.get("ticker") == ticker
                    and payload.get("start") == start
                    and payload.get("end") == end
                    and payload.get("source") == "yfinance"):
                df = ohlc_from_json(text)
                if not df.empty and list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]:
                    return df
        except (ValueError, KeyError, OSError):
            pass  # 壞檔就當冇，重新下載
    df = fetch_ohlc(ticker, start=start, end=end)
    _write_text_atomic(path, ohlc_to_json(df, ticker, start, end, source="yfinance"))
    return df


def load_ohlc_hourly_cached(
    ticker: str,
    start: str = TEST_START,
    end: str = TEST_END,
    force_mock: bool = False,
    data_dir: str = "data",
) -> pd.DataFrame:
    """讀本地小時線 OHLC 快取（data/ohlc_hourly_<ticker>.json），冇檔先至由 yfinance 下載並存檔。
    規則同 load_ohlc_cached 一樣：第一次開某隻股票會下載一次，之後直接讀檔。
    快取一定要係 yfinance 來源（source == "yfinance-1h"）而且日內有變化（唔係每日得 1 個收市價），
    唔係就當冇，重新下載——防止舊嘅 mock／壞快取一直俾人用落去，令 MA5 變成階梯狀。
    """
    import json

    ticker = str(ticker).strip().upper()
    if force_mock:
        return fetch_ohlc_hourly(ticker, start=start, end=end, force_mock=True)
    path = _ohlc_json_path(ticker, hourly=True, data_dir=data_dir)
    if path.exists():
        try:
            text = path.read_text(encoding="utf-8")
            payload = json.loads(text)
            if (payload.get("ticker") == ticker
                    and payload.get("start") == start
                    and payload.get("end") == end
                    and payload.get("source") == "yfinance-1h"):
                df = ohlc_from_json(text)
                if (not df.empty and list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
                        and _hourly_has_intraday_variation(df)):
                    return df
                # 快取係 mock／壞數據（日內收市價唔變，MA5 會變階梯狀）——唔用，重新下載。
                print(f"[WARN] {ticker} 小時線快取疑似 mock／壞數據（日內收市價唔變），重新由 yfinance 下載。")
        except (ValueError, KeyError, OSError):
            pass  # 壞檔就當冇，重新下載
    df = fetch_ohlc_hourly(ticker, start=start, end=end)
    _write_text_atomic(path, ohlc_to_json(df, ticker, start, end, source="yfinance-1h"))
    return df


def resample_ohlc(ohlc: pd.DataFrame, freq: str) -> pd.DataFrame:
    """將日線 OHLC 轉做週期 K 線：D=日K、W=周K（星期五收週）、ME=月K、QE=季K、YE=年K。
    開 = 期內第一個開市價，高 = 最高，低 = 最低，收 = 最後一個收市價，成交量 = 總和。
    蠟燭日期用期內最後一個交易日（唔係曆法期尾）：期尾可能係週末／假期，kline_figure
    嘅 rangebreaks 會隱藏嗰啲日子，令成支蠟燭唔見咗（2025 年月K 唔見咗 1／5／8／11 月
    就係呢個原因：1-31 係農曆新年假期、5-31 係星期六、8-31 係星期日、11-30 係星期日）。"""
    if freq in ("D", "d"):
        return ohlc
    rule = {"ME": "ME", "M": "ME", "YE": "YE", "Y": "YE",
            "W": "W-FRI", "QE": "QE", "Q": "QE"}.get(freq, freq)
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in ohlc.columns:
        agg["Volume"] = "sum"
    grouped = ohlc.groupby(pd.Grouper(freq=rule))
    res = grouped.agg(agg).dropna(subset=["Close"])
    # 每支蠟燭用期內最後一個交易日做日期（grouped.indices 係 {期尾: 行位置}）
    last_day = {end: ohlc.index[pos[-1]] for end, pos in grouped.indices.items() if len(pos)}
    res.index = pd.DatetimeIndex([last_day[end] for end in res.index])
    return res


# 港交所價格檔位 (spread table)：成交價必須係檔位嘅倍數，唔可以任意小數。
# 例如 $80 樓上嘅股，檔位係 $0.05，只可以買 $80.25 / $80.30，唔可以買 $80.28。
# 資料來源：HKEX 證券交易價位表。
TICK_TABLE = [
    (0.01, 0.25, 0.001),
    (0.25, 0.50, 0.005),
    (0.50, 10.00, 0.01),
    (10.00, 20.00, 0.02),
    (20.00, 100.00, 0.05),
    (100.00, 200.00, 0.10),
    (200.00, 500.00, 0.20),
    (500.00, 1000.00, 0.50),
    (1000.00, 2000.00, 1.00),
    (2000.00, 5000.00, 2.00),
    (5000.00, 9995.00, 5.00),
]


def tick_size(price: float) -> float:
    """某個價位嘅最小跳動單位（港交所檔位）。"""
    price = float(price)
    for lo, hi, tick in TICK_TABLE:
        if lo <= price < hi:
            return tick
    return 0.001 if price < 0.01 else 5.00


def round_to_tick(price: float) -> float:
    """將價格捨入到最近嘅港交所檔位（Decimal half-up，避免 IEEE-754 浮點誤差）。例如 80.2753 → 80.30。"""
    from decimal import Decimal, ROUND_HALF_UP
    import math

    price = float(price)
    if not math.isfinite(price) or price <= 0:
        return price
    tick = tick_size(price)
    d_price = Decimal(str(price))
    d_tick = Decimal(str(tick))
    steps = (d_price / d_tick).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return float((steps * d_tick).quantize(Decimal("0.0001")))


def lot_size(ticker: str, on_date=None) -> int:
    """某隻股票「喺某日」每手幾多股；資產池以外預設 1 股。

    point-in-time 正確性（2026-11-16 修）：港股每手股數會改（例如 1211.HK 喺 2025-09-19
    由 500 改為 100、0823.HK 喺 2020-01-02 由 500 改為 100）。回測一定要用成交當日嘅手數，
    否則就係用「未來才知道的規則」去交易 = look-ahead。

    Parameters
    ----------
    ticker : str
        股票代碼（例如 "1211.HK"）。
    on_date : str | pd.Timestamp | None
        成交日期。None = 用最新一手股數（只適合 UI 顯示，唔適合回測）。
    """
    key = str(ticker).strip().upper()
    schedule = LOT_SIZE_SCHEDULE.get(key)
    if not schedule:
        return 1
    if on_date is None:
        return int(schedule[-1][1])
    day = pd.Timestamp(on_date).normalize()
    lot = int(schedule[0][1])
    for effective, size in schedule:
        if day >= pd.Timestamp(effective):
            lot = int(size)
        else:
            break
    return lot


def lot_timeline(ticker: str) -> list[tuple[str, int]]:
    """某隻股票嘅手數變更時間表（報告／驗收用）。"""
    return list(LOT_SIZE_SCHEDULE.get(str(ticker).strip().upper(), []))


TICKERS: List[str] = list(ASSET_UNIVERSE)


# ---------------------------------------------------------------------------
# 資料容器
# ---------------------------------------------------------------------------
@dataclass
class MarketData:
    """一次數據載入的完整結果。"""

    prices: pd.DataFrame                 # 清洗、對齊後的調整後收盤價
    source: str                          # "yfinance" / "json" / "mock"
    start: str = ""                      # 實際樣本起始日（經對齊後）
    end: str = ""                        # 實際樣本結束日
    missing_tickers: List[str] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)

    @property
    def is_simulated(self) -> bool:
        return self.source == "mock"


@dataclass(frozen=True)
class MockSpec:
    """模擬價格參數：起始價、目標年化幾何漂移、年化波動、市場連動度（beta）。"""

    start_price: float
    drift: float
    vol: float
    beta: float


# 模擬參數刻意讓不同板塊有不一樣的波動與相關性，
# 令 fallback 出來的相關性熱力圖、有效前沿仍然「像真的」。
MOCK_SPECS: Dict[str, MockSpec] = {
    "0981.HK": MockSpec(12.0, 0.06, 0.55, 1.15),    # 中芯國際：半導體，高波動成長
    "0005.HK": MockSpec(45.0, 0.06, 0.25, 0.80),    # 匯豐控股：銀行
    "1299.HK": MockSpec(95.0, 0.04, 0.30, 0.95),    # 友邦保險：保險
    "0883.HK": MockSpec(8.5, 0.10, 0.32, 1.00),     # 中海油：能源
    "0823.HK": MockSpec(75.0, 0.02, 0.22, 0.70),    # 領展房產基金：REIT，防守
    "1177.HK": MockSpec(7.0, 0.03, 0.40, 0.90),     # 中國生物製藥：醫療保健
    "6055.HK": MockSpec(15.0, 0.05, 0.40, 0.85),    # 中煙香港：煙草消費
    "2638.HK": MockSpec(7.5, 0.03, 0.16, 0.45),     # 港燈-SS：公用／防守
    "0941.HK": MockSpec(45.0, 0.05, 0.20, 0.55),    # 中國移動：電訊
    "1211.HK": MockSpec(40.0, 0.12, 0.45, 1.20),    # 比亞迪股份：新能源車
}


# ---------------------------------------------------------------------------
# 1) 下載
# ---------------------------------------------------------------------------
def _download_close(
    tickers: Sequence[str],
    start: str = DEFAULT_START,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """向 yfinance 下載日線數據；end 為「含當日」（yfinance 本身是排他的）。"""
    import yfinance as yf

    start_arg = pd.to_datetime(start).strftime("%Y-%m-%d")
    end_arg = None
    if end is not None:
        end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            list(tickers),
            start=start_arg,
            end=end_arg,
            auto_adjust=True,   # 已調整股息／拆股
            progress=False,
        )

    return _extract_close(raw, tickers)


# ---------------------------------------------------------------------------
# 2) 清洗
# ---------------------------------------------------------------------------
def clean_prices(close: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """對齊日期、處理缺失值、前向填充、刪除仍缺失的行、固定列順序。"""
    if close is None or len(close) == 0:
        return pd.DataFrame()

    df = close.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]

    # (a) 只保留資產池中的標的，並按 TICKERS 固定順序排列
    wanted = [str(t).strip().upper() for t in tickers]
    keep = [t for t in wanted if t in df.columns]
    if not keep:
        return pd.DataFrame()
    df = df.loc[:, keep]

    # (b) 轉數值、把 inf / 非正價格視為缺失
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.where(df > 0)

    # (c) 整列全空的標的（下載失敗）直接剔除
    df = df.dropna(axis=1, how="all")

    # (d) 日期索引：轉 datetime、若有時區統一轉為香港時間並去時區、去重（保留最新）、升序
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("Asia/Hong_Kong").tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "Date"

    # (e) 前向填充（處理停牌／單日缺漏），再刪除仍有缺失的行
    df = df.ffill()
    df = df.dropna(how="any")

    return df.astype(float)


# ---------------------------------------------------------------------------
# 3) 模擬數據 fallback（可復現）
# ---------------------------------------------------------------------------
def _simulate_close(
    tickers: Sequence[str],
    start: str = DEFAULT_START,
    end: Optional[str] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """用幾何布朗運動 + 共同市場因子生成可復現的模擬收盤價。

    同一組 (tickers, start, end, seed) 永遠得到同一份數據，方便報告復現。
    """
    import zlib

    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end) if end is not None else pd.Timestamp.today().normalize()
    dates = pd.bdate_range(start=start_ts, end=end_ts)   # 週一至週五（不含港股假期）
    n = len(dates)
    if n < MIN_OBSERVATIONS:
        raise ValueError("模擬區間太短，無法產生足夠的樣本")

    market_rng = np.random.default_rng(seed)
    market_shock = market_rng.normal(0.0, 1.0, n)          # 標準化共同市場因子

    columns: Dict[str, np.ndarray] = {}
    for ticker in tickers:
        code = str(ticker).strip().upper()
        spec = MOCK_SPECS.get(code, MockSpec(50.0, 0.04, 0.30, 0.90))
        # 按股票代碼決定種子，令單隻 fetch_ohlc 同整個池 fetch_market_data 產生同一條模擬路徑
        ticker_offset = zlib.crc32(code.encode("utf-8")) & 0xFFFF
        rng = np.random.default_rng(seed + 101 + ticker_offset)

        daily_vol = spec.vol / np.sqrt(TRADING_DAYS)
        # beta 用來決定「市場因子能解釋多少比例的變異」，
        # 於是任意兩隻股票的模擬相關性約等於 sqrt(share_i * share_j)，
        # 令 fallback 出來的相關性矩陣維持在港股常見的 0.3 ~ 0.7 區間。
        market_share = float(np.clip(0.60 + 0.15 * (spec.beta - 1.0), 0.45, 0.90))
        systematic = daily_vol * np.sqrt(market_share) * market_shock
        idio = daily_vol * np.sqrt(1.0 - market_share) * rng.normal(0.0, 1.0, n)

        log_ret = (
            spec.drift / TRADING_DAYS
            - 0.5 * daily_vol**2          # GBM 對數收益：保證價格永遠 > 0
            + systematic
            + idio
        )
        columns[code] = spec.start_price * np.exp(np.cumsum(log_ret))

    return pd.DataFrame(columns, index=dates)


# ---------------------------------------------------------------------------
# 4) 對外入口：下載 + 清洗 + fallback
# ---------------------------------------------------------------------------
def fetch_market_data(
    start: str = DEFAULT_START,
    end: Optional[str] = None,
    tickers: Optional[Sequence[str]] = None,
    force_mock: bool = False,
    mock_seed: int = 42,
) -> MarketData:
    """取得可直接用於 Markowitz 的價格矩陣。

    Parameters
    ----------
    start, end : str
        樣本區間（end 含當日）。end=None 表示下載至今。
    force_mock : bool
        True 時直接使用模擬數據（方便離線示範／測試）。
    """
    universe = list(tickers) if tickers else list(TICKERS)
    messages: List[str] = []
    prices = pd.DataFrame()
    source = "mock"

    if force_mock:
        messages.append("使用者勾選「強制使用模擬數據」，本頁所有數字均來自可復現的模擬價格。")
    else:
        try:
            prices = clean_prices(_download_close(universe, start=start, end=end), universe)
            if prices.empty or len(prices) < MIN_OBSERVATIONS:
                raise ValueError(f"清洗後只剩 {len(prices)} 個交易日，不足以做統計")
            source = "yfinance"
        except Exception as exc:                      # noqa: BLE001 - 任何失敗都回退
            messages.append(
                f"yfinance 下載失敗（{type(exc).__name__}: {exc}），已自動切換到模擬數據。"
            )
            prices = pd.DataFrame()

    if prices.empty:
        prices = clean_prices(
            _simulate_close(universe, start=start, end=end, seed=mock_seed), universe
        )
        source = "mock"
        if not messages:
            messages.append("已使用模擬數據。")

    missing = [t for t in universe if str(t).strip().upper() not in prices.columns]
    if missing:
        messages.append(
            "以下標的無有效數據，已從本次分析中剔除：" + "、".join(missing)
            + "（可留意是否停牌或代碼有誤）"
        )

    return MarketData(
        prices=prices,
        source=source,
        start=prices.index[0].strftime("%Y-%m-%d") if len(prices) else "",
        end=prices.index[-1].strftime("%Y-%m-%d") if len(prices) else "",
        missing_tickers=missing,
        messages=messages,
    )


# ---------------------------------------------------------------------------
# 4b) JSON 記錄：yfinance 下載一次，存 JSON，之後離線重用
# ---------------------------------------------------------------------------
# 格式：{"tickers": [...], "start": ..., "end": ..., "source": ...,
#        "prices": [{"date": "2020-01-02", "0981.HK": 12.3, ...}, ...]}
# 用 JSON 而唔係 CSV，係因為欄位 (ticker) 同日期一齊存，load 返出嚟唔會
# 搞錯列順序，而且方便報告 / 交功課時話俾老師知數據來源同區間。
def prices_to_json(prices: pd.DataFrame, source: str = "") -> str:
    """把清洗後的價格矩陣轉成 JSON 字串 (UTF-8)。"""
    import json

    frame = prices.copy()
    frame.index = pd.to_datetime(frame.index)
    # 日線用 "YYYY-MM-DD"，小時線用 "YYYY-MM-DD HH:MM"（否則會漏咗小時）。
    fmt = "%Y-%m-%d %H:%M" if len(frame) and ((frame.index.hour != 0) | (frame.index.minute != 0)).any() else "%Y-%m-%d"
    records = [
        {"date": idx.strftime(fmt), **{str(c): float(v) for c, v in row.items()}}
        for idx, row in frame.iterrows()
    ]
    payload = {
        "tickers": [str(c) for c in prices.columns],
        "start": frame.index[0].strftime(fmt) if len(frame) else "",
        "end": frame.index[-1].strftime(fmt) if len(frame) else "",
        "source": source,
        "prices": records,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def prices_from_json(text: str) -> pd.DataFrame:
    """由 prices_to_json() 的 JSON 字串還原價格矩陣。"""
    import json

    payload = json.loads(text)
    records = payload.get("prices", [])
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    frame["date"] = pd.to_datetime(frame["date"], format="ISO8601")
    frame = frame.set_index("date").sort_index()
    frame.index.name = "Date"
    tickers = payload.get("tickers") or [c for c in frame.columns]
    frame = frame.reindex(columns=tickers)
    return frame.astype(float)


def save_prices_json(prices: pd.DataFrame, path, source: str = ""):
    """把價格存成 JSON 檔（原子寫入），回傳路徑。"""
    from pathlib import Path as _Path

    p = _Path(path)
    _write_text_atomic(p, prices_to_json(prices, source=source))
    return p


def load_prices_json(path) -> pd.DataFrame:
    """由 JSON 檔讀回價格矩陣。"""
    from pathlib import Path as _Path

    return prices_from_json(_Path(path).read_text(encoding="utf-8"))


def json_metadata(path) -> dict:
    """讀 JSON 的 metadata（tickers / start / end / source），唔載入 prices。"""
    import json
    from pathlib import Path as _Path

    try:
        payload = json.loads(_Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 檔案壞掉當作冇 metadata
        return {}
    return {key: payload.get(key) for key in ("tickers", "start", "end", "source")}


def download_prices_json(
    start: str,
    end: str,
    path,
    tickers=None,
    force_mock: bool = False,
) -> MarketData:
    """用 yfinance 下載一個區間，清洗後存成 JSON，同時回傳 MarketData。
    只係下載 + 儲存，唔做任何訓練 / 優化。
    注意：如果下載失敗回退到模擬數據（同 force_mock=False），呢度會直接拋錯，
    唔會將模擬數據寫入 JSON 覆蓋真數據。
    """
    data = fetch_market_data(start=start, end=end, tickers=tickers, force_mock=force_mock)
    if data.source == "mock" and not force_mock:
        raise RuntimeError(f"下載 {start} → {end} 失敗，已回退到模擬數據，唔會寫入 {path}。請檢查網絡連線。")
    save_prices_json(data.prices, path, source=data.source)
    return data


# ---------------------------------------------------------------------------
# 4c) 鎖定數據的唯一入口：先讀 JSON，冇先下載
# ---------------------------------------------------------------------------
# app.py / check_*.py / backtest_2025.py 全部經呢兩個函數攞數據，
# 唔會直接 call yfinance。報告可以咁講：
#   "數據由 download_data.py 用 yfinance 下載，存成 JSON；
#    之後所有程式都係讀嗰個 JSON 檔。"
def load_locked_prices(force_mock: bool = False, data_dir: str = "data") -> MarketData:
    """讀取訓練期 (2020-01-01 → 2024-12-31) 價格。
    優先讀 data/train_prices_2020_2024.json；檔案唔存在或損毀先至下載並儲存。
    force_mock=True 時直接用模擬數據 (離線驗收用)。
    """
    from pathlib import Path as _Path

    train_path = _Path(data_dir) / "train_prices_2020_2024.json"
    if force_mock:
        return fetch_market_data(start=TRAIN_START, end=TRAIN_END, force_mock=True)
    if train_path.exists():
        try:
            meta_src = str(json_metadata(train_path).get("source") or "")
            prices = load_prices_json(train_path)
            if not prices.empty:
                source = "mock" if "mock" in meta_src.lower() else "json"
                return MarketData(
                    prices=prices,
                    source=source,
                    start=prices.index[0].strftime("%Y-%m-%d"),
                    end=prices.index[-1].strftime("%Y-%m-%d"),
                    messages=[f"數據來自 {train_path}，由 download_data.py 用 yfinance 下載 "
                              f"({TRAIN_START} → {TRAIN_END})，本程式冇直接下載。"],
                )
        except (ValueError, KeyError, OSError):
            pass  # 壞檔則重新下載
    return download_prices_json(TRAIN_START, TRAIN_END, train_path, force_mock=False)


def load_test_prices(force_mock: bool = False, data_dir: str = "data") -> MarketData:
    """讀取測試期 (2025-01-01 → 2025-12-31) 價格，做法同上。
    呢個函數只係畀 backtest_2025.py 評估用，訓練程式絕對唔會 call 佢。
    """
    from pathlib import Path as _Path

    test_path = _Path(data_dir) / "test_prices_2025.json"
    if force_mock:
        return fetch_market_data(start=TEST_START, end=TEST_END, force_mock=True)
    if test_path.exists():
        try:
            meta_src = str(json_metadata(test_path).get("source") or "")
            prices = load_prices_json(test_path)
            if not prices.empty:
                source = "mock" if "mock" in meta_src.lower() else "json"
                return MarketData(
                    prices=prices,
                    source=source,
                    start=prices.index[0].strftime("%Y-%m-%d"),
                    end=prices.index[-1].strftime("%Y-%m-%d"),
                    messages=[f"數據來自 {test_path}，由 download_data.py 用 yfinance 下載 "
                              f"({TEST_START} → {TEST_END})，只用作評估，唔用嚟訓練。"],
                )
        except (ValueError, KeyError, OSError):
            pass  # 壞檔則重新下載
    return download_prices_json(TEST_START, TEST_END, test_path, force_mock=False)


# ---------------------------------------------------------------------------
# 4d) 小時數據 (2025 年回測專用)
# ---------------------------------------------------------------------------
# yfinance 小時線 (1h)：港股每個交易日 7 個 bar，以開始時間標記
# (09:30 / 10:30 / 11:30 / 12:30 / 13:30 / 14:30 / 15:30)，最後一枝（15:30，
# 覆蓋 15:30–16:00）嘅收市價即係 16:00 收市價；2025 年全年每隻 1,710 枝。
# 訓練期 (2020-2024) 繼續用日線，只有 2025 年回測用小時線。
# 注意：yfinance 1h 返嚟嘅係未調整股息嘅 raw 價，要用 adjust_hourly_with_daily()
# 用日線調整價逐日校正（見下面），先至同日線同一個口徑。
HOURLY_TEST_FILE = "test_prices_2025_hourly.json"


def _download_close_hourly(tickers, start: str, end: str) -> pd.DataFrame:
    """向 yfinance 下載小時線收盤價（1h，raw，未調整股息——要再經
    adjust_hourly_with_daily() 用日線調整價校正）。"""
    import yfinance as yf

    start_arg = pd.to_datetime(start).strftime("%Y-%m-%d")
    end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            list(tickers),
            start=start_arg,
            end=end_arg,
            interval="1h",
            auto_adjust=False,  # 1h 即使開 auto_adjust 都係 raw 價，之後用人手校正
            progress=False,
        )
    return _extract_close(raw, tickers)


def adjust_hourly_with_daily(hourly_raw: pd.DataFrame, daily_adj: pd.DataFrame) -> pd.DataFrame:
    """將小時線 (raw, 未調整股息) 用日線調整後收盤價校正。

    原因：yfinance 嘅 1h 數據即使開咗 auto_adjust=True，返嚟嘅都係未調整股息
    嘅 raw 價（實測 2025 年高息股——例如 0883.HK 小時線最後一個 bar 比日線調整價高
    約一成，0941.HK／2638.HK 等公用／電訊股亦有明顯差距；唔派息或派息極少嘅
    0981.HK、1211.HK 差異接近 0%）。如果直接用 raw 小時線做回測，股息會唔見咗，
    回報會低估，同日線版唔可以直接比較。
    做法：每日調整因子 = 當日日線調整價 / 當日小時線最後一個 bar 嘅 raw 價，
    同一日所有小時 bar 乘同一個因子。咁樣日內走勢不變，而每日收市價會同
    日線調整價完全一致（派息、拆股都會計入）。
    """
    hourly = hourly_raw.copy()
    if hourly.empty:
        return hourly
    daily = daily_adj.copy()
    daily.index = pd.to_datetime(daily.index)
    if getattr(daily.index, "tz", None) is not None:
        daily.index = daily.index.tz_convert("Asia/Hong_Kong").tz_localize(None)
    daily.index = daily.index.normalize()
    daily = daily[~daily.index.duplicated(keep="last")].sort_index()

    common_days = pd.to_datetime(hourly.index.date).intersection(pd.to_datetime(daily.index.date))
    factors: dict = {}
    for day in common_days:
        day = pd.Timestamp(day)
        last_raw = hourly.loc[hourly.index.date == day.date()].iloc[-1]
        adj = daily.loc[day]
        for col in hourly.columns:
            if col in daily.columns:
                raw_val = float(last_raw[col])
                adj_val = float(adj[col])
                if np.isfinite(raw_val) and raw_val > 0 and np.isfinite(adj_val) and adj_val > 0:
                    factors.setdefault(col, {})[day.date()] = adj_val / raw_val
    out = hourly.copy()
    for col in out.columns:
        col_factors = factors.get(col)
        if not col_factors:
            continue
        f = pd.Series(
            [col_factors.get(ts.date(), np.nan) for ts in out.index],
            index=out.index,
            dtype=float,
        ).ffill().bfill().fillna(1.0)
        out[col] = out[col].astype(float) * f
    return out


def download_hourly_prices_json(start: str, end: str, path, tickers=None, force_mock: bool = False) -> MarketData:
    """下載 2025 年小時線，清洗後存成 JSON，同時回傳 MarketData。"""
    universe = list(tickers) if tickers else list(TICKERS)
    if force_mock:
        data = fetch_market_data(start=start, end=end, tickers=universe, force_mock=True)
        hourly = _daily_to_hourly_mock(data.prices)
        save_prices_json(hourly, path, source="mock-hourly")
        return MarketData(prices=hourly, source="mock-hourly", start=hourly.index[0].strftime("%Y-%m-%d %H:%M"),
                          end=hourly.index[-1].strftime("%Y-%m-%d %H:%M"), messages=["模擬小時數據 (每日收盤價重複 7 個小時 bar)。"])
    prices = clean_prices(_download_close_hourly(universe, start, end), universe)
    if prices.empty:
        raise ValueError("小時線下載後清洗為空")
    # 校正股息：yfinance 1h 係 raw 價，必須用真實日線調整價校正，失敗時直接報錯而非靜默回退模擬價。
    daily_adj = clean_prices(_download_close(universe, start=start, end=end), universe)
    if daily_adj.empty:
        raise RuntimeError("無法下載真實日線調整價來校正小時線，中止寫入以避免數據污染。")
    prices = adjust_hourly_with_daily(prices, daily_adj)
    save_prices_json(prices, path, source="yfinance-1h")
    return MarketData(
        prices=prices, source="yfinance-1h",
        start=prices.index[0].strftime("%Y-%m-%d %H:%M"),
        end=prices.index[-1].strftime("%Y-%m-%d %H:%M"),
        messages=[f"小時線數據來自 {path}，由 download_data.py 用 yfinance (1h) 下載並用日線調整價校正。"],
    )


def _daily_to_hourly_mock(daily: pd.DataFrame) -> pd.DataFrame:
    """Mock 用：將日線重複成每交易日 7 個小時 bar (09:30~15:30 HKT)，價格 = 當日收盤價。"""
    hours = [(9, 30), (10, 30), (11, 30), (12, 30), (13, 30), (14, 30), (15, 30)]
    rows, idx = [], []
    for day, row in daily.iterrows():
        day = pd.to_datetime(day)
        for h, m in hours:
            idx.append(day.replace(hour=h, minute=m))
            rows.append(row.values)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx), columns=daily.columns)


# ---------------------------------------------------------------------------
# 4d) 恆生指數 (^HSI)：2025 年回測嘅比較基準
# ---------------------------------------------------------------------------
# 來源係 yfinance（指數代號 ^HSI），`download_data.py` 會將佢存成
# data/hsi_2025.json，app 優先讀 JSON，冇檔先即時下載。2025 年全年回報
# （2025-01-02 收市 19,623.32 → 2025-12-31 收市 25,630.54）係 +30.61%。
HSI_TICKER = "^HSI"
HSI_FILE = "hsi_2025.json"
HSI_START = TEST_START
# end 設做 TEST_END (2025-12-31)；fetch_hsi_prices 內部已加 +1 日給 yfinance exclusive end，
# 避免 mock 模式誤把 2026-01-01 納入 2025 測試期。
HSI_END = TEST_END


def fetch_hsi_prices(start: str = HSI_START, end: str = HSI_END) -> pd.Series:
    """由 yfinance 下載恆生指數日線收市價（^HSI，auto_adjust=True，Series，index 為日期）。"""
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download("^HSI", start=start, end=(pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                          auto_adjust=True, progress=False)
    series = _extract_close(raw, [HSI_TICKER])[HSI_TICKER]
    series = series.astype(float).dropna()
    series.name = "HSI"
    return series.sort_index()


def _simulate_hsi_prices() -> pd.Series:
    """生成 2025 年模擬恆生指數日線序列（供 force_mock 模式與離線測試用）。"""
    series = _simulate_close([HSI_TICKER], start=HSI_START, end=TEST_END, seed=42)[HSI_TICKER]
    series = series / float(series.iloc[0]) * 19623.32
    series.name = "HSI"
    return series.sort_index()


def download_hsi_json(path, force_mock: bool = False) -> pd.Series:
    """下載恆指 2025 年日線並存成 JSON（用 prices_to_json 嘅同一格式）。"""
    if force_mock:
        series = _simulate_hsi_prices()
        source = "mock"
    else:
        series = fetch_hsi_prices()
        source = "yfinance"
    frame = series.to_frame(HSI_TICKER)
    save_prices_json(frame, path, source=f"{source}-hsi")
    return series


def load_hsi_prices(data_dir: str = "data", force_mock: bool = False) -> pd.Series:
    """讀恆指 2025 年日線：force_mock 時回傳模擬恆指；否則優先讀 data/hsi_2025.json，冇檔或損毀先即時下載。"""
    from pathlib import Path as _Path

    if force_mock:
        return _simulate_hsi_prices()

    hsi_path = _Path(data_dir) / HSI_FILE
    if hsi_path.exists():
        try:
            frame = prices_from_json(hsi_path.read_text(encoding="utf-8"))
            if not frame.empty:
                series = frame.iloc[:, 0].astype(float)
                series.name = "HSI"
                return series.sort_index()
        except (ValueError, KeyError, OSError):
            pass
    return fetch_hsi_prices()


# ---------------------------------------------------------------------------
# 4e) 恆指 **總回報** 基準（2026-11-16 新增）
# ---------------------------------------------------------------------------
# 為何要另一個基準：^HSI 係**價格指數**（只計股價變動，唔計股息），
# 而本專案嘅資產價格用 yfinance auto_adjust=True（已把股息再投入）。
# 用價格指數去比含息組合，等於白送組合每年 4–5 個百分點（實測 2025 年池內 10 隻
# 「調整價回報 − 原價回報」平均 +4.88pp，0005.HK 差 9.08pp）。
#
# 做法：用盈富基金 2800.HK（追蹤恆生指數、派息再投資）嘅**調整後**價格做代理。
# 實測 2025 年：2800.HK 調整價 +34.58%，原價 +30.54%，^HSI +30.61%——
# 差距 ~4pp 正好就係恆指成分股股息率，同上面嘅推算一致。
# 呢個係「代理」而唔係官方恆指總回報指數（^HSITR yfinance 冇數據），報告要寫清楚。
HSI_TOTAL_TICKER = "2800.HK"
HSI_TOTAL_FILE = "hsi_total_2025.json"


def fetch_hsi_total_prices(start: str = HSI_START, end: str = HSI_END) -> pd.Series:
    """下載盈富基金 2800.HK 嘅調整後收市價（含股息再投資），做恆指總回報代理。"""
    import yfinance as yf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(HSI_TOTAL_TICKER,
                          start=start,
                          end=(pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                          auto_adjust=True, progress=False)
    series = _extract_close(raw, [HSI_TOTAL_TICKER])[HSI_TOTAL_TICKER]
    series = series.astype(float).dropna()
    series.name = "HSI_TOTAL"
    return series.sort_index()


def _simulate_hsi_total_prices() -> pd.Series:
    """生成 2025 年模擬恆指總回報代理（於模擬恆指上累進 +4% 年化股息）。"""
    base = _simulate_close([HSI_TICKER], start=HSI_START, end=TEST_END, seed=42)[HSI_TICKER]
    div_factor = 1.04 ** (np.arange(len(base)) / TRADING_DAYS)
    series = (base / float(base.iloc[0]) * 100.0) * div_factor
    series.name = "HSI_TOTAL"
    return series.sort_index()


def download_hsi_total_json(path, force_mock: bool = False) -> pd.Series:
    """下載恆指總回報代理並存成 JSON（同 prices_to_json 同一格式）。"""
    if force_mock:
        series = _simulate_hsi_total_prices()
        source = "mock"
    else:
        series = fetch_hsi_total_prices()
        source = "yfinance"
    frame = series.to_frame(HSI_TOTAL_TICKER)
    save_prices_json(frame, path, source=f"{source}-hsi-total")
    return series


def load_hsi_total_prices(data_dir: str = "data", force_mock: bool = False) -> pd.Series:
    """讀恆指總回報代理（2800.HK）：force_mock 時回傳模擬序列；否則優先讀本地 JSON，冇檔或損毀就即時下載。"""
    from pathlib import Path as _Path

    if force_mock:
        return _simulate_hsi_total_prices()

    path = _Path(data_dir) / HSI_TOTAL_FILE
    if path.exists():
        try:
            frame = prices_from_json(path.read_text(encoding="utf-8"))
            if not frame.empty:
                series = frame.iloc[:, 0].astype(float)
                series.name = "HSI_TOTAL"
                return series.sort_index()
        except (ValueError, KeyError, OSError):
            pass
    return fetch_hsi_total_prices()


# ---------------------------------------------------------------------------
# 4g) 成交量數據（2026-11-12 新增：BOLL 突破買入的量價確認）
# ---------------------------------------------------------------------------
# 價格 JSON 只存收市價，冇成交量；但「突破上軌要量能配合」需要 Volume。
# 呢條係獨立嘅數據流（同樣由 download_data.py 下載、存 JSON），
# 覆蓋 TRAIN_START → TEST_END，因為計 20 日均量要用到訓練期歷史，
# 只存 2025 年會令年頭幾十個交易日冇均量、過濾失效。
VOLUME_FILE = "volume_2020_2025.json"
VOLUME_START = TRAIN_START
VOLUME_END = TEST_END


def _extract_volume(raw: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """由 yfinance 回傳值抽出成交量矩陣（欄位結構同 `_extract_close`，只係欄位名改做 Volume）。"""
    if raw is None or len(raw) == 0:
        raise ValueError("yfinance 回傳空 DataFrame")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(map(str, raw.columns.get_level_values(0)))
        level1 = set(map(str, raw.columns.get_level_values(1)))
        if "Volume" in level0:
            volume = raw.xs("Volume", axis=1, level=0)
        elif "Volume" in level1:
            volume = raw.xs("Volume", axis=1, level=1)
        else:
            raise ValueError("yfinance 回傳欄位缺少 Volume")
    else:
        if "Volume" not in raw.columns:
            raise ValueError("yfinance 回傳欄位缺少 Volume")
        volume = raw["Volume"]

    if isinstance(volume, pd.Series):
        volume = volume.to_frame()
    volume = volume.copy()
    volume.columns = [str(c).strip().upper() for c in volume.columns]
    if volume.shape[1] == 1 and len(tickers) == 1:
        volume.columns = [str(tickers[0]).strip().upper()]
    return volume


def clean_volume(volume: pd.DataFrame, tickers: Sequence[str]) -> pd.DataFrame:
    """成交量清洗：對齊資產池順序、日期去重升序、缺失填 0（唔 dropna，保留完整交易日曆）。

    同價格唔同：成交量 0 係有意義嘅（停牌／全日冇成交），唔當缺失處理。
    """
    if volume is None or len(volume) == 0:
        return pd.DataFrame()

    df = volume.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    wanted = [str(t).strip().upper() for t in tickers]
    keep = [t for t in wanted if t in df.columns]
    if not keep:
        return pd.DataFrame()
    df = df.loc[:, keep]
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("Asia/Hong_Kong").tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "Date"
    return df.clip(lower=0.0).fillna(0.0).astype(float)


def fetch_volume(
    tickers: Optional[Sequence[str]] = None,
    start: str = VOLUME_START,
    end: str = VOLUME_END,
    force_mock: bool = False,
) -> pd.DataFrame:
    """下載日線成交量（股數）。mock 模式用固定種子生成對數常態成交量。"""
    universe = list(tickers) if tickers else list(TICKERS)

    if force_mock:
        prices = _simulate_close(universe, start=start, end=end)
        rng = np.random.default_rng(2026)
        volume = pd.DataFrame(
            rng.lognormal(mean=15.0, sigma=0.45, size=prices.shape),
            index=prices.index,
            columns=prices.columns,
        )
        return clean_volume(volume, universe)

    import yfinance as yf

    start_arg = pd.to_datetime(start).strftime("%Y-%m-%d")
    end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = yf.download(
            universe,
            start=start_arg,
            end=end_arg,
            auto_adjust=True,
            progress=False,
        )
    return clean_volume(_extract_volume(raw, universe), universe)


def download_volume_json(
    start: str,
    end: str,
    path,
    tickers=None,
    force_mock: bool = False,
) -> pd.DataFrame:
    """下載成交量並存成 JSON（同價格 JSON 一個格式），回傳清洗後矩陣。

    同 download_prices_json 一樣：非 force_mock 之下失敗會拋錯，唔會用 mock 覆蓋真數據。
    """
    volume = fetch_volume(tickers=tickers, start=start, end=end, force_mock=force_mock)
    if volume.empty:
        raise RuntimeError(f"下載 {start} → {end} 成交量失敗（空矩陣），唔會寫入 {path}。")
    if not force_mock:
        # 全 0 代表下載失敗（真股票唔會全部日期都冇成交）
        if float(volume.to_numpy().sum()) <= 0:
            raise RuntimeError(f"下載 {start} → {end} 成交量全部係 0，唔會寫入 {path}。")
    save_prices_json(volume, path, source="mock" if force_mock else "yfinance-volume")
    return volume


def load_locked_volume(force_mock: bool = False, data_dir: str = "data") -> pd.DataFrame:
    """讀成交量（2020-01-01 → 2025-12-31）：優先讀 JSON，冇檔先下載並儲存。

    回傳 index = 交易日、columns = 股票代碼 的成交量矩陣。
    檔案唔存在而且下載失敗時，回傳空 DataFrame（呼叫方會自動退化成「唔做量能過濾」）。
    """
    from pathlib import Path as _Path

    if force_mock:
        return fetch_volume(force_mock=True)

    volume_path = _Path(data_dir) / VOLUME_FILE
    if volume_path.exists():
        try:
            frame = load_prices_json(volume_path)
            if not frame.empty:
                return frame.reindex(columns=[t for t in TICKERS if t in frame.columns])
        except (ValueError, KeyError, OSError):
            pass  # 壞檔則重新下載或回傳空矩陣
    try:
        return download_volume_json(VOLUME_START, VOLUME_END, volume_path, force_mock=False)
    except Exception:  # noqa: BLE001 - 冇成交量仍然可以行（量能過濾自動關閉）
        return pd.DataFrame()


def load_test_hourly_prices(force_mock: bool = False, data_dir: str = "data") -> MarketData:
    """讀取 2025 年小時線價格 (2025-01-01 → 2025-12-31)。
    優先讀 data/test_prices_2025_hourly.json；檔案唔存在先至下載並儲存。
    訓練程式絕對唔會 call 呢個函數。
    """
    from pathlib import Path as _Path

    hourly_path = _Path(data_dir) / HOURLY_TEST_FILE
    if force_mock:
        # 模擬數據只回傳、唔寫檔（2026-11-12 修）：舊寫法經 download_hourly_prices_json
        # 會將 mock 小時線寫入 data/test_prices_2025_hourly.json，覆蓋真實數據——
        # 之後 load 嗰陣見到 source=mock-hourly 又會觸發重新下載，但 2025 年初嘅
        # 1h 數據已經唔可以完整攞返（實測只攞到 9 月之後），等於永久抌咗成個 2025 年頭嘅小時線。
        data = fetch_market_data(start=TEST_START, end=TEST_END, force_mock=True)
        hourly = _daily_to_hourly_mock(data.prices)
        return MarketData(prices=hourly, source="mock-hourly",
                          start=hourly.index[0].strftime("%Y-%m-%d %H:%M") if len(hourly) else "",
                          end=hourly.index[-1].strftime("%Y-%m-%d %H:%M") if len(hourly) else "",
                          messages=["模擬小時數據 (每日收盤價重複 7 個小時 bar)。"])
    if hourly_path.exists():
        # 防靜默用錯數據（2026-11-12 修）：如果 JSON 係 mock-hourly（把日收盤價重複 7 次），
        # 價格同真實日線完全脫節（實測差 40–93%），用佢跑回測等於用假價交易。
        # 一旦發現就自動重新下載真實小時線，唔會靜默回傳。
        source = str(json_metadata(hourly_path).get("source") or "")
        if "mock" in source.lower():
            import sys as _sys
            print(f"[WARN] {hourly_path} 係模擬數據（source={source}），自動重新下載真實小時線…",
                  file=_sys.stderr)
            return download_hourly_prices_json(TEST_START, TEST_END, hourly_path, force_mock=False)
        try:
            prices = load_prices_json(hourly_path)
            if not prices.empty:
                return MarketData(
                    prices=prices, source="json-1h",
                    start=prices.index[0].strftime("%Y-%m-%d %H:%M"),
                    end=prices.index[-1].strftime("%Y-%m-%d %H:%M"),
                    messages=[f"小時線數據來自 {hourly_path}，由 download_data.py 用 yfinance (1h) 下載 "
                              f"({TEST_START} → {TEST_END})，訓練繼續用日線。"],
                )
        except (ValueError, KeyError, OSError):
            pass  # 壞檔則重新下載
    return download_hourly_prices_json(TEST_START, TEST_END, hourly_path, force_mock=False)


# ---------------------------------------------------------------------------
# 5) 收益率與風險統計
# ---------------------------------------------------------------------------
def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """日簡單收益率 r_t = P_t / P_{t-1} - 1（首行刪除）。"""
    return prices.pct_change(fill_method=None).dropna(how="any")


def annualized_mean_returns(returns: pd.DataFrame) -> pd.Series:
    """年化平均收益（算術平均 × 250），作為 Markowitz 的預期收益向量。"""
    return returns.mean() * TRADING_DAYS


def annualized_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """年化協方差矩陣（日協方差 × 250）。"""
    return returns.cov() * TRADING_DAYS


def annualized_volatility(returns: pd.DataFrame) -> pd.Series:
    """年化波動率。"""
    return returns.std(ddof=1) * np.sqrt(TRADING_DAYS)


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """日收益率的相關性矩陣。"""
    return returns.corr()


def normalized_prices(prices: pd.DataFrame, base: float = 100.0) -> pd.DataFrame:
    """歸一化價格（首日 = base），方便比較不同價位的走勢。"""
    if prices.empty:
        return prices
    return prices.divide(prices.iloc[0]).multiply(base)


def max_drawdown(prices: pd.Series) -> float:
    """樣本內最大回撤（負數，例如 -0.42 代表 -42%）。"""
    series = pd.Series(prices).dropna()
    if series.empty:
        return float("nan")
    peak = series.cummax()
    return float((series / peak - 1.0).min())


def summary_table(prices: pd.DataFrame, risk_free: float = RISK_FREE_RATE) -> pd.DataFrame:
    """年化收益／波動／Sharpe／累計收益／最大回撤的匯總表（每行一隻股票）。"""
    cols = [
        "名稱", "年化平均收益", "年化波動", f"Sharpe (rf={risk_free:.0%})",
        "樣本內累計收益", "樣本內 CAGR", "樣本內最大回撤",
    ]
    if prices.empty:
        return pd.DataFrame(columns=cols, index=pd.Index([], name="股票代碼"))
    returns = daily_returns(prices)
    ann_ret = annualized_mean_returns(returns)
    ann_vol = annualized_volatility(returns)
    total_ret = prices.iloc[-1] / prices.iloc[0] - 1.0
    if len(returns) > 0:
        years = len(returns) / TRADING_DAYS
        cagr = (prices.iloc[-1] / prices.iloc[0]) ** (1.0 / years) - 1.0
    else:
        cagr = pd.Series(np.nan, index=prices.columns)
    mdd = prices.apply(max_drawdown)
    sharpe = (ann_ret - risk_free) / ann_vol.replace(0.0, np.nan)

    table = pd.DataFrame(
        {
            "名稱": [ASSET_UNIVERSE.get(col, "") for col in prices.columns],
            "年化平均收益": ann_ret,
            "年化波動": ann_vol,
            f"Sharpe (rf={risk_free:.0%})": sharpe,
            "樣本內累計收益": total_ret,
            "樣本內 CAGR": cagr,
            "樣本內最大回撤": mdd,
        },
        index=pd.Index(prices.columns, name="股票代碼"),
    )
    return table


def dataset_overview(prices: pd.DataFrame) -> Dict[str, object]:
    """給 UI 的數據概覽（樣本長度、區間、標的數目）。"""
    if prices.empty:
        return {"n_days": 0, "n_assets": 0, "start": "", "end": ""}
    return {
        "n_days": int(len(prices)),
        "n_assets": int(prices.shape[1]),
        "start": prices.index[0].strftime("%Y-%m-%d"),
        "end": prices.index[-1].strftime("%Y-%m-%d"),
    }
