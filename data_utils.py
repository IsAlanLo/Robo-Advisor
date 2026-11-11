"""數據層：港股資產池下載、清洗、收益率與風險統計（階段 1）。

設計原則
--------
* 只用富途 OpenAPI 抓日線 Close（K_DAY，AuType.QFQ 前復權，價格已按股息／拆股調整）。
  2026-11-11 起唯一數據源，取代 yfinance：先開 OpenD 並登入富途戶口
  （預設 127.0.0.1:11111），再跑 download_data.py。
* 任何網絡或 API 異常都不會讓程式崩潰：自動回退到「可復現的模擬價格」，
  並以 source="mock" 明確標註，UI 會顯示「模擬數據」警告。
* 對外只回傳純 pandas / numpy 物件，階段 2（Markowitz）與階段 3（ML）
  直接複用同一份數據與同一組統計函數，不需要重寫下載邏輯。
"""

from __future__ import annotations

import time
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

# 固定資產池：股票代號（"1024.HK" 格式）-> 中文名稱。富途用另一種格式（HK.01024），見 yf_to_futu。
# 港股代碼必須是 4 位數字 + .HK（例如 0700.HK，不可寫成 700.HK）。
ASSET_UNIVERSE: Dict[str, str] = {
    "1024.HK": "快手-W",
    "6823.HK": "香港電訊",
    "0002.HK": "中電控股",
    "0941.HK": "中國移動",
    "1299.HK": "友邦保險",
    "0883.HK": "中國海洋石油",
    "9868.HK": "小鵬汽車-W",
    "3690.HK": "美團-W",
    "0005.HK": "匯豐控股",
    "0700.HK": "騰訊控股",
}

# 固定列順序：清洗後 DataFrame 一律按此順序排列，避免下游優化器權重對錯位。
# 每手股數 (board lot，港交所規定，資料來源：HKEX 期權／期貨合約表，
# Contract Size ÷ Number of Board Lots；例如 1024 快手合約 500 股 = 5 手 → 每手 100 股)。
# 買賣必須以「手」為單位，唔可以買碎股 (odd lot)。
LOT_SIZES = {
    "1024.HK": 100,   # 快手-W
    "6823.HK": 1000,  # 香港電訊
    "0002.HK": 500,   # 中電控股
    "0941.HK": 500,   # 中國移動
    "1299.HK": 200,   # 友邦保險
    "0883.HK": 1000,  # 中國海洋石油
    "9868.HK": 100,   # 小鵬汽車-W
    "3690.HK": 100,   # 美團-W
    "0005.HK": 400,   # 匯豐控股
    "0700.HK": 100,   # 騰訊控股
}


# ---------------------------------------------------------------------------
# 富途 OpenAPI（2026-11-11 起唯一數據源，取代 yfinance）
# ---------------------------------------------------------------------------
# 用法：先跑 OpenD 並登入富途戶口（預設 127.0.0.1:11111），再跑 download_data.py。
# 所有 K 線都用 AuType.QFQ（前復權），日線同小時線用同一個調整口徑，
# 所以小時線唔使再用人手校正（yfinance 年代要 adjust_hourly_with_daily）。
# 恆生指數代號 HK.800000。
FUTU_HOST = "127.0.0.1"
FUTU_PORT = 11111
FUTU_HSI_CODE = "HK.800000"


def yf_to_futu(ticker: str) -> str:
    """代號轉換：1024.HK → HK.01024（5 位、前面補 0）。"""
    code = str(ticker).split(".")[0]
    return f"HK.{code:0>5}"


def _futu_connect(host: str = FUTU_HOST, port: int = FUTU_PORT):
    """連去本地 OpenD。連唔到唔會即刻死，request_history_kline 會回傳錯誤，
    _futu_kline 會將佢轉做清楚嘅 RuntimeError（叫使用者開 OpenD 並登入）。"""
    try:
        from futu import OpenQuoteContext
    except ImportError as exc:
        raise RuntimeError("搵唔到 futu 套件，請先跑：pip install futu-api") from exc
    return OpenQuoteContext(host=host, port=port)


def _futu_kline(ctx, futu_code: str, start: str, end: str, ktype) -> pd.DataFrame:
    """由富途攞一隻證券指定區間嘅全部 K 線（自動分頁，每次最多 1000 枝）。
    回傳 DataFrame：index=時間（無時區、香港時間），欄位 Open/High/Low/Close/Volume。"""
    from futu import AuType, RET_OK

    frames = []
    page_req_key = None
    while True:
        ret, data, page_req_key = ctx.request_history_kline(
            futu_code, start=start, end=end, ktype=ktype,
            autype=AuType.QFQ, max_count=1000, page_req_key=page_req_key,
        )
        if ret != RET_OK:
            raise RuntimeError(
                f"富途 {futu_code} 下載失敗：{data}。"
                f"請檢查 OpenD 係咪開咗並登入（{FUTU_HOST}:{FUTU_PORT}）。"
            )
        if data is None or data.empty:
            break
        bar = pd.DataFrame({
            "Open": pd.to_numeric(data["open"], errors="coerce").to_numpy(dtype=float),
            "High": pd.to_numeric(data["high"], errors="coerce").to_numpy(dtype=float),
            "Low": pd.to_numeric(data["low"], errors="coerce").to_numpy(dtype=float),
            "Close": pd.to_numeric(data["close"], errors="coerce").to_numpy(dtype=float),
            "Volume": pd.to_numeric(data["volume"], errors="coerce").to_numpy(dtype=float),
        }, index=pd.to_datetime(data["time_key"]))
        frames.append(bar)
        if page_req_key is None:
            break
        time.sleep(0.5)
    if not frames:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = pd.concat(frames).sort_index()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Hong_Kong").tz_localize(None)
    out.index = idx
    return out[~out.index.duplicated(keep="last")]


def fetch_ohlc(
    ticker: str,
    start: str = TRAIN_START,
    end: str = TEST_END,
    force_mock: bool = False,
) -> pd.DataFrame:
    """下載一隻股票的 OHLCV（開／高／低／收／成交量），用嚟畫 K 線圖。
    用富途 OpenAPI K_DAY（AuType.QFQ 前復權，已調整股息與拆股），同收盤價來源一致。
    mock 模式用日線收盤價合成：開 = 上日收市，高／低 = 當日收市上下 0.5%，成交量 = 0。
    回傳欄位：Open / High / Low / Close / Volume，index 為交易日。
    """
    ticker = str(ticker).strip().upper()
    if force_mock:
        close = _simulate_close([ticker], start=start, end=end)[ticker]
        prev = close.shift(1).fillna(close.iloc[0])
        return pd.DataFrame({
            "Open": prev,
            "High": close * 1.005,
            "Low": close * 0.995,
            "Close": close,
            "Volume": 0,
        }, index=close.index)
    from futu import KLType

    end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ctx = _futu_connect()
    try:
        out = _futu_kline(ctx, yf_to_futu(ticker), start, end_arg, KLType.K_DAY)
    finally:
        ctx.close()
    if out.empty:
        raise ValueError(f"富途冇 {ticker} 喺 {start} → {end} 嘅 OHLC 數據")
    out = out.sort_index()
    return out.loc[out.index <= pd.to_datetime(end)]


def fetch_ohlc_hourly(
    ticker: str,
    start: str = TEST_START,
    end: str = TEST_END,
    force_mock: bool = False,
) -> pd.DataFrame:
    """下載一隻股票 2025 年嘅小時線 OHLCV（K_60M，QFQ 前復權），用嚟畫小時 K 線圖。
    富途 K_60M 每日 6 枝，以結束時間標記（10:30 / 11:30 / 12:00 / 14:00 / 15:00 / 16:00），
    最後一枝係收市價。mock 模式用日線收盤價合成（開 = 上一小時收市，高／低 = 當日收市上下 0.5%，成交量 = 0）。
    回傳欄位：Open / High / Low / Close / Volume，index 為小時時間戳。
    """
    ticker = str(ticker).strip().upper()
    if force_mock:
        daily = _simulate_close([ticker], start=start, end=end)[ticker]
        hourly_close = _daily_to_hourly_mock(daily.to_frame(ticker))[ticker]
        prev = hourly_close.shift(1).fillna(hourly_close.iloc[0])
        return pd.DataFrame({
            "Open": prev,
            "High": hourly_close * 1.005,
            "Low": hourly_close * 0.995,
            "Close": hourly_close,
            "Volume": 0,
        }, index=hourly_close.index)
    from futu import KLType

    end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ctx = _futu_connect()
    try:
        out = _futu_kline(ctx, yf_to_futu(ticker), start, end_arg, KLType.K_60M)
    finally:
        ctx.close()
    if out.empty:
        raise ValueError(f"富途冇 {ticker} 喺 {start} → {end} 嘅小時線 OHLC 數據")
    out = out.sort_index()
    return out.loc[out.index < pd.to_datetime(end) + pd.Timedelta(days=1)]


def _ohlc_json_path(ticker: str, hourly: bool, data_dir: str = "data") -> "_Path":
    from pathlib import Path as _Path

    name = f"ohlc_hourly_{ticker}.json" if hourly else f"ohlc_{ticker}.json"
    return _Path(data_dir) / name


def ohlc_to_json(df: pd.DataFrame, ticker: str, start: str, end: str, source: str) -> str:
    """把 OHLC DataFrame 轉成 JSON 字串（日K 日期用 %Y-%m-%d，小時K 用 %Y-%m-%d %H:%M）。"""
    import json

    rows = []
    for ts, row in df.iterrows():
        fmt = "%Y-%m-%d %H:%M" if (ts.hour or ts.minute) else "%Y-%m-%d"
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
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date").sort_index()
    frame.index.name = "Date"
    return frame[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def load_ohlc_cached(
    ticker: str,
    start: str = TRAIN_START,
    end: str = TEST_END,
    force_mock: bool = False,
    data_dir: str = "data",
) -> pd.DataFrame:
    """讀本地日K OHLC 快取（data/ohlc_<ticker>.json），冇檔先至由富途下載並存檔。
    快取按（ticker, start, end）認；壞檔或唔啱請求就重新下載。force_mock 時唔讀唔寫檔。
    第一次開某隻股票會下載一次（存檔），之後開 app（甚至 restart）都直接讀檔，唔使再上網。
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
                    and payload.get("end") == end):
                df = ohlc_from_json(text)
                if not df.empty and list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]:
                    return df
        except (ValueError, KeyError, OSError):
            pass  # 壞檔就當冇，重新下載
    df = fetch_ohlc(ticker, start=start, end=end)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ohlc_to_json(df, ticker, start, end, source="futu"), encoding="utf-8")
    return df


def load_ohlc_hourly_cached(
    ticker: str,
    start: str = TEST_START,
    end: str = TEST_END,
    force_mock: bool = False,
    data_dir: str = "data",
) -> pd.DataFrame:
    """讀本地小時線 OHLC 快取（data/ohlc_hourly_<ticker>.json），冇檔先至由富途下載並存檔。
    規則同 load_ohlc_cached 一樣：第一次開某隻股票會下載一次，之後直接讀檔。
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
                    and payload.get("end") == end):
                df = ohlc_from_json(text)
                if not df.empty and list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]:
                    return df
        except (ValueError, KeyError, OSError):
            pass  # 壞檔就當冇，重新下載
    df = fetch_ohlc_hourly(ticker, start=start, end=end)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(ohlc_to_json(df, ticker, start, end, source="futu-1h-qfq"), encoding="utf-8")
    return df


def resample_ohlc(ohlc: pd.DataFrame, freq: str) -> pd.DataFrame:
    """將日線 OHLC 轉做週期 K 線：D=日K、W=周K（星期五收週）、ME=月K、QE=季K、YE=年K。
    開 = 期內第一個開市價，高 = 最高，低 = 最低，收 = 最後一個收市價，成交量 = 總和。"""
    if freq in ("D", "d"):
        return ohlc
    rule = {"ME": "ME", "M": "ME", "YE": "YE", "Y": "YE",
            "W": "W-FRI", "QE": "QE", "Q": "QE"}.get(freq, freq)
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in ohlc.columns:
        agg["Volume"] = "sum"
    return ohlc.resample(rule).agg(agg).dropna(subset=["Close"])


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
    """將價格捨入到最近嘅港交所檔位（half-up）。例如 80.2753 → 80.30（$20–$100 檔位 $0.05）。"""
    import math

    price = float(price)
    if price <= 0:
        return price
    tick = tick_size(price)
    return round(math.floor(price / tick + 0.5) * tick, 4)


def lot_size(ticker: str) -> int:
    """某隻股票每手幾多股；資產池以外預設 1 股。"""
    return int(LOT_SIZES.get(str(ticker).strip().upper(), 1))


TICKERS: List[str] = list(ASSET_UNIVERSE)


# ---------------------------------------------------------------------------
# 資料容器
# ---------------------------------------------------------------------------
@dataclass
class MarketData:
    """一次數據載入的完整結果。"""

    prices: pd.DataFrame                 # 清洗、對齊後的調整後收盤價
    source: str                          # "futu" / "json" / "mock"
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
    "1024.HK": MockSpec(60.0, 0.02, 0.55, 1.25),    # 快手：高波動成長股
    "6823.HK": MockSpec(10.5, 0.03, 0.15, 0.45),    # 香港電訊：公用／防守
    "0002.HK": MockSpec(75.0, 0.04, 0.18, 0.50),    # 中電控股：公用
    "0941.HK": MockSpec(45.0, 0.05, 0.20, 0.55),    # 中國移動：電訊
    "1299.HK": MockSpec(95.0, 0.04, 0.30, 0.95),    # 友邦保險：金融
    "0883.HK": MockSpec(8.5, 0.10, 0.32, 1.00),     # 中海油：能源
    "9868.HK": MockSpec(150.0, 0.02, 0.68, 1.35),   # 小鵬汽車：高波動成長股
    "3690.HK": MockSpec(230.0, 0.03, 0.50, 1.15),   # 美團：成長股
    "0005.HK": MockSpec(45.0, 0.06, 0.25, 0.80),    # 匯豐控股：銀行
    "0700.HK": MockSpec(400.0, 0.05, 0.35, 1.05),   # 騰訊：科技龍頭
}


# ---------------------------------------------------------------------------
# 1) 下載
# ---------------------------------------------------------------------------
def _download_close(
    tickers: Sequence[str],
    start: str = DEFAULT_START,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """向富途下載日線收盤價；end 為「含當日」（取 end+1 日再過濾，確保包埋當日）。"""
    from futu import KLType

    start_arg = pd.to_datetime(start).strftime("%Y-%m-%d")
    end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if end is not None else "2030-01-01"
    ctx = _futu_connect()
    try:
        cols = {}
        for ticker in tickers:
            frame = _futu_kline(ctx, yf_to_futu(ticker), start_arg, end_arg, KLType.K_DAY)
            close = frame["Close"].copy()
            close.index = pd.to_datetime(close.index).normalize()
            cols[str(ticker).strip().upper()] = close
            time.sleep(0.5)
    finally:
        ctx.close()
    out = pd.DataFrame(cols).sort_index()
    out = out.loc[out.index >= pd.to_datetime(start_arg)]
    if end is not None:
        out = out.loc[out.index <= pd.to_datetime(end)]
    return out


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

    # (d) 日期索引：轉 datetime、去重（保留最新）、升序
    df.index = pd.to_datetime(df.index)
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
    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end) if end is not None else pd.Timestamp.today().normalize()
    dates = pd.bdate_range(start=start_ts, end=end_ts)   # 週一至週五（不含港股假期）
    n = len(dates)
    if n < MIN_OBSERVATIONS:
        raise ValueError("模擬區間太短，無法產生足夠的樣本")

    market_rng = np.random.default_rng(seed)
    market_shock = market_rng.normal(0.0, 1.0, n)          # 標準化共同市場因子

    columns: Dict[str, np.ndarray] = {}
    for idx, ticker in enumerate(tickers):
        code = str(ticker).strip().upper()
        spec = MOCK_SPECS.get(code, MockSpec(50.0, 0.04, 0.30, 0.90))
        rng = np.random.default_rng(seed + 101 * (idx + 1))   # 每隻股票獨立且固定

        daily_vol = spec.vol / np.sqrt(TRADING_DAYS)
        # beta 用來決定「市場因子能解釋多少比例的變異」，
        # 於是任意兩隻股票的模擬相關性約等於 sqrt(share_i * share_j)，
        # 令 fallback 出來的相關性矩陣維持在港股常見的 0.3 ~ 0.7 區間。
        market_share = float(np.clip(0.60 + 0.15 * (spec.beta - 1.0), 0.45, 0.90))
        systematic = daily_vol * np.sqrt(market_share) * market_shock
        idio = daily_vol * np.sqrt(1.0 - market_share) * rng.normal(0.0, 1.0, n)

        daily_ret = (
            spec.drift / TRADING_DAYS
            + 0.5 * daily_vol**2          # Itô 校正：令幾何年化約等於設定的 drift
            + systematic
            + idio
        )
        columns[code] = spec.start_price * np.cumprod(1.0 + daily_ret)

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
            source = "futu"
        except Exception as exc:                      # noqa: BLE001 - 任何失敗都回退
            messages.append(
                f"富途下載失敗（{type(exc).__name__}: {exc}），已自動切換到模擬數據（請檢查 OpenD 係咪開咗並登入）。"
            )
            prices = pd.DataFrame()

    if prices.empty:
        prices = clean_prices(
            _simulate_close(universe, start=start, end=end, seed=mock_seed), universe
        )
        source = "mock"
        if not messages:
            messages.append("已使用模擬數據。")

    missing = [t for t in universe if str(t).upper() not in prices.columns]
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
# 4b) JSON 記錄：富途下載一次，存 JSON，之後離線重用
# ---------------------------------------------------------------------------
# 格式：{"tickers": [...], "start": ..., "end": ..., "source": ...,
#        "prices": [{"date": "2020-01-02", "1024.HK": 123.4, ...}, ...]}
# 用 JSON 而唔係 CSV，係因為欄位 (ticker) 同日期一齊存，load 返出嚟唔會
# 搞錯列順序，而且方便報告 / 交功課時話俾老師知數據來源同區間。
def prices_to_json(prices: pd.DataFrame, source: str = "") -> str:
    """把清洗後的價格矩陣轉成 JSON 字串 (UTF-8)。"""
    import json

    frame = prices.copy()
    frame.index = pd.to_datetime(frame.index)
    # 日線用 "YYYY-MM-DD"，小時線用 "YYYY-MM-DD HH:MM"（否則會漏咗小時）。
    fmt = "%Y-%m-%d %H:%M" if len(frame) and (frame.index.hour != 0).any() else "%Y-%m-%d"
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
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date").sort_index()
    frame.index.name = "Date"
    tickers = payload.get("tickers") or [c for c in frame.columns]
    frame = frame.reindex(columns=tickers)
    return frame.astype(float)


def save_prices_json(prices: pd.DataFrame, path, source: str = "") -> Path:
    """把價格存成 JSON 檔，回傳路徑。"""
    from pathlib import Path as _Path

    p = _Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(prices_to_json(prices, source=source), encoding="utf-8")
    return p


def load_prices_json(path) -> pd.DataFrame:
    """由 JSON 檔讀回價格矩陣。"""
    from pathlib import Path as _Path

    return prices_from_json(_Path(path).read_text(encoding="utf-8"))


def download_prices_json(
    start: str,
    end: str,
    path,
    tickers=None,
    force_mock: bool = False,
) -> MarketData:
    """用富途下載一個區間，清洗後存成 JSON，同時回傳 MarketData。
    只係下載 + 儲存，唔做任何訓練 / 優化。
    注意：如果下載失敗回退到模擬數據（同 force_mock=False），呢度會直接拋錯，
    唔會將模擬數據寫入 JSON 覆蓋真數據。
    """
    data = fetch_market_data(start=start, end=end, tickers=tickers, force_mock=force_mock)
    if data.source == "mock" and not force_mock:
        raise RuntimeError(f"下載 {start} → {end} 失敗，已回退到模擬數據，唔會寫入 {path}。請檢查 OpenD 係咪開咗並登入。")
    save_prices_json(data.prices, path, source=data.source)
    return data


# ---------------------------------------------------------------------------
# 4c) 鎖定數據的唯一入口：先讀 JSON，冇先下載
# ---------------------------------------------------------------------------
# app.py / check_*.py / backtest_2025.py 全部經呢兩個函數攞數據，
# 唔會直接 call 富途。報告可以咁講：
#   "數據由 download_data.py 用富途 OpenAPI 下載，存成 JSON；
#    之後所有程式都係讀嗰個 JSON 檔。"
def load_locked_prices(force_mock: bool = False, data_dir: str = "data") -> MarketData:
    """讀取訓練期 (2020-01-01 → 2024-12-31) 價格。
    優先讀 data/train_prices_2020_2024.json；檔案唔存在先至下載並儲存。
    force_mock=True 時直接用模擬數據 (離線驗收用)。
    """
    from pathlib import Path as _Path

    train_path = _Path(data_dir) / "train_prices_2020_2024.json"
    if force_mock:
        return fetch_market_data(start=TRAIN_START, end=TRAIN_END, force_mock=True)
    if train_path.exists():
        prices = load_prices_json(train_path)
        return MarketData(
            prices=prices,
            source="json",
            start=prices.index[0].strftime("%Y-%m-%d") if len(prices) else "",
            end=prices.index[-1].strftime("%Y-%m-%d") if len(prices) else "",
            messages=[f"數據來自 {train_path}，由 download_data.py 用富途 OpenAPI 下載 "
                      f"({TRAIN_START} → {TRAIN_END})，本程式冇直接下載。"],
        )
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
        prices = load_prices_json(test_path)
        return MarketData(
            prices=prices,
            source="json",
            start=prices.index[0].strftime("%Y-%m-%d") if len(prices) else "",
            end=prices.index[-1].strftime("%Y-%m-%d") if len(prices) else "",
            messages=[f"數據來自 {test_path}，由 download_data.py 用富途 OpenAPI 下載 "
                      f"({TEST_START} → {TEST_END})，只用作評估，唔用嚟訓練。"],
        )
    return download_prices_json(TEST_START, TEST_END, test_path, force_mock=False)


# ---------------------------------------------------------------------------
# 4d) 小時數據 (2025 年回測專用)
# ---------------------------------------------------------------------------
# 富途小時線 (K_60M，前復權)：港股每個交易日 6 個 bar，以結束時間標記
# (10:30 / 11:30 / 12:00 / 14:00 / 15:00 / 16:00)，最後一枝係收市價；
# 2025 年全年每隻 1,467 枝。訓練期 (2020-2024) 繼續用日線，只有 2025 年回測用小時線。
# 日線同小時線都係 QFQ 同一個調整口徑，唔使再用人手校正。
HOURLY_TEST_FILE = "test_prices_2025_hourly.json"


def _download_close_hourly(tickers, start: str, end: str) -> pd.DataFrame:
    """向富途下載小時線收盤價（K_60M，前復權）。返嚟嘅已經係調整價，
    同日線同一個口徑，唔使再校正。"""
    from futu import KLType

    start_arg = pd.to_datetime(start).strftime("%Y-%m-%d")
    end_arg = (pd.to_datetime(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ctx = _futu_connect()
    try:
        cols = {}
        for ticker in tickers:
            frame = _futu_kline(ctx, yf_to_futu(ticker), start_arg, end_arg, KLType.K_60M)
            cols[str(ticker).strip().upper()] = frame["Close"]
            time.sleep(0.5)
    finally:
        ctx.close()
    out = pd.DataFrame(cols).sort_index()
    return out.loc[(out.index >= pd.to_datetime(start)) & (out.index < pd.to_datetime(end) + pd.Timedelta(days=1))]


def adjust_hourly_with_daily(hourly_raw: pd.DataFrame, daily_adj: pd.DataFrame) -> pd.DataFrame:
    """將小時線 (raw, 未調整股息) 用日線調整後收盤價校正。

    注意（歷史遺留）：呢個函數係 yfinance 年代用嘅，富途年代唔再需要——
    富途小時線同日線都係 QFQ 同一個調整口徑，download_hourly_prices_json
    已經唔再 call 佢。保留嚟做參考。

    原因：yfinance 嘅 1h 數據即使開咗 auto_adjust=True，返嚟嘅都係未調整股息
    嘅 raw 價（實測 2025 年：0883.HK 小時線最後一個 bar 比日線調整價高約 10.6%，
    0941.HK 高約 10.4%，6823.HK 高約 10.3% —— 全部都係高息股；冇派息嘅
    9868.HK / 3690.HK 差異約 0%）。如果直接用 raw 小時線做回測，股息會唔見咗，
    回報會低估約 6 個百分點，同日線版唔可以直接比較。
    做法：每日調整因子 = 當日日線調整價 / 當日小時線最後一個 bar 嘅 raw 價，
    同一日所有小時 bar 乘同一個因子。咁樣日內走勢不變，而每日收市價會同
    日線調整價完全一致（派息、拆股都會計入）。
    """
    hourly = hourly_raw.copy()
    daily = daily_adj.copy()
    common_days = pd.to_datetime(hourly.index.date).intersection(pd.to_datetime(daily.index.date))
    factors = {}
    for day in common_days:
        day = pd.Timestamp(day)
        last_raw = hourly.loc[hourly.index.date == day.date()].iloc[-1]
        adj = daily.loc[day]
        for col in hourly.columns:
            if col in daily.columns and float(last_raw[col]) > 0:
                factors.setdefault(col, {})[day.date()] = float(adj[col]) / float(last_raw[col])
    out = hourly.copy()
    for col in out.columns:
        f = out.index.map(lambda ts: factors.get(col, {}).get(ts.date(), float("nan")))
        out[col] = out[col] * pd.Series(f, index=out.index).ffill().bfill()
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
    # 對照：每日最後一枝應等於日線收市價（同樣係富途 QFQ），差 >1% 即係口徑有問題。
    try:
        daily_adj = fetch_market_data(start=start, end=end, tickers=universe, force_mock=False).prices
        worst = 0.0
        for day in pd.to_datetime(prices.index.date).unique():
            day = pd.Timestamp(day)
            if day not in daily_adj.index:
                continue
            last = prices.loc[prices.index.date == day.date()].iloc[-1]
            adj = daily_adj.loc[day]
            for col in prices.columns:
                if col in daily_adj.columns and float(last[col]) > 0:
                    worst = max(worst, abs(float(last[col]) / float(adj[col]) - 1.0))
        if worst > 0.01:
            print(f"[WARN] 小時線 vs 日線收市價最大差異 {worst:.2%} > 1%，請檢查後先用。")
    except Exception:  # noqa: BLE001 - 對照失敗唔阻下載，只係冇咗呢個檢查
        pass
    save_prices_json(prices, path, source="futu-1h-qfq")
    return MarketData(
        prices=prices, source="futu-1h",
        start=prices.index[0].strftime("%Y-%m-%d %H:%M"),
        end=prices.index[-1].strftime("%Y-%m-%d %H:%M"),
        messages=[f"小時線數據來自 {path}，由 download_data.py 用富途 OpenAPI (K_60M) 下載。"],
    )


def _daily_to_hourly_mock(daily: pd.DataFrame) -> pd.DataFrame:
    """Mock 用：將日線重複成每交易日 7 個小時 bar (09:30~15:30)，價格 = 當日收盤價。"""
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
# 來源係富途 OpenAPI（指數代號 HK.800000），`download_data.py` 會將佢存成
# data/hsi_2025.json，app 優先讀 JSON，冇檔先即時下載。2025 年全年回報
# （2025-01-02 收市 19,623.32 → 2025-12-31 收市 25,630.54）係 +30.61%。
HSI_TICKER = "^HSI"
HSI_FILE = "hsi_2025.json"
HSI_START = TEST_START
# end 設做 2026-01-01，包埋 TEST_END (2025-12-31) 除夕半日市（恆指嗰日收 25,630.54）。
HSI_END = "2026-01-01"


def fetch_hsi_prices(start: str = HSI_START, end: str = HSI_END) -> pd.Series:
    """由富途下載恆生指數日線收市價（HK.800000，K_DAY，Series，index 為日期）。
    指數本身唔派息，QFJ 調整對指數冇實質影響。"""
    from futu import KLType

    ctx = _futu_connect()
    try:
        frame = _futu_kline(ctx, FUTU_HSI_CODE, start, end, KLType.K_DAY)
    finally:
        ctx.close()
    series = frame["Close"].copy()
    series.index = pd.to_datetime(series.index).normalize()
    series = series.astype(float).dropna()
    series.name = "HSI"
    return series.sort_index()


def download_hsi_json(path, force_mock: bool = False) -> pd.Series:
    """下載恆指 2025 年日線並存成 JSON（用 prices_to_json 嘅同一格式）。"""
    if force_mock:
        series = _simulate_close([HSI_TICKER], start=HSI_START, end=HSI_END, seed=42)[HSI_TICKER]
        series = series / float(series.iloc[0]) * 19623.32
        series.name = "HSI"
        source = "mock"
    else:
        series = fetch_hsi_prices()
        source = "futu"
    frame = series.to_frame(HSI_TICKER)
    save_prices_json(frame, path, source=f"{source}-hsi")
    return series


def load_hsi_prices(data_dir: str = "data") -> pd.Series:
    """讀恆指 2025 年日線：優先讀 data/hsi_2025.json，冇檔先即時下載。"""
    from pathlib import Path as _Path

    hsi_path = _Path(data_dir) / HSI_FILE
    if hsi_path.exists():
        frame = prices_from_json(hsi_path.read_text(encoding="utf-8"))
        if not frame.empty:
            series = frame.iloc[:, 0].astype(float)
            series.name = "HSI"
            return series.sort_index()
    return fetch_hsi_prices()


def load_test_hourly_prices(force_mock: bool = False, data_dir: str = "data") -> MarketData:
    """讀取 2025 年小時線價格 (2025-01-01 → 2025-12-31)。
    優先讀 data/test_prices_2025_hourly.json；檔案唔存在先至下載並儲存。
    訓練程式絕對唔會 call 呢個函數。
    """
    from pathlib import Path as _Path

    hourly_path = _Path(data_dir) / HOURLY_TEST_FILE
    if force_mock:
        return download_hourly_prices_json(TEST_START, TEST_END, hourly_path, force_mock=True)
    if hourly_path.exists():
        prices = load_prices_json(hourly_path)
        return MarketData(
            prices=prices, source="json-1h",
            start=prices.index[0].strftime("%Y-%m-%d %H:%M") if len(prices) else "",
            end=prices.index[-1].strftime("%Y-%m-%d %H:%M") if len(prices) else "",
            messages=[f"小時線數據來自 {hourly_path}，由 download_data.py 用富途 OpenAPI (K_60M) 下載 "
                      f"({TEST_START} → {TEST_END})，訓練繼續用日線。"],
        )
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
    returns = daily_returns(prices)
    ann_ret = annualized_mean_returns(returns)
    ann_vol = annualized_volatility(returns)
    total_ret = prices.iloc[-1] / prices.iloc[0] - 1.0
    years = max(len(returns) / TRADING_DAYS, 1e-9)
    cagr = (prices.iloc[-1] / prices.iloc[0]) ** (1.0 / years) - 1.0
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
