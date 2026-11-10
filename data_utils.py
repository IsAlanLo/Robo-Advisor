"""數據層：港股資產池下載、清洗、收益率與風險統計（階段 1）。

設計原則
--------
* 只用 yfinance 抓日線 Close（auto_adjust=True，價格已按股息／拆股調整）。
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
DEFAULT_START = "2021-01-01"
MIN_OBSERVATIONS = 60         # 少於此日數視為下載失敗，觸發 mock fallback

# 固定資產池：yfinance 代碼 -> 中文名稱。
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
TICKERS: List[str] = list(ASSET_UNIVERSE)


# ---------------------------------------------------------------------------
# 資料容器
# ---------------------------------------------------------------------------
@dataclass
class MarketData:
    """一次數據載入的完整結果。"""

    prices: pd.DataFrame                 # 清洗、對齊後的調整後收盤價
    source: str                          # "yfinance" 或 "mock"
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
