"""由富途 OpenAPI 下載 2025 年小時線 (K_60M)，存成同 yfinance 版一樣格式嘅 JSON。

點解要 Futu 版：yfinance 小時線係未調整嘅 raw 價（0883 高咗約 10.6%），要另外用日線
校正股息；Futu 嘅 request_history_kline 預設 AuType.QFQ（前復權），server 嗰邊已經
做咗除權除息調整，唔使再校正。官方文件話分鐘線覆蓋大約 8 年，2025 年全年完全喺範圍內。

前置步驟（Windows）：
1. 去 https://www.futunn.com/download/OpenAPI 下載並安裝富途 OpenD，用富途戶口登入，
   保持 OpenD 運行（預設 127.0.0.1:11111）。
2. pip install futu-api
3. 喺呢個資料夾跑：python download_data_futu.py

唔使錢：OpenD 同 futu-api 免費，開戶免費；歷史 K 線配額開完戶就有 100 個（30 日內），
10 隻股票先用 10 個（同一隻 30 日內重複攞唔會重複扣）。

用法：
    python download_data_futu.py                       # 寫去 data/test_prices_2025_hourly_futu.json
    python download_data_futu.py --out data/other.json # 寫去指定檔案
    python download_data_futu.py --no-verify           # 唔做同日線調整收市價嘅對照

注意：預設唔會覆蓋原本嘅 data/test_prices_2025_hourly.json。對照完數字啱，先至自己
將新檔改名覆蓋舊檔（建議先備份舊檔）。呢個腳本只係下載 + 儲存，唔做任何訓練 / 優化。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

import data_utils as du

# 富途每次請求最多 1000 枝 K 線；2025 年小時線每隻約 1710 枝，所以要分頁攞。
PAGE_SIZE = 1000
# Futu 嘅 end 係咪 inclusive 唔同版本有出入；用 2026-01-01（假期、冇 bar）再過濾，
# 同 data_utils 攞 HSI 嗰陣用 HSI_END="2026-01-01" 係同一個做法。
FETCH_END = "2026-01-01"
SLEEP_SECONDS = 0.5  # 官方 troubleshooting 建議：請求之間隔 0.5 秒，避免限速


def yf_to_futu(ticker: str) -> str:
    """yfinance 代號 → 富途代號：0981.HK → HK.00981（5 位、前面補 0）。"""
    code = ticker.split(".")[0]
    return f"HK.{code:0>5}"


def fetch_ticker_hourly(ctx, futu_code: str, start: str, end: str) -> pd.DataFrame:
    """攞一隻股票指定區間嘅全部小時線（自動分頁），回傳 index=時間、得一欄 close 嘅 DataFrame。"""
    from futu import KLType, AuType, RET_OK

    frames: list[pd.DataFrame] = []
    page_req_key = None
    while True:
        ret, data, page_req_key = ctx.request_history_kline(
            futu_code, start=start, end=end, ktype=KLType.K_60M,
            autype=AuType.QFQ, max_count=PAGE_SIZE, page_req_key=page_req_key,
        )
        if ret != RET_OK:
            raise RuntimeError(f"{futu_code} 下載失敗：{data}")
        if data is None or data.empty:
            break
        # 注意：data["close"] 帶住原本嘅 RangeIndex，直接用佢起 DataFrame 會按 label 對齊
        # 新嘅 DatetimeIndex，對唔上就全部變 NaN；要用 .to_numpy() 甩咗舊 index 先。
        bar = pd.DataFrame({
            "close": pd.to_numeric(data["close"], errors="coerce").to_numpy(dtype=float),
        }, index=pd.to_datetime(data["time_key"]))
        frames.append(bar)
        if page_req_key is None:
            break
        time.sleep(SLEEP_SECONDS)
    if not frames:
        return pd.DataFrame(columns=["close"])
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def fetch_all_hourly(ctx, tickers, start: str, end: str) -> pd.DataFrame:
    """攞全部股票嘅小時線，拼成價格矩陣（index=時間，columns=yfinance 代號）。"""
    cols = {}
    for ticker in tickers:
        futu_code = yf_to_futu(ticker)
        print(f"  下載 {ticker}（{futu_code}）...", flush=True)
        frame = fetch_ticker_hourly(ctx, futu_code, start, end)
        frame = frame[(frame.index >= pd.Timestamp(start)) & (frame.index <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))]
        cols[ticker] = frame["close"]
        print(f"    {len(frame)} bars：{frame.index[0]} → {frame.index[-1]}", flush=True)
        time.sleep(SLEEP_SECONDS)
    prices = pd.DataFrame(cols).sort_index()
    return prices


def verify_vs_daily(hourly: pd.DataFrame, daily_path: Path) -> None:
    """對照：每隻股票每日最後一枝小時線，應該約等於日線調整收市價。

    Futu QFQ 係前復權，yfinance 日線係調整收市價，兩者應該好接近。
    如果某隻差超過 1%，即係調整口徑唔一致，要停低檢查，唔好直接用。
    （yfinance raw 小時線嗰次係差約 10%，就係咁樣捉到嘅。）
    """
    if not daily_path.exists():
        print(f"[WARN] 搵唔到日線檔 {daily_path}，跳過對照。")
        return
    daily = du.load_prices_json(daily_path)
    print("\n--- 對照：Futu 小時線（每日最後一枝）vs 日線調整收市價 ---")
    worst = 0.0
    for ticker in hourly.columns:
        last_bar = hourly[ticker].groupby(hourly.index.date).last()
        last_bar.index = pd.to_datetime(last_bar.index)
        common = last_bar.index.intersection(daily.index)
        diff = (last_bar.loc[common] / daily.loc[common, ticker] - 1.0).abs() * 100.0
        worst = max(worst, float(diff.max()))
        print(f"  {ticker}：{len(common)} 日，最大差異 {float(diff.max()):.2f}%（平均 {float(diff.mean()):.2f}%）")
    if worst > 1.0:
        print(f"[WARN] 最大差異 {worst:.2f}% > 1%，調整口徑可能唔一致，覆蓋舊檔之前請先檢查！")
    else:
        print(f"[OK] 最大差異 {worst:.2f}% ≤ 1%，對照通過。")


def check_quota(ctx) -> None:
    """印出歷史 K 線配額（純資訊，唔會阻住下載）。"""
    try:
        ret, data = ctx.get_history_kl_quota()
        from futu import RET_OK

        if ret == RET_OK:
            print(f"[OK] 歷史 K 線配額：{data.to_dict(orient='records') if hasattr(data, 'to_dict') else data}")
        else:
            print(f"[WARN] 讀唔到配額：{data}（繼續下載）")
    except Exception as exc:  # noqa: BLE001 - 配額讀唔到唔應該阻住下載
        print(f"[WARN] 讀唔到配額：{exc}（繼續下載）")


def main() -> int:
    parser = argparse.ArgumentParser(description="由富途 OpenAPI 下載 2025 年小時線")
    parser.add_argument("--host", default="127.0.0.1", help="OpenD 地址（預設 127.0.0.1）")
    parser.add_argument("--port", type=int, default=11111, help="OpenD 端口（預設 11111）")
    parser.add_argument("--out", default=f"data/{du.HOURLY_TEST_FILE.replace('.json', '_futu.json')}",
                        help="輸出 JSON 檔（預設 data/test_prices_2025_hourly_futu.json）")
    parser.add_argument("--no-verify", action="store_true", help="唔做同日線調整收市價嘅對照")
    args = parser.parse_args()

    try:
        from futu import OpenQuoteContext, RET_OK
    except ImportError:
        print("[FAIL] 搵唔到 futu 套件。請先跑：pip install futu-api")
        return 1

    tickers = list(du.TICKERS)
    print(f"富途 OpenAPI 下載 2025 年小時線（K_60M，前復權）：{du.TEST_START} → {du.TEST_END}")
    print(f"股票：{', '.join(tickers)}")
    ctx = OpenQuoteContext(host=args.host, port=args.port)
    try:
        check_quota(ctx)
        prices = fetch_all_hourly(ctx, tickers, du.TEST_START, FETCH_END)
        prices = du.clean_prices(prices, tickers)
        if prices.empty:
            print("[FAIL] 下載後清洗為空（可能 OpenD 未登入或冇行情權限）")
            return 1
        out_path = Path(args.out)
        du.save_prices_json(prices, out_path, source="futu-1h-qfq")
        print(f"\n[OK] 已儲存：{out_path} | {prices.shape[0]} bars x {prices.shape[1]} tickers | "
              f"{prices.index[0]} → {prices.index[-1]}")
        if not args.no_verify:
            verify_vs_daily(prices, Path("data") / "test_prices_2025.json")
        print("\n下一步：對照數字啱之後，備份舊檔再改名覆蓋：")
        print(f"  copy data\\{du.HOURLY_TEST_FILE} data\\{du.HOURLY_TEST_FILE}.yfinance.bak")
        print(f"  copy {out_path} data\\{du.HOURLY_TEST_FILE}")
        return 0
    finally:
        ctx.close()


if __name__ == "__main__":
    raise SystemExit(main())
