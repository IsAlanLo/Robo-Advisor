"""階段 1 驗收腳本：不開 Streamlit，直接用 CLI 驗證數據層與圖表能否跑通。

用法（PowerShell / cmd 皆可）：
    python check_data.py                     # 用本地鎖定 JSON 真實數據
    python check_data.py --mock              # 強制模擬數據（離線可用）
    python check_data.py --start 2021-01-01 --out reports

全部檢查通過時 exit code = 0，否則 = 1。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data_utils as du
import eda_charts as charts


def _make_stdout_forgiving() -> None:
    """Windows 控制台常是 GBK 編碼，遇到無法編碼的字符時不要讓程式崩潰。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - 舊版 Python 或重定向流時忽略
            pass


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def main() -> int:
    _make_stdout_forgiving()
    parser = argparse.ArgumentParser(description="階段 1 數據與 EDA 自檢")
    parser.add_argument("--start", default=du.DEFAULT_START, help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", default=du.DEFAULT_END, help="結束日期 YYYY-MM-DD（默認鎖定 2024-12-31）")
    parser.add_argument("--mock", action="store_true", help="強制使用模擬數據")
    parser.add_argument("--out", default="reports", help="圖表輸出目錄")
    parser.add_argument("--seed", type=int, default=42, help="模擬數據隨機種子")
    args = parser.parse_args()

    print("=" * 78)
    print(f"載入數據：start={args.start} end={args.end or 'today'} force_mock={args.mock}")
    print("=" * 78)

    data = du.load_locked_prices(force_mock=args.mock)
    prices = data.prices
    overview = du.dataset_overview(prices)

    print(f"數據來源      : {data.source}")
    print(f"納入標的      : {overview['n_assets']} 隻 -> {list(prices.columns)}")
    print(f"對齊後區間    : {overview['start']} -> {overview['end']}（{overview['n_days']} 個交易日）")
    for message in data.messages:
        print(f"備註          : {message}")

    if prices.empty:
        print("清洗後無數據，驗收失敗。")
        return 1

    returns = du.daily_returns(prices)
    ann_ret = du.annualized_mean_returns(returns)
    ann_vol = du.annualized_volatility(returns)
    ann_cov = du.annualized_covariance(returns)
    table = du.summary_table(prices)

    print("\n--- 年化收益與年化波動（每行一隻股票）---")
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(table.round(4).to_string())

    print("\n--- 日收益率相關性矩陣 ---")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(du.correlation_matrix(returns).round(3).to_string())

    print("\n--- 自動檢查 ---")
    checks: list[bool] = []

    checks.append(_check("價格索引已按日期升序排列", bool(prices.index.is_monotonic_increasing)))
    checks.append(_check("價格索引無重複日期", not bool(prices.index.duplicated().any())))
    checks.append(
        _check(
            "欄位順序與 ASSET_UNIVERSE 一致",
            list(prices.columns) == [t for t in du.TICKERS if t in prices.columns],
            f"{list(prices.columns)}",
        )
    )
    checks.append(_check("價格矩陣無缺失值", int(prices.isna().sum().sum()) == 0))
    checks.append(_check("價格全部為正數", bool((prices > 0).all().all())))
    checks.append(_check("樣本長度 >= 250 個交易日", len(prices) >= 250, f"{len(prices)} 日"))
    checks.append(
        _check(
            "年化收益／波動長度與標的數一致",
            len(ann_ret) == len(ann_vol) == prices.shape[1],
        )
    )
    checks.append(
        _check(
            "協方差矩陣對稱",
            bool(np.allclose(ann_cov.values, ann_cov.values.T)),
        )
    )
    eigenvalues = np.linalg.eigvalsh(ann_cov.values)
    checks.append(
        _check(
            "協方差矩陣半正定（最小特徵值 >= 0）",
            bool(eigenvalues.min() >= -1e-10),
            f"min eigenvalue = {eigenvalues.min():.3e}",
        )
    )
    checks.append(_check("日收益率樣本數 = 價格樣本數 - 1", len(returns) == len(prices) - 1))
    # 回歸測試（2026-11-12 修）：模擬數據載入唔可以覆寫真實數據檔。
    # 舊版 load_test_hourly_prices(force_mock=True) 經 download_hourly_prices_json
    # 將 mock 小時線寫入 data/test_prices_2025_hourly.json，抌咗成個 2025 年頭嘅真實 1h 數據
    # （重新下載都攞唔返完整年份）。呢度驗證檔案 hash 喺 mock 載入前後唔變。
    hourly_path = Path("data") / du.HOURLY_TEST_FILE
    if hourly_path.exists():
        import hashlib as _hashlib
        before = _hashlib.sha256(hourly_path.read_bytes()).hexdigest()
        mock_hourly = du.load_test_hourly_prices(force_mock=True)
        after = _hashlib.sha256(hourly_path.read_bytes()).hexdigest()
        checks.append(_check("模擬小時線載入唔會覆寫真實 JSON 檔",
                             before == after and mock_hourly.source == "mock-hourly",
                             f"hash 相同={before == after}，mock source={mock_hourly.source}"))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "01_normalized_prices.png": charts.normalized_price_chart(prices, simulated=data.is_simulated),
        "02_risk_return.png": charts.risk_return_chart(ann_ret, ann_vol, simulated=data.is_simulated),
        "03_correlation_heatmap.png": charts.correlation_heatmap(returns, simulated=data.is_simulated),
        "04_return_distribution.png": charts.return_distribution_chart(returns),
    }
    for filename, fig in figures.items():
        path = out_dir / filename
        fig.savefig(path, bbox_inches="tight")
        charts.plt.close(fig)
        print(f"圖表已儲存    : {path.resolve()}")

    csv_path = out_dir / "prices_clean.csv"
    prices.to_csv(csv_path, encoding="utf-8-sig")
    stats_path = out_dir / "annual_stats.csv"
    table.to_csv(stats_path, encoding="utf-8-sig")
    print(f"數據已儲存    : {csv_path.resolve()}")
    print(f"統計已儲存    : {stats_path.resolve()}")

    passed = all(checks)
    print("\n" + ("[OK] 全部檢查通過（階段 1 驗收成功）" if passed else "[NG] 有檢查未通過，請看上面 FAIL 項目"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
