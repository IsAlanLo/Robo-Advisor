"""Download data — the ONLY script that downloads data (from yfinance).

Data flow (for the report / presentation, say it exactly like this):

    yfinance  →  download_data.py  →  data/train_prices_2020_2024.json
                                            data/test_prices_2025.json
                                              ↓
                        app.py / check_*.py / backtest_2025.py
                        (these scripts NEVER download directly for
                         the locked 2020-2024 data — they read the JSON file)

Why:
  - One place downloads, so the data source, dates and tickers are
    written down once, in one file, and every other script reuses
    exactly the same prices.
  - Train / test are two separate JSON files, so 2025 data can never
    leak into training: training scripts only ever open
    train_prices_2020_2024.json.
  - If a teacher asks "where did the data come from?", the answer is
    one sentence: "download_data.py downloaded it from yfinance
    (auto_adjust=True) on 2020-01-01 → 2024-12-31 for training, and
    2025-01-01 → 2025-12-31 for testing, and saved it as JSON."

2026-11-11 返用 yfinance（之前短暫轉過富途，但富途 K_60M 小時線令 MA5 變階梯狀，
真實 yfinance 小時線 MA5 平滑——見 DATA_FLOW.md「小時K 均線 MA5」一節）。
唔使開 OpenD，直接上網抓就得。

Usage:
    python download_data.py            # real yfinance download
    python download_data.py --mock     # offline mock data (seed=42), same file names
    python download_data.py --force    # re-download even if the JSON files already exist
                                        # (existing files are backed up to *.YYYYMMDD_HHMMSS.bak first)

After running it, run:
    python check_data.py --mock        # (or without --mock, it reads the JSON)
    python -m streamlit run app.py
    python backtest_2025.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import data_utils as du

TRAIN_FILE = "train_prices_2020_2024.json"
TEST_FILE = "test_prices_2025.json"
TEST_HOURLY_FILE = du.HOURLY_TEST_FILE


def _backup(path: Path) -> None:
    """--force 覆蓋之前，先將舊檔備份為帶時間戳的 .bak。"""
    if not path.exists():
        return
    import datetime as _dt

    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = path.with_suffix(f"{path.suffix}.{stamp}.bak")
    shutil.copy2(path, bak)
    print(f"[BACKUP] {path} → {bak}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download 2020-2024 + 2025 prices from yfinance to JSON")
    parser.add_argument("--mock", action="store_true", help="Use mock data instead of yfinance")
    parser.add_argument("--force", action="store_true", help="Re-download even if JSON files already exist")
    parser.add_argument("--allow-mock-overwrite", action="store_true",
                        help="Explicitly allow --mock to write into the default data/ directory")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.mock and data_dir.resolve() == Path("data").resolve() and not args.allow_mock_overwrite:
        print("[ERROR] Refusing to write --mock data into default data/ directory. "
              "Use --data-dir <other_dir> or pass --allow-mock-overwrite.")
        return 1
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / TRAIN_FILE
    test_path = data_dir / TEST_FILE

    for label, start, end, path in (
        ("Train 2020-2024", du.TRAIN_START, du.TRAIN_END, train_path),
        ("Test  2025", du.TEST_START, du.TEST_END, test_path),
    ):
        if path.exists() and not args.force:
            print(f"[SKIP] {label}: {path} already exists (use --force to re-download)")
            continue
        _backup(path)
        try:
            data = du.download_prices_json(start, end, path, force_mock=args.mock)
        except Exception as exc:  # noqa: BLE001 - 下載失敗就停，唔寫模擬數據入檔
            print(f"[ERROR] {label}: {exc}")
            return 1
        print(f"[OK] {label}: {data.source} | {data.prices.shape[0]} days x "
              f"{data.prices.shape[1]} tickers | {data.start} → {data.end} | saved to {path}")

    volume_path = data_dir / du.VOLUME_FILE
    if volume_path.exists() and not args.force:
        print(f"[SKIP] Volume 2020-2025: {volume_path} already exists (use --force to re-download)")
    else:
        _backup(volume_path)
        try:
            vol = du.download_volume_json(du.VOLUME_START, du.VOLUME_END, volume_path, force_mock=args.mock)
            span = f"{vol.index[0].date()} -> {vol.index[-1].date()}" if not vol.empty else "empty"
            print(f"[OK] Volume 2020-2025: {vol.shape[0]} days x {vol.shape[1]} tickers | "
                  f"{span} | saved to {volume_path}")
        except Exception as exc:  # noqa: BLE001 - 成交量失敗唔阻下載
            print(f"[WARN] 成交量下載失敗：{exc}（量能過濾會自動關閉，其他功能照跑）")

    hourly_path = data_dir / TEST_HOURLY_FILE
    if hourly_path.exists() and not args.force:
        print(f"[SKIP] Test  2025 (hourly): {hourly_path} already exists (use --force to re-download)")
    else:
        _backup(hourly_path)
        try:
            hourly = du.download_hourly_prices_json(du.TEST_START, du.TEST_END, hourly_path, force_mock=args.mock)
        except Exception as exc:  # noqa: BLE001 - 下載失敗就停，唔寫模擬數據入檔
            print(f"[ERROR] Test  2025 (hourly): {exc}")
            return 1
        print(f"[OK] Test  2025 (hourly): {hourly.source} | {hourly.prices.shape[0]} bars x "
              f"{hourly.prices.shape[1]} tickers | {hourly.start} -> {hourly.end} | saved to {hourly_path}")

    hsi_path = data_dir / du.HSI_FILE
    if hsi_path.exists() and not args.force:
        print(f"[SKIP] HSI 2025: {hsi_path} already exists (use --force to re-download)")
    else:
        _backup(hsi_path)
        try:
            hsi = du.download_hsi_json(hsi_path, force_mock=args.mock)
            span = f"{hsi.index[0].date()} -> {hsi.index[-1].date()}" if not hsi.empty else "empty"
            print(f"[OK] HSI 2025: {hsi.shape[0]} days | {span} | saved to {hsi_path}")
        except Exception as exc:  # noqa: BLE001 - 恆指失敗唔阻下載
            print(f"[WARN] HSI 2025 下載失敗：{exc}（已跳過，舊檔如有會保留）")

    hsi_total_path = data_dir / du.HSI_TOTAL_FILE
    if hsi_total_path.exists() and not args.force:
        print(f"[SKIP] HSI total-return proxy: {hsi_total_path} already exists (use --force to re-download)")
    else:
        _backup(hsi_total_path)
        try:
            ht = du.download_hsi_total_json(hsi_total_path, force_mock=args.mock)
            span = f"{ht.index[0].date()} -> {ht.index[-1].date()}" if not ht.empty else "empty"
            print(f"[OK] HSI total-return proxy (2800.HK): {ht.shape[0]} days | "
                  f"{span} | saved to {hsi_total_path}")
        except Exception as exc:  # noqa: BLE001 - 代理失敗唔阻下載
            print(f"[WARN] HSI total-return proxy 下載失敗：{exc}（2025 tab 會退回只用 ^HSI）")

    print("\nDone. Other scripts now read these JSON files (they do not call yfinance):")
    print(f"  - app.py, check_data.py, check_portfolio.py, check_ml.py, check_backtest.py")
    print(f"      → data_utils.load_locked_prices() → {train_path}")
    print(f"  - backtest_2025.py")
    print(f"      → train: {train_path}  (training only, daily)")
    print(f"      → test:  {test_path}  (evaluation only, never for training, daily)")
    print(f"  - app.py 2025 tab: {hourly_path} (hourly, 2025 backtest only)")
    print(f"  - app.py 2025 tab: {hsi_path} (HSI benchmark, 2025 only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
