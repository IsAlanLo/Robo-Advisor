"""Download data — the ONLY script that talks to yfinance.

Data flow (for the report / presentation, say it exactly like this):

    yfinance  →  download_data.py  →  data/train_prices_2020_2024.json
                                      data/test_prices_2025.json
                                        ↓
                  app.py / check_*.py / backtest_2025.py
                  (these scripts NEVER call yfinance directly for
                   the locked 2020-2024 data — they read the JSON file)

Why:
  - One place downloads, so the data source, dates and tickers are
    written down once, in one file, and every other script reuses
    exactly the same prices.
  - Train / test are two separate JSON files, so 2025 data can never
    leak into training: training scripts only ever open
    train_prices_2020_2024.json.
  - If a teacher asks "where did the data come from?", the answer is
    one sentence: "download_data.py downloaded it from Yahoo Finance
    (yfinance) on 2020-01-01 → 2024-12-31 for training, and
    2025-01-01 → 2025-12-31 for testing, and saved it as JSON."

Usage:
    python download_data.py            # real yfinance download
    python download_data.py --mock     # offline mock data (seed=42), same file names
    python download_data.py --force    # re-download even if the JSON files already exist

After running it, run:
    python check_data.py --mock        # (or without --mock, it reads the JSON)
    python -m streamlit run app.py
    python backtest_2025.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import data_utils as du

TRAIN_FILE = "train_prices_2020_2024.json"
TEST_FILE = "test_prices_2025.json"
TEST_HOURLY_FILE = "test_prices_2025_hourly.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download 2020-2024 + 2025 prices from yfinance to JSON")
    parser.add_argument("--mock", action="store_true", help="Use mock data instead of yfinance")
    parser.add_argument("--force", action="store_true", help="Re-download even if JSON files already exist")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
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
        data = du.download_prices_json(start, end, path, force_mock=args.mock)
        print(f"[OK] {label}: {data.source} | {data.prices.shape[0]} days x "
              f"{data.prices.shape[1]} tickers | {data.start} → {data.end} | saved to {path}")

    # 小時線 (2025 年回測專用)：yfinance 1h 只限最近 730 日，2020-2024 攞唔到，
    # 所以訓練繼續用日線，只有 2025 年回測用小時線。
    hourly_path = data_dir / TEST_HOURLY_FILE
    if hourly_path.exists() and not args.force:
        print(f"[SKIP] Test  2025 (hourly): {hourly_path} already exists (use --force to re-download)")
    else:
        hourly = du.download_hourly_prices_json(du.TEST_START, du.TEST_END, hourly_path, force_mock=args.mock)
        print(f"[OK] Test  2025 (hourly): {hourly.source} | {hourly.prices.shape[0]} bars x "
              f"{hourly.prices.shape[1]} tickers | {hourly.start} -> {hourly.end} | saved to {hourly_path}")

    # 恆生指數 (2025 年比較基準)：app 2025 tab 會優先讀呢個檔。
    hsi_path = data_dir / du.HSI_FILE
    if hsi_path.exists() and not args.force:
        print(f"[SKIP] HSI 2025: {hsi_path} already exists (use --force to re-download)")
    else:
        hsi = du.download_hsi_json(hsi_path, force_mock=args.mock)
        print(f"[OK] HSI 2025: {hsi.shape[0]} days | {hsi.index[0].date()} -> {hsi.index[-1].date()} | saved to {hsi_path}")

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
