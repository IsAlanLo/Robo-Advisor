# Data flow — 數據係邊度嚟？

一句話講晒，報告 / presentation 可以直接用呢句：

> **數據由 `download_data.py` 用 Yahoo Finance (`yfinance`) 下載，
> 存成 JSON；之後 `app.py`、`check_*.py`、`backtest_2025.py`
> 全部都係讀嗰兩個 JSON 檔，唔會再直接下載。**

## 圖

```
Yahoo Finance (yfinance)
        │
        ▼
  download_data.py          ← 唯一會 call yfinance 嘅腳本
        │
        ├─► data/train_prices_2020_2024.json   (858 日，2020-01-01 → 2024-12-31)
        │         │
        │         ├─► app.py                    (Dashboard，經 data_utils.load_locked_prices)
        │         ├─► check_data.py / check_portfolio.py / check_ml.py / check_backtest.py
        │         └─► backtest_2025.py          (訓練用：mu / Sigma / 權重 / ML)
        │
        └─► data/test_prices_2025.json         (246 日，2025-01-01 → 2025-12-31)
                  │
                  └─► backtest_2025.py          (評估用，絕對唔用嚟訓練)
        │
        └─► data/test_prices_2025_hourly.json  (1,710 個小時 bar，2025 年，interval=1h)
                  │
                  └─► app.py「2025 年樣本外回測」tab（2025 年回測專用；訓練繼續用日線）
                      注意：yfinance 小時線本身係未調整股息嘅 raw 價，呢個檔已經用
                      日線調整價校正過（見 data_utils.adjust_hourly_with_daily），
                      每日最後一個小時 bar 嘅價 = 當日日線調整價。
```

## 每個腳本做咩

| 腳本 | 會唔會 call yfinance？ | 讀咩 | 寫咩 |
| --- | --- | --- | --- |
| `download_data.py` | **會，唯一一個** | Yahoo Finance | `data/train_prices_2020_2024.json`、`data/test_prices_2025.json` |
| `app.py` | 唔會 | `data/train_prices_2020_2024.json`（經 `load_locked_prices()`） | —（畫面顯示） |
| `check_data.py` 等 4 個 | 唔會（`--mock` 除外，mock 係離線模擬數據） | 同上 | `reports/` 圖表同 CSV |
| `backtest_2025.py` | 唔會（JSON 唔存在時先至會經 `load_locked_prices()` 下載一次） | train JSON（訓練）、test JSON（評估） | `reports_2025/`、`data/` |
| `data_utils.py` | 只有 `download_prices_json()` / `fetch_market_data()` 會，係上面兩個函數嘅底層 | — | — |

## 點樣跑（順序就係上面張圖）

```powershell
python download_data.py            # 第 1 步：下載，產生 data/*.json
python -m streamlit run app.py     # 第 2 步：開 Dashboard，讀 JSON
python backtest_2025.py            # 第 3 步：2025 年樣本外驗證，讀 JSON
```

如果 `data/*.json` 已經存在，`download_data.py` 會話 `[SKIP]`，唔會重複下載；
想重新下載，加 `--force`。`app.py` 頂部會顯示數據來源係邊個 JSON 檔，
唔會含糊話「yfinance」就算。

## 點樣證明 2025 年數據冇用嚟訓練

1. 訓練同測試係兩個唔同嘅 JSON 檔，檔名已經分開。
2. 訓練程式（`app.py`、`check_*.py`、以及 `backtest_2025.py` 入面計
   mu / Sigma / 權重 / ML 嗰部分）只會開 `train_prices_2020_2024.json`，
   程式碼入面搵唔到 `test_prices_2025.json`。
3. `backtest_2025.py` 會印出檢查：`Train / test 日期無重疊`
  （2024-12-31 < 2025-01-02），8/8 通過先至算數。
## 整手交易 (2026-11-10 新增)
- 買賣以「手」為單位，唔可以買碎股。每手股數見 `data_utils.LOT_SIZES`（港交所規定）：
  1024 快手 100、6823 香港電訊 1,000、0002 中電 500、0941 中移動 500、1299 友邦 200、
  0883 中海油 1,000、9868 小鵬 100、3690 美團 100、0005 匯豐 400、0700 騰訊 100。
- `backtest_utils._rebalance_to_target` 買賣股數一定係手數倍數；差半手以上先買／賣多一手。
- 後果（HK$100,000 本金）：1 手匯豐約 HK$47,000，佔組合約 47%，所以實際權重可以同目標權重
  差幾個百分點，細權重股票（例如保守型 0700 目標 1.35%）會變成 0 手。`check_backtest.py`
  嘅權重上限檢查容差改為「最大 1 手權重」，由數據即時計出。
- 2025 年整手回測（小時線、手續費 $0）：每月 — 保守 $119,199（+19.20%）、平衡 $130,803（+30.80%）、
  進取 $130,568（+30.57%）；每日 — 保守 $119,199、平衡 $137,169（+37.17%）、進取 $130,235。
  全部交易都係手數倍數。整手版明顯差過整股版（每月保守 $132,022／平衡 $134,674／進取 $142,364），
  原因係本金細、每手貴，令好多目標權重買唔到、大量現金閒置。

## K 線圖 (2026-11-10 新增)
- EDA tab 第 4 節有富途式互動 K 線圖（plotly）：日K／月K／年K，滑鼠移到邊支蠟燭就顯示嗰個
  週期嘅開／高／低／收／成交量，升紅跌綠，下面有 range slider。
- OHLC 數據由 `data_utils.fetch_ohlc()` 直接問 yfinance（`auto_adjust=True`），唔經 JSON；
  月K／年K 由 `data_utils.resample_ohlc()` 將日線合成。`app.py` 用 `st.cache_data` 快取。
- 新依賴：`plotly>=5.0,<7`（見 requirements.txt）。
## K 線圖 + 買賣點 + 技術指標 (2026-11-11 新增)
- EDA tab 第 4 節同 2025 年回測 tab 都有富途式互動 K 線圖（plotly）：日K／月K／年K，
  滑鼠移到邊支蠟燭就顯示開／高／低／收／成交量，升紅跌綠，下面有 range slider。
- 2025 年回測 tab 嘅 K 線圖**只顯示 2025-01-01 → 2025-12-31**（日K 245 支、月K 12 支、年K 1 支），
  買入嗰支蠟燭下面有綠色 B、賣出嗰支蠟燭上面有紅色 S（hover 顯示股數、成交價、金額），
  標記來自嗰次回測嘅 `trade_records`。
- 技術指標可以逐條勾：均線 MA5／MA10／MA20／MA30／MA60／MA120／MA250、
  BOLL (20, 2σ)、MACD (12, 26, 9) 副圖。均線／BOLL／MACD 用 2020 年起嘅成段歷史計，
  所以日K 嘅 MA250 出得到；月K／年K 嘅長均線要多過現有數據先出得到（月K MA250 要 250 個月），
  出唔到係正常，唔係壞咗。
- OHLC 由 `data_utils.fetch_ohlc()` 直接問 yfinance（`auto_adjust=True`），`app.py` 用 `st.cache_data` 快取。
## 成交價跟港交所檔位 (2026-11-11 新增)
- yfinance 收市價有任意小數（例如匯豐 2025-04-24 收市 80.2753），顯示做 80.28，
  但 80.28 × 400 = 32,112 同實際金額 32,110.12（80.2753 × 400）對唔上，
  而且 80.28 根本唔係真實可成交嘅價。
- 而家成交之前先將價格捨入到最近嘅港交所檔位（`data_utils.round_to_tick`，
  檔位表見 `data_utils.TICK_TABLE`）：$20–$100 檔位 $0.05，所以 80.2753 → 80.30，
  80.30 × 400 = $32,120.00，價 × 股數 = 金額永遠準確到仙。
  其他例子：68.27 → 68.25、16.575 → 16.58、117.64 → 117.60。
- 捨入只影響成交價（`backtest_utils._rebalance_to_target`），持倉市值仍然用收市價計。
  `check_backtest.py` 加咗兩個檢查：成交價符合檔位、價 × 股數 = 金額準確到仙（現為 52/52）。
- 2025 年整手回測（小時線、手續費 $0，HK$100,000，檔位捨入後）：每月 保守 $119,198、
  平衡 $130,798、進取 $130,569；每日 保守 $119,198、平衡 $137,162、進取 $130,229。
  同捨入前差幾蚊到幾十蚊，係檔位造成嘅正常差異。
## 富途式外觀 (2026-11-11 新增)
- K 線圖而家似富途牛牛：深色底（#171717）、價格／成交量／MACD 軸喺右邊、
  圖例顯示均線最新數值（例如 "MA5 19.62"）、標題顯示最新價同升跌（例如 "20.23 +3.97%"）、
  最新價有條虛線＋右邊價錢牌、滑鼠有十字光標（spike）。
- 週期加咗周K（星期五收週）同季K：日K／周K／月K／季K／年K（`data_utils.resample_ohlc` 支援 W、QE）。
  5日／1分做唔到：1 分鐘數據 yfinance 只保留最近約 7 日，2025 年攞唔到（2026-11-11 實測）。
## 恆指比較 (2026-11-11 新增)
- 2025 tab 嘅每日組合圖改咗做**累計回報 % vs 恆生指數**：兩條線都由 2025-01-02 0% 起計，
  Y 軸係 %（`portfolio_charts.portfolio_vs_hsi_chart`），標題同圖例寫埋最終回報同邊個跑贏。
  圖內文字用英文（matplotlib 預設字體冇中文），中文結論放喺圖下面嘅 Streamlit caption。
- 恆指數據：yfinance `^HSI` 日線調整收市價，2025-01-02 19,623.32 → 2025-12-31 25,630.54，
  全年 **+30.61%**。`download_data.py` 會存成 `data/hsi_2025.json`（`data_utils.load_hsi_prices`
  優先讀 JSON，冇檔先即時下載；注意 yfinance end 係 exclusive，HSI_END 用 2026-01-01 先包埋除夕半日市）。
- 2025 年每日再平衡、HK$1,000,000 本金、整手版實測：進取 +42.6%（跑贏恆指 12.0pp）、
  平衡 +34.9%（跑贏 4.3pp）、保守 +31.6%（跑贏 1.0pp）。三個等級 2025 年都跑贏恆指，
  但保守只贏 1.0pp，唔算多。
- 一句老實話：Y 軸下限唔係死板鎖死 0%，因為 2025 年 4 月組合同恆指都跌穿過 0%
  （組合約 -9%、恆指約 -4%），鎖死 0% 會將嗰段跌幅裁走。
## B/S 標記日期錯一日 — 已修 (2026-11-11)
- Bug：交易時間戳帶住鐘數（例如 2025-04-07 15:30），蠟燭 index 係午夜 00:00，
  `_period_candle_index` 直接用帶鐘數嘅時間去 searchsorted，結果每支 marker 都移後
  一個交易日（4 月 7 號買入畫咗喺 4 月 8 號支蠟燭、4 月 8 號賣出畫咗喺 4 月 9 號；
  1 月 2 號建倉嗰兩單甚至畫咗喺 1 月 3 號）。唔只係 4 月，全年 33 支 marker 全部錯。
- 修正：trade 時間先 normalize 返當日 00:00 再搵蠟燭（日K = 當日；周K = 嗰個星期嘅
  星期五；月K／季K／年K = 嗰段期嘅最後一日）。驗證：日K 33 支全部對返自己交易日，
  周K／月K 抽查亦啱（4 月 7／8 號交易喺周K 歸入 4 月 11 號星期五支蠟燭，月K 歸入 4 月 30 號）。
## 現金選項 + 本金／頻率鎖定 (2026-11-11 01:15 使用者決定，已實施)
- **鎖定**：初始資金 **HK$1,000,000**、**每日再平衡**，側邊欄唔可以再改
  （`BacktestConfig` 預設、`run_fixed_weight_rebalance_backtest` 預設、
  `backtest_2025.py --initial-capital` 預設全部改做 1,000,000／"D"）。
- **現金係第 11 隻資產**（`data_utils.add_cash_asset`）：預期回報 = 無風險利率 3%、
  波動 = 0、同所有股票協方差 = 0；優化器用返同一套約束（和 = 1、不做空、單資產 ≤ 上限），
  所以現金都受上限管（否則 min_variance 會走去 100% 現金）。
  權重表／餅圖會顯示「現金」一欄（CASH 唔可以加落 ASSET_UNIVERSE，否則下載流程會去攞價）。
- **現金計息**：回測入面現金按年息 3% 每日計息（每日收市計一次，每日利息 = 現金 × 3% ÷ 250），
  利息入 `daily_portfolio["interest"]` 欄，`metrics["total_interest"]` 有總數；
  `fixed_weight_2025`（backtest_2025.py）同樣計埋現金利息。
- 2025 年每日再平衡、HK$1,000,000 本金、整手版實測（app）：
  保守現金 20% → **+24.43%**（利息 $6,527，波動 8.3%，MDD -6.4%），
  平衡現金 30% → **+22.83%**（利息 $9,886，波動 11.3%，MDD -9.2%），
  進取現金 0% → **+41.92%**（利息 $276，只係整手零頭，波動 20.0%，MDD -16.5%）。
  對恆指 +30.61%：進取跑贏 11.3pp，**保守輸 6.2pp、平衡輸 7.8pp**——加咗現金之後，
  2025 年升市年保守／平衡跑輸恆指（加現金之前三個等級都贏），報告要誠實寫出嚟。
  驗收：check_portfolio 59/59（新增現金檢查）、check_backtest 56/56（新增全現金利息檢查）、
  backtest_2025 --mock 8/8，三個 tab 全過。
## 現金選項已拎走 (2026-11-11 01:26 使用者決定)
- 現金選項成個拎走：`add_cash_asset`、現金計息、`cash_rate`、`total_interest`、
  權重表／餅圖嘅「現金」處理、2025 tab 嘅現金權重／利息顯示、相關驗收檢查全部刪除，
  程式入面已經搵唔到任何 CASH 字眼。
- 假設返去**全部資金買股票**（唔主動揸現金）；整手交易剩低嘅零頭現金唔計息。
- $1,000,000 本金同每日再平衡嘅鎖定**留返**。
- 2025 年數字返去無現金版：App 整手版保守 +31.62%／平衡 +34.91%／進取 +42.61%；
  `backtest_2025.py` 整股版保守 $1,319,816／平衡 $1,343,000／進取 $1,418,653。
  驗收返去 check_portfolio 45/45、check_backtest 52/52、backtest_2025 --mock 8/8。
- 全部規則寫咗入 `README.md`「規則」一節。

