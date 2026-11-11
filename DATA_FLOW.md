# Data flow — 數據係邊度嚟？

一句話講晒，報告 / presentation 可以直接用呢句：

> **數據由 `download_data.py` 用 yfinance 下載，
> 存成 JSON；之後 `app.py`、`check_*.py`、`backtest_2025.py`
> 全部都係讀嗰兩個 JSON 檔，唔會再直接下載。**
>
> 2026-11-11 返用 yfinance（之前短暫轉過富途，但富途 K_60M 小時線令 MA5 變階梯狀，
> 真實 yfinance 小時線 MA5 平滑——見下面「小時K 均線 MA5」一節）。唔使開 OpenD。

## 圖

```
yfinance (Yahoo Finance)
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
        └─► data/test_prices_2025_hourly.json  (1,710 個小時 bar，2025 年，1h)
                  │
                  └─► app.py「2025 年樣本外回測」tab（2025 年回測專用；訓練繼續用日線）
                      注意：yfinance 1h 返嚟嘅係未調整股息嘅 raw 價，要用
                      adjust_hourly_with_daily() 用日線調整價逐日校正（見 data_utils.py），
                      校正後每日最後一個小時 bar 嘅價 = 當日日線收市價。
```

## 每個腳本做咩

| 腳本 | 會唔會 call yfinance？ | 讀咩 | 寫咩 |
| --- | --- | --- | --- |
| `download_data.py` | **會，唯一一個** | yfinance | `data/train_prices_2020_2024.json`、`data/test_prices_2025.json` |
| `app.py` | 唔會 | `data/train_prices_2020_2024.json`（經 `load_locked_prices()`） | —（畫面顯示） |
| `check_data.py` 等 4 個 | 唔會（`--mock` 除外，mock 係離線模擬數據） | 同上 | `reports/` 圖表同 CSV |
| `backtest_2025.py` | 唔會（JSON 唔存在時先至會經 `load_locked_prices()` 下載一次） | train JSON（訓練）、test JSON（評估） | `reports_2025/`、`data/` |
| `data_utils.py` | 只有 `download_prices_json()` / `fetch_market_data()` / `fetch_ohlc()` / `fetch_hsi_prices()` 會，係上面兩個函數嘅底層 | — | — |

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
- OHLC 數據由 `data_utils.fetch_ohlc()` 直接問 yfinance（auto_adjust=True，已調整股息與拆股），唔經 JSON；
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
- OHLC 由 `data_utils.fetch_ohlc()` 直接問 yfinance（auto_adjust=True），`app.py` 用 `st.cache_data` 快取。
## 成交價跟港交所檔位 (2026-11-11 新增)
- 收市價有任意小數（例如匯豐 2025-04-24 收市 80.2753），顯示做 80.28，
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
  5日／1分做唔到（而家）：1 分鐘數據 yfinance 只保留最近約 7 日，2025 年攞唔到（2026-11-11 實測）。
## 恆指比較 (2026-11-11 新增)
- 2025 tab 嘅每日組合圖改咗做**累計回報 % vs 恆生指數**：兩條線都由 2025-01-02 0% 起計，
  Y 軸係 %（`portfolio_charts.portfolio_vs_hsi_chart`），標題同圖例寫埋最終回報同邊個跑贏。
  圖內文字用英文（matplotlib 預設字體冇中文），中文結論放喺圖下面嘅 Streamlit caption。
- 恆指數據：yfinance `^HSI` 日線收市價，2025-01-02 19,623.32 → 2025-12-31 25,630.54，
  全年 **+30.61%**。`download_data.py` 會存成 `data/hsi_2025.json`（`data_utils.load_hsi_prices`
  優先讀 JSON，冇檔先即時下載；HSI_END 用 2026-01-01 先包埋除夕半日市）。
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
## 技術訊號 (2026-11-11 新增)
- `signals.py` 由日線收市價計指標（數式同 `eda_charts.kline_figure` 一致）再評分：
  MA（均線順排＋收市價相對 MA120／MA250）、MACD（DIF vs DEA）、BOLL（%B > 0.8／< 0.2），
  總分 -3..+3。`panel_scores` 畀回測過濾用，`latest_signals` 畀儀表板用。
- `backtest_utils.run_fixed_weight_rebalance_backtest(..., scores=...)` 傳入總分表會做趨勢過濾
  （總分 < 0 唔買，權重重新分配；冇一隻合格就嗰日唔再平衡）；唔傳就等於舊版行為。
- 雙 regime 驗證（2025 升市＋2022 跌市，日線）：過濾 6 個組合只幫到 1 個，其餘 5 個變差
  （進取型 2025 年 +41.04% → +9.37%），交易單數多 5–8 倍，所以訊號只做「📶 技術訊號」tab
  追蹤顯示，唔用嚟交易。驗收：`check_signals.py` 14/14。
## 三層跟蹤框架 (2026-11-11 新增)
- `regime.py` 由日線收市價計特徵（MA5/10/20/30/60/120/250、MA120/MA250 斜率、
  BOLL 中軌／上下軌／%B、MACD DIF/DEA/柱、連續收於 MA20／中軌下方日數），再分三層：
  第一層均線定模式（多頭／空頭／震盪，週線空頭會將日線多頭降級做震盪），
  第二層 BOLL 定位置（多頭回踩中軌／中軌有效跌破暫停；空頭反彈至中軌受阻／連續 2 日
  收於中軌上方先算修復觀察），第三層 MACD 定動能（零軸上方死叉收緊、零軸下方金叉
  唔當買入信號）；分層出場（MA20 連續 2 日下方／MA60／MA120/MA250 斜率向下）優先級最高。
- 唔做空：空頭模式只係不抄底（exit 或 hold，絕對唔會 buy）。唔揸現金：權重重新分配，
  全部 exit 就嗰日唔再平衡。MA5／MA10 短線規則唔用（嗰兩條針對獨立短線倉位）。
- `backtest_utils.run_fixed_weight_rebalance_backtest(..., actions=regime.panel_actions(prices))`
  傳入動作表會按框架交易；唔傳就等於舊版行為（預設關閉）。`actions` 優先於 `scores`。
- 雙 regime 驗證（2025 升市＋2022 跌市，日線）：$0 手續費下 6 個組合全部改善
  （進取型 2022 年 -44.72% → +0.60%）；0.1% 手續費下 4 個仍然改善，
  進取型 2025 年（+1.87pp → -3.61pp）同保守型 2022 年（+1.98pp → -1.76pp）轉負。
  決定：框架只做「📶 技術訊號」tab 追蹤顯示，唔用嚟交易。驗收：`check_regime.py` 16/16。
## 組合 vs 恆指動畫 (2026-11-11 新增)
- 2025 年回測 tab 靜態組合 vs 恆指圖下面加咗**動畫版**（Plotly）：
  撳 ▶ 播放會由而家停嗰格繼續播，逐日畫出組合同恆指嘅累計回報，全年播完約 10 秒；
  想由 2025 年 1 月 2 日由頭播就撳 ↺ 由頭播。
- 2026-11-11 13:19 暫停後繼續播修復：之前 ▶ 播放用咗 fromcurrent=False，每次撳都由頭播，
  暫停之後唔可以由暫停嗰日繼續。而家 ▶ 改做 fromcurrent=True（resume）、另加 ↺ 由頭播
  （fromcurrent=False），K 線動畫同呢個圖一齊改，行為一致。
  2026-11-11 13:29 使用者回報動畫「播唔到」：slider 預設最後一日，圖一開已經喺尾格，
  撳 ▶ 會即刻完。修復：兩個動畫嘅 slider 預設改做第一日（2025-01-02），圖一開只係起點，
  撳 ▶ 先會由頭播到尾；全年走勢請睇上面嗰張靜態圖。
- 2026-11-11 13:29 使用者回報呢個動畫「播唔到」：原因係 app 嘅日期 slider 預設最後一日
  （2025-12-31），圖一開已經喺尾格，撳 ▶（由而家嗰格繼續，fromcurrent=True）會即刻完，
  睇落似播唔到。修復：兩個動畫嘅 slider 預設改做**第一日（2025-01-02）**，圖一開只係起點，
  撳 ▶ 先會由頭播到尾；想一次過睇全年走勢請睇上面嗰張靜態圖。K 線動畫同呢個圖一齊改。
- 2026-11-11 10:27 使用者回報兩個問題，已修：
  1. **第二次撳播放唔郁**：原因係播放掣用咗 ，播完停喺尾格再撳就由尾格開始、
     即刻完，睇落似壞咗。改做 ，每次撳 ▶ 都由 2025-01-02 由頭播，播完再撳都會重播。
  2. **Plotly 內置時間軸拖唔郁**：喺 Streamlit 入面拖唔郁，所以拎走咗 Plotly 內置 slider，
     改用 app 嘅 Streamlit 日期 slider（，交易日先有，預設最後一日即係全年），
     圖一開就畫到揀嗰日為止； 加咗  參數接呢個日期。
     同時加咗 （）快取 2025 年回測結果，拖 slider 嗰陣唔使重跑回測，唔會 lag。
  3. 播放／暫停掣由左上角搬去**右上角**，標題靠左，頂部留多咗位，唔會再遮住標題同圖例。
- 驗證：動畫修復測試 14/14 通過（initial_index 初始數據＋標題、預設全年、clamp、冇 Plotly slider、
  播放 fromcurrent=False、暫停掣、掣右上角、標題靠左、頂部 margin、frames 齊全）；全套驗收
  check_data PASS、check_portfolio 45/45、check_ml 42/42、check_backtest 52/52、
  check_signals 14/14、check_regime 16/16、backtest_2025 --mock 8/8、5-tab render（日K＋小時K 預設）OK。

## 組合 vs 恆指動畫 (2026-11-11 新增)
- 2025 年回測 tab 靜態組合 vs 恆指圖下面加咗**動畫版**（，Plotly）：
  撳左上角 **▶ 播放** 就會由 2025 年 1 月 2 日開始，逐日畫出組合同恆指嘅累計回報，全年播完約 10 秒；
  拖下面條時間軸可以跳去任何一日，標題會顯示嗰日嘅組合／恆指回報。
- 每個交易日一格（真實數據 246 格，mock 261 格），每格 40ms；X 軸（全年）同 Y 軸（兩條線全段
  最低／最高）固定，播嗰陣條線唔會跳；小時線輸入會先重抽樣做每日收市（每日最後一枝），同指標計法一致。
- 驗證：mock 回測 19/19 通過（246/261 格、首尾格點數、播放／暫停掣、時間軸步數、固定軸、標題回報、
  尾格回報同回測一致、圖 JSON 約 2.6 MB）；全套驗收 check_data PASS、check_portfolio 45/45、
  check_ml 42/42、check_backtest 52/52、check_signals 14/14、check_regime 16/16、
  backtest_2025 --mock 8/8、5-tab render（日K＋小時K 預設）OK。

## K 線 OHLC 本地快取 (2026-11-11 新增)
- K 線圖嘅 OHLC 而家唔再每次開 app 都由 yfinance 下載：第一次開某隻股票嗰陣下載一次，存成
  （日K）／（小時K），之後開 app
  （甚至 restart）都直接讀檔，唔使再上網。邏輯同訓練／測試價一樣：有檔就讀檔，冇檔先下載。
- 入口：／（app.py 經 ／
   用佢哋）。快取按（ticker, start, end）認；壞檔或唔啱請求就重新下載；
  mock 模式唔讀唔寫檔。
- 檔名例子：、。格式同價格 JSON 一致
  （ticker／start／end／source／ohlc 行，日K 日期 ，小時K ）。
- 驗證：專用測試 `~/workspace/test_ohlc_cache.py` **22/22 通過**（mock 檢測、真實 yfinance 數據檢測、
  MA5 形狀對比、圖嘅 MA5 ＝人手 rolling mean、mock 快取被拒絕重下載、舊富途 source 被拒絕、
  真實快取照用、10 隻股票 mock 全部無日內變化）；全套驗收
  check_data PASS、check_portfolio 45/45、check_ml 42/42、check_backtest 52/52、
  check_signals 14/14、check_regime 16/16、backtest_2025 --mock 8/8、5-tab render（日K＋小時K 預設）OK。

## 小時K 均線 MA5 階梯狀：快取驗證 (2026-11-11 新增)
- 2026-11-11 14:05 使用者回報：6823.HK 小時K 嘅 MA5 睇落好「tricky」（階梯狀、長平坦段），懷疑數據錯。
  查證結果：**均線計法本身冇錯**（`kline_figure` 嘅 MA5 ＝小時收市價 `rolling(5).mean()`，同人手計嘅
  rolling mean 完全一致）；問題係**小時線 OHLC 快取可能係 mock／壞數據**——mock 小時線將日收盤價
  重複做 7 支，每日得 1 個收市價，令 MA5 平坦 28.6%（階梯狀）；真實小時線（yfinance 獨立核實，
  6823 全年 2025）每日有 2–7 個唔同收市價，冇一日得 1 個，MA5 只平坦 9.3%、最長平坦段得 3 支 bar。
- 修復（`data_utils.py`）：`load_ohlc_hourly_cached`／`load_ohlc_cached` 讀快取時加咗兩重驗證——
  (1) 快取嘅 `source` 一定要係 yfinance（小時K `"yfinance-1h"`、日K `"yfinance"`），唔係就重新下載；
  (2) 小時K 快取一定要有日內變化（`_hourly_has_intraday_variation`：超過一半日子得 1 個收市價就當
  mock／壞數據，印 `[WARN]` 後重新由 yfinance 下載）。舊嘅壞快取會自動被換走，唔使人手刪檔。
- 2026-11-11 14:30 使用者回報：刪咗快取、重新由富途下載之後 MA5 仲係階梯狀。結論：**問題唔係快取，
  係富途 K_60M 小時線本身**（富途返嚟嘅數據令 MA5 變階梯狀，原因未明）。決定：**成個數據源返用
  yfinance，移除富途**（見下面「返用 yfinance」一節）。實測：真實 yfinance 小時線 MA5 平滑
  （6823：平坦 4.1%、最長平坦段 2 支 bar），最後一枝小時收市價同日線調整價完全一致
  （2025-12-31：10.7723 = 10.7723）。
- 驗證：專用測試 `~/workspace/test_ohlc_cache.py` **21/21 通過**（mock 檢測、真實數據檢測、MA5 形狀對比、
  圖嘅 MA5 ＝人手 rolling mean、mock 快取被拒絕重下載、錯 source 被拒絕、真實快取照用、10 隻股票 mock
  全部無日內變化）；全套驗收（見下）。

## 小時K (2026-11-11 新增)
- 2025 年回測 tab 嘅 K 線圖加咗**小時K**：週期選項而家係日K／周K／月K／季K／年K／小時K。
  小時K 用 yfinance 1h 真實 OHLC（`data_utils.fetch_ohlc_hourly`，唔係由小時線收市價合成），
  每日 7 支（09:30／10:30／11:30／12:30／13:30／14:30／15:30），最後一支（15:30，覆蓋 15:30–16:00）
  嘅收市價即係 16:00 收市價，2025 年共約 1,710 支。1h 返嚟嘅係 raw 價，要用日線調整價逐日校正股息
  （`data_utils._adjust_ohlc_hourly`，同 `adjust_hourly_with_daily` 一樣嘅因子，一次過套落四欄）。
- 小時K 嘅均線／BOLL／MACD 用 **2025 年小時線**計（唔係 2020 年起嘅日線），MA250 要 250 支
  小時線（約 42 個交易日）先出得到；其他週期繼續用 2020 年起嘅日線歷史計。
- B／S 標記喺嗰日最後一支（收市）蠟燭：交易一定係每日再平衡收市嗰陣發生，所以就算 trade
  時間戳係 yfinance 嘅 15:30（start-labeled，覆蓋 15:30–16:00），都會對返同一日嘅 15:30 蠟燭
  （`eda_charts._period_candle_index` 小時K 分支）。
- X 軸隱藏咗非交易時段（收市後 16:30 → 第二朝 09:30、午市 12:30 → 13:00），等蠟燭連續；
  hover 顯示埋時間（2025-04-07 15:30），唔係淨係日期。
- EDA tab（2020–2025）冇小時K，因為小時數據只覆蓋 2025 年。
- 驗證：專用測試 `~/workspace/test_ohlc_cache.py` **22/22 通過**（mock 檢測、真實 yfinance 數據檢測、
  MA5 形狀對比、圖嘅 MA5 ＝人手 rolling mean、mock 快取被拒絕重下載、舊富途 source 被拒絕、
  真實快取照用、10 隻股票 mock 全部無日內變化）；全套驗收 check_data PASS、check_portfolio 45/45、
  check_ml 42/42、check_backtest 52/52、check_signals 14/14、check_regime 16/16、
  backtest_2025 --mock 8/8、5-tab render（日K＋小時K）OK。

## 週期 K 線唔見咗成支蠟燭 (2026-11-11 修復)
- 2026-11-11 13:37 使用者回報：6823.HK 月K 唔見咗 1／5／8／11 月（得 8 支蠟燭，均線都斷開）。
  原因唔係數據唔見咗，而係 `data_utils.resample_ohlc` 用**曆法期尾**做蠟燭日期（月K 係每月 31 號），
  而 `eda_charts.kline_figure` 嘅 rangebreaks 會隱藏週末同 2025 年假期——1-31 係農曆新年假期
  （喺假期表入面）、5-31 係星期六、8-31 係星期日、11-30 係星期日，呢 4 支蠟燭喺 browser 畫嗰陣
  俾 rangebreaks 隱藏咗。日K 唔受影響（每日蠟燭本身就係交易日）；周K 用 W-FRI（星期五收週）
  本身已經避開週末，但星期五係假期嗰週（例如 2025-04-18 耶穌受難日）一樣會唔見。
- 修復：`resample_ohlc` 而家用**期內最後一個交易日**做蠟燭日期（唔係曆法期尾）：2025 年月K 變做
  1-28／2-28／3-31／4-30／5-30／6-30／7-31／8-29／9-30／10-31／11-28／12-31，全部係交易日，
  rangebreaks 再唔會隱藏任何一支。OHLC 數值本身完全冇變，只係改咗日期；B／S 標記落點不變
  （`_period_candle_index` 用 searchsorted，交易一樣對返嗰個月嘅蠟燭）。
- 驗證：專用測試 67/67 通過（成因、10 隻股票 × 日K／周K／月K／季K／年K 全部數目啱＋冇一支俾
  rangebreaks 隱藏、B／S 標記落點、月K 動畫 12 格）；全套驗收 check_data PASS、check_portfolio 45/45、
  check_ml 42/42、check_backtest 52/52、check_signals 14/14、check_regime 16/16、
  backtest_2025 --mock 8/8、5-tab render（日K＋小時K 預設）OK、動畫測試 39/39。
  注意：mock 日線用 `bdate_range`，唔識港股假期，所以驗證嗰陣要先剔走 15 個 2025 年港股假期
  先至模擬到真實 yfinance 日線（246 個交易日）。

## 每小時再平衡 (2026-11-11 新增)
- 2026-11-11 13:47 使用者問：有小時K 數據，點解交易永遠只係 15:30，唔喺 10:30 或者 13:00 買賣？
  原因係再平衡頻率鎖死咗每日一次（每個交易日收市檢查一次），小時線只係用嚟畫 K 線圖同計市值，
  唔係用嚟觸發交易。使用者揀咗加返「每小時再平衡」。
- 實現：`backtest_utils.FREQ_LABELS` 加咗 `"H": "每小時"`；`_fixed_weight_schedule` 嘅 "H" 分支
  返返每一個 bar（小時線 = 每小時；日線 = 每日，同 "D" 一樣）；`rebalance_schedule` 嘅 "H" 分支
  同 "D" 一樣（每個 bar 都係檢查點，min_history 用 bar 數計）。2025 tab 加咗再平衡頻率 radio
  （每日／每小時，預設每小時），揀咗之後經 `_cached_2025_backtest(rebalance_freq=freq)` 跑回測。
- **大前提（使用者原話）：買賣一定要符合規則。** 頻率只係決定幾時檢查，唔會改變買賣規則——
  `_rebalance_to_target` 依然只會喺權重偏離超過半手嗰陣先落單。驗證：價錢唔郁（flat）嗰陣，
  "H" 建倉之後零交易；mock 入面 "H" 檢查 1,827 次但只係落咗 108／348／332 單（保守／平穩／進取），
  唔係 1,827 單。
- **使用者舉嘅例子（0005.HK 10:30 係 80.5、13:00 升到 85.5）實測唔會賣**：6.2% 升幅只係令權重偏離
  約 $15,500，但 0005 一手 400 股，半手約 $17,100，偏離未夠半手，規則唔會觸發。原因係建倉嗰陣
  整手捨入令 0005 已經低過目標權重約 1.7pp，升幅要先補返呢個差距先至有超額；由目標權重計起，
  0005 要升約 7% 先至夠半手。18% 升幅實測會喺 13:00 嗰支 bar 賣（唔係等 15:30）。如果想 6.2%
  呢類升幅都觸發買賣，就要改低個門檻（例如四分一手或者固定百分比），呢個未做，等使用者決定。
- 注意：mock 小時線係將日收盤價重複做 7 支 bar，日內價錢唔郁，所以 mock 嘅 D vs H 回報對比
  唔能夠反映真實即日波動嘅效果；真實 D vs H 回報要用 yfinance 小時數據先計到（使用者仲未跑
  `python download_data.py --force`）。
- 驗證：專用測試 21/21 通過（`~/workspace/test_hourly_rebalance.py`）；全套驗收 check_data PASS、
  check_portfolio 45/45、check_ml 42/42、check_backtest 52/52、check_signals 14/14、
  check_regime 16/16、backtest_2025 --mock 8/8、5-tab render（日K＋小時K 預設）OK、
  動畫測試 39/39、resample 測試 67/67。

## K 線圖動畫 + 買賣點 (2026-11-11 新增)
- 2025 年回測 tab 嘅「📈 K 線圖 + 買賣點（2025 年）」下面加咗**動畫版**（`eda_charts.kline_animated`，
  Plotly）：跟住上面揀嘅股票同週期，撳右上角 ▶ 播放就會由 2025 年 1 月 2 日由頭播，蠟燭逐格畫出，
  B（買入）／S（賣出）標記會喺交易嗰格出現；每格標題會更新做嗰格日期同到嗰刻為止嘅 B／S 數目。
- 格數：日K／周K／月K／季K／年K 每支蠟燭一格（日K 真實數據 246 格）；小時K **每週一格**（53 格），
  每格一次過出嗰星期嘅小時蠟燭——每日一格檔案會去到 ~14 MB，播起嚟太慢。B／S 標記用返靜態圖嘅
  `_period_candle_index` 落點（交易對返收市蠟燭），再用 bisect 計佢屬於邊格。
- 同組合 vs 恆指動畫一樣：三粒掣喺右上角——▶ 播放（`fromcurrent=True`，由而家停嗰格繼續播，
  暫停之後撳佢會由暫停嗰日繼續）、⏸ 暫停、↺ 由頭播（`fromcurrent=False`，由 2025-01-02 由頭播）。
  2026-11-11 13:19 使用者回報：撳暫停之後再撳 ▶ 會跳返去頭，唔可以由暫停嗰日繼續——原因係之前
  ▶ 播放用咗 `fromcurrent=False`（為咗修「播完再撳唔郁」）。而家 ▶ 改做 resume、另加 ↺ 由頭播，
  兩個行為都有掣。Plotly 內置時間軸
  喺 Streamlit 入面拖唔郁，所以拎走咗，改用 app 嘅 Streamlit 日期 slider
  （`kline2025_anim_date_<股票>_<週期>`，預設最後一格即係全年），圖一開就畫到揀嗰格為止；
  播放／暫停掣喺右上角，標題靠左；X 軸（全年）同 Y 軸（全年最高／最低加 6% 位，留位畀 B／S 標記）
  固定，播嗰陣唔會縮放。播放速度自適應：全年播完約 10 秒。
- 動畫圖只畫蠟燭 + B／S，**唔包括均線／BOLL／MACD／成交量**（請睇上面嗰張靜態圖），等個圖唔會太大、
  播得順；日K 動畫圖 JSON 約 3.0 MB、小時K 約 3.9 MB（mock 數字，真實 yfinance 7 支／日會細啲）。
- 驗證：專用測試 40/40 通過（日K 格數／首尾日期／B 出現時機／S 出現時機／標題 B／S 數目／
  initial_index／clamp／冇 Plotly slider／播放 fromcurrent=False／掣右上角／標題靠左／固定軸／
  圖 JSON < 4 MB；小時K 週格數／每週蠟燭數／hour rangebreaks／B 出現週／冇交易同空數據）。
  2026-11-11 13:19 暫停後繼續播修復：專用測試 37/37 通過（日K＋小時K＋組合 vs 恆指三粒掣：
  ▶ 播放 fromcurrent=True 會由暫停嗰格繼續、↺ 由頭播 fromcurrent=False 會由頭播、⏸ 暫停、
  暫停嗰格標題同蠟燭數目正確）；全套驗收 check_data PASS、check_portfolio 45/45、check_ml 42/42、
  check_backtest 52/52、check_signals 14/14、check_regime 16/16、backtest_2025 --mock 8/8、
  5-tab render（日K＋小時K 預設）OK。

## 返用 yfinance，移除富途 (2026-11-11，使用者決定)
- 2026-11-11 14:05–14:30：6823.HK 小時K 嘅 MA5 變階梯狀。先懷疑係 mock／壞快取，加咗快取驗證
  （source 一定要係富途＋日內有變化）同埋叫使用者刪快取重下載，但**刪完重下載都仲係階梯狀**——
  證明問題唔係快取，係**富途 K_60M 小時線本身**（原因未明）。使用者決定：**成個數據源返用 yfinance，
  移除富途 OpenAPI**。`data_utils.py` 嘅下載層（`fetch_market_data`／`_download_close`／
  `_download_close_hourly`／`fetch_ohlc`／`fetch_ohlc_hourly`／`fetch_hsi_prices`）全部返用 yfinance；
  `download_data.py` 返用 yfinance 版（`--force` 備份改做 `*.futu.bak`）；`requirements.txt` 返用
  `yfinance>=0.2.40,<2`，唔使裝 futu-api、唔使開 OpenD。
- 小時線：yfinance 1h 每日 7 枝（09:30／10:30／11:30／12:30／13:30／14:30／15:30，start-labeled），
  2025 年全年每隻約 1,710 枝；最後一枝（15:30，覆蓋 15:30–16:00）嘅收市價即係 16:00 收市價。
  1h 返嚟嘅係未調整股息嘅 raw 價，要用 `adjust_hourly_with_daily()` 用日線調整價逐日校正
  （實測：0883 高約 10.6%、0941 高約 10.4%、6823 高約 10.3%，全部高息股；冇派息嘅 9868／3690 差 0%）。
  K 線小時 OHLC 一樣要校正（`_adjust_ohlc_hourly`：同一個因子一次過套落 Open／High／Low／Close 四欄）。
- 恆指：yfinance 代號 `^HSI`（auto_adjust=True）。
- 安全措施：`download_data.py --force` 覆蓋之前會將舊檔備份做 `*.futu.bak`；下載失敗回退到模擬數據時
  唔會寫入 JSON（會直接報錯停低），唔會用假數據覆蓋真數據；恆指下載失敗只係警告，唔會阻住成個下載。
- 驗證：真實 yfinance 小時線 MA5 平滑（6823：平坦 4.1%、最長平坦段 2 支 bar，圖嘅 MA5 ＝人手 rolling mean），
  最後一枝小時收市價同日線調整價完全一致（2025-12-31：10.7723 = 10.7723）；恆指 2025-01-02 收 19,623.32 →
  2025-12-31 收 25,630.54（+30.61%），同之前一致。**用家要跑 `python download_data.py --force`**
  將 4 個 JSON 重新由 yfinance 下載（舊富途版會備份做 `*.futu.bak`），跑完將輸出貼返嚟核實行數同日期範圍，
  再重新計訓練權重同 2025 年回測數字（yfinance 版數字會同富途版有少少唔同，係調整因子唔同造成，唔係錯）。
  同時要刪走舊嘅 OHLC 快取（`data/ohlc_*.json`、`data/ohlc_hourly_*.json`），等佢哋由 yfinance 重新下載
  （舊快取 source 係 futu，會自動被拒絕重下載，但手動刪乾淨啲）。

## （舊）富途 OpenAPI 做唯一數據源 (2026-11-11，已經撤銷)

