# Data flow — 數據係邊度嚟？

一句話講晒，報告 / presentation 可以直接用呢句：

> **數據由 `download_data.py` 用富途 OpenAPI 下載，
> 存成 JSON；之後 `app.py`、`check_*.py`、`backtest_2025.py`
> 全部都係讀嗰兩個 JSON 檔，唔會再直接下載。**
>
> 2026-11-11 起唯一數據源係富途 OpenAPI（取代 Yahoo Finance），
> 要先開 OpenD 並登入富途戶口先可以下載（預設 127.0.0.1:11111）。

## 圖

```
Futu OpenAPI (富途)
        │
        ▼
  download_data.py          ← 唯一會 call 富途 OpenAPI 嘅腳本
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
        └─► data/test_prices_2025_hourly.json  (1,467 個小時 bar，2025 年，K_60M)
                  │
                  └─► app.py「2025 年樣本外回測」tab（2025 年回測專用；訓練繼續用日線）
                      注意：富途小時線已經係前復權（QFQ），同日線同一個調整口徑，
                      唔使再用人手校正；每日最後一個小時 bar 嘅價 = 當日日線收市價。
                      （yfinance 年代要 adjust_hourly_with_daily 校正，已經唔再用。）
```

## 每個腳本做咩

| 腳本 | 會唔會 call 富途 OpenAPI？ | 讀咩 | 寫咩 |
| --- | --- | --- | --- |
| `download_data.py` | **會，唯一一個** | 富途 OpenAPI | `data/train_prices_2020_2024.json`、`data/test_prices_2025.json` |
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
唔會含糊話「富途」就算。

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
- OHLC 數據由 `data_utils.fetch_ohlc()` 直接問富途 OpenAPI（K_DAY，QFQ 前復權），唔經 JSON；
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
- OHLC 由 `data_utils.fetch_ohlc()` 直接問富途 OpenAPI（K_DAY，QFQ 前復權），`app.py` 用 `st.cache_data` 快取。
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
  轉用富途之後分鐘線覆蓋約 8 年，技術上攞得到 2025 年分鐘數據，但 K 線圖未做 1 分鐘支援。
## 恆指比較 (2026-11-11 新增)
- 2025 tab 嘅每日組合圖改咗做**累計回報 % vs 恆生指數**：兩條線都由 2025-01-02 0% 起計，
  Y 軸係 %（`portfolio_charts.portfolio_vs_hsi_chart`），標題同圖例寫埋最終回報同邊個跑贏。
  圖內文字用英文（matplotlib 預設字體冇中文），中文結論放喺圖下面嘅 Streamlit caption。
- 恆指數據：富途 `HK.800000` 日線收市價，2025-01-02 19,623.32 → 2025-12-31 25,630.54，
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
## K 線 OHLC 本地快取 (2026-11-11 新增)
- K 線圖嘅 OHLC 而家唔再每次開 app 都由富途下載：第一次開某隻股票嗰陣下載一次，存成
  （日K）／（小時K），之後開 app
  （甚至 restart）都直接讀檔，唔使再上網。邏輯同訓練／測試價一樣：有檔就讀檔，冇檔先下載。
- 入口：／（app.py 經 ／
   用佢哋）。快取按（ticker, start, end）認；壞檔或唔啱請求就重新下載；
  mock 模式唔讀唔寫檔。
- 檔名例子：、。格式同價格 JSON 一致
  （ticker／start／end／source／ohlc 行，日K 日期 ，小時K ）。
- 驗證：假 Futu server（stub）18/18 通過（首次下載＋存檔、Futu 斷線下第二次照讀檔、
  壞檔重新下載、mock 唔寫檔、JSON round-trip 一致、唔同股票唔會用錯檔）；全套驗收
  check_data PASS、check_portfolio 45/45、check_ml 42/42、check_backtest 52/52、
  check_signals 14/14、check_regime 16/16、backtest_2025 --mock 8/8、5-tab render（日K＋小時K 預設）OK。

## 小時K (2026-11-11 新增)
- 2025 年回測 tab 嘅 K 線圖加咗**小時K**：週期選項而家係日K／周K／月K／季K／年K／小時K。
  小時K 用富途 K_60M 真實 OHLC（`data_utils.fetch_ohlc_hourly`，唔係由小時線收市價合成），
  每日 6 支（10:30／11:30／12:00／14:00／15:00／16:00），最後一支係收市價，2025 年共 1,467 支。
- 小時K 嘅均線／BOLL／MACD 用 **2025 年小時線**計（唔係 2020 年起嘅日線），MA250 要 250 支
  小時線（約 42 個交易日）先出得到；其他週期繼續用 2020 年起嘅日線歷史計。
- B／S 標記喺嗰日最後一支（收市）蠟燭：交易一定係每日再平衡收市嗰陣發生，所以就算 trade
  時間戳係 yfinance 年代嘅 15:30（富途係 16:00），都會對返同一日嘅 16:00 蠟燭
  （`eda_charts._period_candle_index` 小時K 分支）。
- X 軸隱藏咗非交易時段（收市後 16:30 → 第二朝 09:30、午市 12:30 → 13:00），等蠟燭連續；
  hover 顯示埋時間（2025-04-07 16:00），唔係淨係日期。
- EDA tab（2020–2025）冇小時K，因為小時數據只覆蓋 2025 年。
- 驗證：假 Futu server（stub）30/30 通過（小時 OHLC、marker 落點、Dec 31 顯示、hour rangebreaks、hover 時間格式），
  日K 回歸亦通過；全套驗收 check_data PASS、check_portfolio 45/45、check_ml 42/42、check_backtest 52/52、
  check_signals 14/14、check_regime 16/16、backtest_2025 --mock 8/8、5-tab render（日K＋小時K）OK。

## 富途 OpenAPI 做唯一數據源 (2026-11-11，使用者決定)
- 2026-11-11 起**全部數據都由富途 OpenAPI 攞**，yfinance 已經完全停用：
  `download_data.py` 一次過下載訓練日線、測試日線、測試小時線、恆指，存成 JSON；
  `data_utils.py` 嘅下載函數（`fetch_market_data`／`fetch_ohlc`／`fetch_hsi_prices`）
  全部改用富途；舊嘅 `download_data_futu.py`（小時線專用）已經合併入 `download_data.py`。
- 前置：安裝 OpenD 並登入富途戶口，`pip install futu-api`，OpenD 跑喺 127.0.0.1:11111。
  唔使錢：開戶免費，歷史 K 線配額有 300 個（使用者實測 2026-11-11，Hist KL 0/300），
  10 隻股票加恆指先用 11 個。港股行情權限 HK Stocks LV1。
- 點解轉：yfinance 小時線係未調整股息嘅 raw 價，要人手校正；富途 QFQ 係 server 嗰邊
  做咗除權除息，日線同小時線同一個口徑，唔使校正。但係富途 QFQ 同 Yahoo 調整收市價
  嘅股息調整因子唔同（實測：0883 最大差 7.00%、0005 6.39%、6823 5.18%，無派息股
  9868／3690 差 0.00%），所以兩邊數據唔可以混用——轉晒用富途先至一致。
- 小時線：富途 K_60M 每日 6 枝，以結束時間標記（10:30／11:30／12:00／14:00／15:00／16:00），
  2025 年全年每隻 1,467 枝（yfinance 版係 1,710 枝，每日 7 枝）；最後一枝都係收市價。
  每次請求最多 1,000 枝，要用 `page_req_key` 分頁攞。
- 恆指：富途代號 HK.800000（K_DAY）。
- 安全措施：`download_data.py --force` 覆蓋之前會將舊檔備份做 `*.yfinance.bak`；
  下載失敗回退到模擬數據時唔會寫入 JSON（會直接報錯停低），唔會用假數據覆蓋真數據；
  恆指下載失敗只係警告，唔會阻住成個下載。
- 驗證狀態：下載邏輯已用假 Futu server（stub）測過——分頁、代號轉換（1024.HK → HK.01024）、
  JSON 格式、日線對照全部通過。真實下載要喺有 OpenD 嘅部機跑 `python download_data.py --force`，
  跑完將輸出貼返嚟核實行數同日期範圍，再重新計訓練權重同 2025 年回測數字
  （富途版數字會同 yfinance 版有少少唔同，係調整因子唔同造成，唔係錯）。
  （stub 測試仲捉到一個真 bug：用 RangeIndex 嘅 Series 起 DatetimeIndex DataFrame 會全部變 NaN，
  已經用 .to_numpy() 修好。）

