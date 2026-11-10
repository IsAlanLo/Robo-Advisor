# 港股 Robo-Advisor & Portfolio Optimisation Dashboard（課程原型）

AI & Machine Learning in FinTech 課程專案原型。固定資產池為 10 隻港股，流程為
「風險問卷 → 風險等級 → Markowitz 推薦組合（可選 ML 增強預期收益）」。

> 課程原型，**不構成投資建議**。

## 目前進度

| 階段 | 內容 | 狀態 |
| --- | --- | --- |
| 1 | 數據下載／清洗／統計 + EDA | ✅ 已完成 |
| 2 | Markowitz 優化、有效前沿、推薦組合頁 | ⏳ 待開發 |
| 3 | ML（RandomForest）預測收益增強 Markowitz | ⏳ 待開發 |

## 文件結構

```
gp/
├── app.py              # Streamlit 入口：階段 1 為「數據與 EDA」頁
├── data_utils.py       # 資產池、yfinance 下載、清洗、年化統計、模擬數據 fallback
├── eda_charts.py       # EDA 圖表（歸一化走勢、收益/波動、相關性熱力圖、分佈）
├── check_data.py       # 階段 1 驗收腳本（CLI 自檢 + 輸出圖表/CSV）
├── requirements.txt    # 固定依賴
└── README.md
```

## 安裝與運行

```powershell
cd "C:\Users\alan8\Documents\hsu\fin tech\gp"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

瀏覽器會打開 http://localhost:8501 。

驗收腳本（不開 UI，直接驗證數據層）：

```powershell
python check_data.py            # 使用 yfinance 真實數據
python check_data.py --mock     # 離線／無網絡時用可復現模擬數據
```

## 資產池（yfinance 代碼固定為 4 位數字 + .HK）

| 代碼 | 名稱 | 代碼 | 名稱 |
| --- | --- | --- | --- |
| 1024.HK | 快手-W | 0883.HK | 中國海洋石油 |
| 6823.HK | 香港電訊 | 9868.HK | 小鵬汽車-W |
| 0002.HK | 中電控股 | 3690.HK | 美團-W |
| 0941.HK | 中國移動 | 0005.HK | 匯豐控股 |
| 1299.HK | 友邦保險 | 0700.HK | 騰訊控股 |

## 階段 1 驗收標準

1. `python -m streamlit run app.py` 能啟動，頁面顯示三大 EDA 區塊（歸一化價格走勢、
   年化收益／波動表與柱狀圖、日收益率相關性熱力圖），底部有免責聲明。
2. `python check_data.py` 全部檢查 PASS，並在 `reports/` 產出 4 張 PNG、`prices_clean.csv`、`annual_stats.csv`。
3. 斷網或 `--mock` 時自動使用模擬數據，頁面出現「模擬數據」警告，程式不報錯。
4. 清洗後價格矩陣無缺失值、索引升序且無重複、欄位順序固定。
5. 年化協方差矩陣對稱且半正定（Markowitz 可用）。

## 常見坑

* **港股代碼必須 4 位**：`700.HK`、`0700.hk` 都可能失敗或抓錯市場，統一用 `0700.HK`。
* **yfinance 回傳 MultiIndex 欄位**：多標的下載會得到 `(Price, Ticker)` 的兩層欄位，
  必須抽 `Close` 這一層，直接 `prices["0700.HK"]` 會 KeyError。
* **上市日期不一致**：`9868.HK`（小鵬汽車）2021 年 7 月才上市，若由 2021-01-01 開始，
  前向填充無法補齊開頭缺失，`dropna` 會讓整個面板從 2021-07 才開始。頁面會顯示實際對齊區間。
* **停牌／單日缺漏**：先 `ffill()` 再 `dropna()`，不要反過來，否則會白白丟掉整段歷史。
* **yfinance 限流**：頻繁重複下載會被限流或回空 DataFrame。本專案用 `st.cache_data(ttl=3600)`
  快取，必要時按側邊欄「清除快取並重新下載」。
* **pandas 的 `pct_change` 默認填充**：本專案顯式 `fill_method=None`，避免未來函數式填充
  造成虛假收益率。
* **matplotlib 中文字體**：圖表一律用英文標籤，避免出現「豆腐格」；中文只出現在網頁文字與表格。
* **模擬數據只為可運行性**：`source="mock"` 時所有結果不可作任何真實回報解讀。
