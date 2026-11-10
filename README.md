# 港股 Robo-Advisor & Portfolio Optimisation Dashboard（課程原型）

AI & Machine Learning in FinTech 課程專案原型。固定資產池為 10 隻港股，流程為
「風險問卷 → 風險等級 → Markowitz 推薦組合（可選 ML 增強）→ 模擬持倉與交易明細」。

> 課程原型，**不構成投資建議**。

## 目前進度

| 階段 | 內容 | 狀態 |
| --- | --- | --- |
| 1 | 數據下載／清洗／統計 + EDA | ✅ 完成 |
| 2 | 風險問卷、Markowitz 優化、有效前沿、推薦組合頁 | ✅ 完成 |
| 3 | ML（RandomForest）預測收益增強 Markowitz | ✅ 完成 |
| 4 | 投資記錄：滾動再平衡模擬持倉、交易明細、每日市值 | ✅ 完成 |

## 文件結構

```
gp/
├── app.py                  # Streamlit 入口：問卷 → 推薦組合 → 投資記錄 + EDA
├── data_utils.py           # 資產池、yfinance 下載、清洗、年化統計、模擬數據 fallback
├── eda_charts.py           # EDA 圖表（歸一化走勢、收益/波動、相關性熱力圖、分佈）
├── risk_profile.py         # 5 題風險問卷、評分、保守/平穩/激進三檔配置
├── portfolio_optimizer.py  # 組合績效、SLSQP 三目標優化、有效前沿、累計曲線
├── portfolio_charts.py     # 權重餅圖、有效前沿、累計曲線、回撤、ML 對比、持倉圖
├── ml_enhance.py           # 特徵工程、RandomForest 訓練/預測、fallback、對比表
├── backtest_utils.py       # 滾動再平衡回測：每日持倉、交易明細、成本與換手
├── check_data.py           # 階段 1 驗收腳本
├── check_portfolio.py      # 階段 2 驗收腳本
├── check_ml.py             # 階段 3 驗收腳本
├── check_backtest.py       # 投資記錄模組驗收腳本（48 項）
├── requirements.txt
└── README.md
```

## 安裝與運行

```powershell
cd "C:\Users\alan8\Documents\hsu\fin tech\gp"
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

瀏覽器會打開 http://localhost:8501 。

驗收腳本（不開 UI，全部應 exit 0）：

```powershell
python check_data.py            # 階段 1：數據與 EDA
python check_portfolio.py       # 階段 2：問卷分檔 + Markowitz 優化（45 項）
python check_ml.py              # 階段 3：ML 特徵、切分、RMSE、fallback（40 項）
python check_backtest.py        # 投資記錄：持倉、交易、成本、無未來函數（48 項）
python check_backtest.py --mock # 離線／可復現模擬數據
```

## 資產池（yfinance 代碼固定為 4 位數字 + .HK）

| 代碼 | 名稱 | 代碼 | 名稱 |
| --- | --- | --- | --- |
| 1024.HK | 快手-W | 0883.HK | 中國海洋石油 |
| 6823.HK | 香港電訊 | 9868.HK | 小鵬汽車-W |
| 0002.HK | 中電控股 | 3690.HK | 美團-W |
| 0941.HK | 中國移動 | 0005.HK | 匯豐控股 |
| 1299.HK | 友邦保險 | 0700.HK | 騰訊控股 |

## 風險問卷與三檔配置

| 等級 | 總分 | 目標函數 | 單資產上限 |
| --- | --- | --- | --- |
| 保守型 Conservative | 5 – 9 | `min_variance` | 20% |
| 平穩型 Balanced | 10 – 14 | `max_sharpe` | 30% |
| 進取型 Aggressive | 15 – 20 | `max_return` | 45% |

問卷 5 題（每題 1–4 分）：投資期限、可接受最大回撤、投資經驗、流動性需求、
短期下跌 15% 的反應。約束一律為 `sum(w) = 1`、`w >= 0`（不做空）、`w <= 上限`；
無風險利率 3%；求解器 `scipy.optimize.minimize(method="SLSQP")`。

## ML 增強（階段 3）

| 項目 | 設定 |
| --- | --- |
| 特徵 | lag returns 1/2/3/5/10/20、MA5/MA20 比率、20 日滾動波動、RSI14 |
| target | 未來 5 日收益 `shift(-5)` |
| 模型 | `RandomForestRegressor(n_estimators=120, max_depth=3, random_state=42)` |
| 切分 | 按時間 80% / 20%，**不 shuffle**，測試集嚴格在訓練集之後 |
| 年化 | `pred_5d × 250/5 = ×50` |
| fallback | 樣本不足（可用樣本 < 150）或訓練失敗 → 回退到歷史年化平均收益並標註 |

## 投資記錄（階段 4）

| 項目 | 設定 |
| --- | --- |
| 初始資金 | 1,000,000 HKD（側邊欄可調） |
| 再平衡頻率 | 每月（預設）／每季，皆為該週期最後一個交易日 |
| 再平衡權重 | 只用 `prices.loc[:t]` 估計 μ 與 Σ，再套用該風險等級的目標函數與上限 |
| 成交假設 | 當日 Close、整股、無滑價、單一費率（預設 0.1%，買賣各收一次） |
| 暖機期 | 前 60 個交易日（`min_history`）為 100% 現金，累積足夠歷史後才建倉 |
| 產出 | `daily_portfolio`（寬表）、`trade_records`、`daily_holdings`（長表）、`rebalance_log` |

`daily_portfolio` 欄位：`cash`、`holdings_value`、`total_value`、各資產持倉市值、
各資產權重（`{ticker}_weight`）。

`trade_records` 欄位：`date`、`ticker`、`name`、`side`（BUY/SELL）、`price`、`shares`、
`amount`、`fee`、`reason`（REBALANCE）。

## 投資記錄驗收標準

1. 提交問卷後，側邊欄出現「📋 投資記錄設定」（再平衡頻率、交易成本、初始資金）。
2. 「📋 投資記錄」Tab 顯示最新持倉表（Ticker／Name／Shares／Price／Market Value／Weight）。
3. 顯示每日組合市值曲線（持倉市值 + 現金堆疊 + 總市值線）與資產配置堆疊面積圖。
4. 交易記錄表可按日期、資產、買賣方向篩選，含股數、成交金額、手續費。
5. 顯示累計交易成本、換手率、交易次數、再平衡次數。
6. 三個下載按鈕：`trade_records.csv`、`daily_portfolio.csv`、`daily_holdings.csv`。
7. `python check_backtest.py` 全部 PASS（48 項）：含現金守恒、手續費 = 成交額 × 費率、
   `total_value = cash + holdings_value` 逐日成立、以及「截斷數據重跑時先前交易完全一致」
   的無未來函數驗證。

## 常見坑

### 數據層（階段 1）

* **港股代碼必須 4 位**：`700.HK`、`0700.hk` 都可能失敗，統一 `0700.HK`。
* **yfinance 回傳 MultiIndex 欄位**：多標的下載得到 `(Price, Ticker)` 兩層欄位，
  必須抽 `Close` 層；直接 `prices["0700.HK"]` 會 KeyError。
* **上市日期不一致**：`9868.HK`（小鵬汽車）2021 年 7 月才上市，由 2021-01-01 起算時
  前向填充補不到開頭，`dropna` 後面板從 2021-07 開始；頁面會顯示實際對齊區間。
* **`ffill()` 與 `dropna()` 順序**：先填充再刪除，否則停牌一日就丟掉整段歷史。

### 優化層（階段 2）

* **上限不可行**：`max_weight × 資產數 < 1` 時約束無解，程式會自動放寬上限到 `1/n` 並警告。
* **SLSQP 解會輕微越界**：求解後必須再做一次投影（`cap_and_normalise`）。
* **`max_sharpe` 要取負號**：目標函數回傳 `-(ret - rf) / vol`，波動加 `1e-16` 防除零。
* **隨機散點要滿足約束**：Dirichlet 樣本要先過濾上限；只用稠密抽樣會漏掉最優解。
* **圖表中文會變豆腐格**：matplotlib 沒有中文字體，圖內標籤一律英文。

### ML 層（階段 3）

* **`shift` 方向是最容易出錯的未來函數**：特徵一律 `shift(正數)`，target 才用 `shift(-horizon)`。
* **不要 `train_test_split(shuffle=True)`**：時間序列必須按時間切分。
* **`dropna` 會吃掉最後 5 行**：訓練要 `dropna(subset=FEATURES + ["target"])`，
  但預測最新值只能用特徵行，不能連 target 的 NaN 一起 drop。
* **R² 常常是負的**：代表模型不如猜平均值，報告應誠實呈現。
* **ML 只替換 μ，不替換 Σ**：否則無法歸因差異來源。

### 投資記錄（階段 4）

* **再平衡日的權重只能用 t 及之前的數據**：`prices.iloc[: position + 1]`，不能用全樣本
  μ 與 Σ，否則整條淨值曲線都會失真。`check_backtest.py` 用「截斷數據重跑、
  先前交易必須完全相同」來驗證。
* **收盤價成交是樂觀假設**：真實交易會有滑價與買賣差價，且 t 日收盤價同時用於
  估計 μ/Σ 與成交，實務上會有極輕微的前視。報告要寫清楚。
* **整股交易令權重偏離目標**：用 `floor` 取整後必然剩現金，權重只會低於目標（不會超）。
* **手續費會令總資產下降**：若直接以「交易前總值」為投資基數，手續費會使實際權重
  微微超出上限（實測 0.03%）；本專案改成「先用試算手續費，再以總值 − 手續費下單」
  （兩階段），並在驗收容忍 0.1 個百分點的模擬誤差。
* **暖機期不要當成虧損**：前 60 個交易日 100% 現金，淨值曲線是平的，UI 已標明。
* **賣出必須先於買入**：先騰出現金再買，否則買入會因現金不足而買不到目標股數；
  本專案固定先賣後買。
* **換手率定義要寫清楚**：本專案用「買賣成交金額合計 ÷ 2 ÷ 平均組合市值」（單邊累計）。
* **SLSQP 偶爾回報未收斂**（`Positive directional derivative for linesearch`）：
  權重仍經可行性投影，結果可用；UI 會顯示次數，報告可作為「數值穩定性」的討論點。

## 免責聲明

本專案為課程原型，僅用於技術示範與學術討論，不構成任何投資建議、投資要約或買賣推薦。
歷史數據、樣本內回測、模擬持倉與機器學習預測均不代表未來表現。
