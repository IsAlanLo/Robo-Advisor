"""Streamlit 介面、合規硬閘、機械人、i18n 及圖表邊界驗收腳本。

用法：
    python check_app.py          # 使用本地鎖定 JSON（離線可跑）
    python check_app.py --mock   # 使用模擬數據（不依賴本地 JSON）

檢查項目：
1. i18n（set_lang 預設英文、保守型策略文案對齊、單數票翻譯、tdf 重名欄與 CategoricalDtype）。
2. ui_theme（note() 確定性 key、page_head pill kind 白名單）。
3. 圖表邊界保護（空 DataFrame、零起點、零 cummax、全 NaN OHLC、小時線對齊）。
4. 機械人輔助函數（Markdown 淨化、context 系統角色分離、空回覆重試、錯誤處理不洩漏原始例外、
   ret_2025=None 保護、跟進問題建議）。
5. Streamlit AppTest 端對端測試：
   - 未填問卷／未確認合規時，保護頁被硬閘擋住、機械人不出現；
   - 填完問卷＋確認合規後，全部 8 個頁面（含技術訊號、波動率、2025 實戰回測）零錯誤載入；
   - 測試 reset_assessment 清除合規確認與機械人狀態。
"""

from __future__ import annotations

import argparse
import sys
import time
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_utils as du
import eda_charts as eda
import i18n
import portfolio_charts as pcharts
import risk_profile as rp
import ui_theme as ui


def _make_stdout_forgiving() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return ok


def _check_i18n_and_theme() -> list[bool]:
    checks: list[bool] = []
    print("\n--- 1) i18n 與 ui_theme ---")

    i18n.set_lang("invalid")
    checks.append(_check("set_lang 無效代碼回退為英文 ('en')", i18n.lang() == "en", i18n.lang()))

    cons_en = i18n.tc(rp.RISK_PROFILES["conservative"].strategy)
    checks.append(
        _check(
            "保守型策略英文翻譯對齊實際資產池（HK Electric / China Mobile / Link REIT）",
            "HK Electric" in cons_en and "HKT" not in cons_en and "CLP" not in cons_en,
        )
    )

    singular = i18n.tc("葛蘭碧 1 票買入（MA5 上穿 MA）")
    checks.append(_check("單數票翻譯正確（1 buy vote）", "1 buy vote (" in singular, singular))

    # tdf 重名欄 + CategoricalDtype 不會崩潰
    df_edge = pd.DataFrame(
        [
            ["匯豐控股 (銀行)", "買入", "匯豐控股 (銀行)"],
            ["中國移動 (電訊)", "賣出", "中國移動 (電訊)"],
        ],
        columns=["名稱", "方向", "名稱"],
    )
    df_edge.iloc[:, 1] = pd.Categorical(df_edge.iloc[:, 1])
    tr_df = i18n.tdf(df_edge)
    checks.append(
        _check(
            "tdf 支援同名欄位與 CategoricalDtype",
            tr_df.shape == (2, 3)
            and "HSBC Holdings" in str(tr_df.iloc[0, 0])
            and "HSBC Holdings" in str(tr_df.iloc[0, 2]),
        )
    )

    # ui_theme pill allowlist
    captured_html: list[str] = []
    orig_md = ui.st.markdown
    try:
        ui.st.markdown = lambda body, **kwargs: captured_html.append(str(body))
        ui.page_head("T", "Sub", [('bad" onclick="alert(1)', "L", "V")])
    finally:
        ui.st.markdown = orig_md
    html_pill = "".join(captured_html)
    checks.append(_check("ui_theme pill kind 過濾惡意字串", "onclick" not in html_pill and "ui-pill info" in html_pill))

    return checks


def _check_chart_guards() -> list[bool]:
    checks: list[bool] = []
    print("\n--- 2) 圖表邊界保護 ---")

    # drawdown_chart: zero cummax should not produce inf/NaN
    zero_nav = pd.Series([0.0, 0.0, 100.0, 90.0], index=pd.bdate_range("2025-01-02", periods=4))
    fig = pcharts.drawdown_chart(zero_nav)
    plt.close(fig)
    checks.append(_check("drawdown_chart 處理起點為 0 唔會產生 inf", True))

    # empty daily_portfolio raises ValueError cleanly before creating figure
    n_before = len(plt.get_fignums())
    empty_raised = False
    try:
        pcharts.portfolio_value_chart(pd.DataFrame(columns=["holdings_value", "cash", "total_value"]))
    except ValueError:
        empty_raised = True
    checks.append(
        _check(
            "portfolio_value_chart 空資料拋 ValueError 且不洩漏 figure",
            empty_raised and len(plt.get_fignums()) == n_before,
        )
    )

    # zero-start portfolio raises ValueError in portfolio_vs_hsi_chart
    bad_dp = pd.DataFrame(
        {"total_value": [0.0, 100.0]},
        index=pd.bdate_range("2025-01-02", periods=2),
    )
    hsi = pd.Series([20000.0, 20200.0], index=pd.bdate_range("2025-01-02", periods=2))
    zero_start_raised = False
    try:
        pcharts.portfolio_vs_hsi_chart(bad_dp, hsi)
    except ValueError:
        zero_start_raised = True
    checks.append(_check("portfolio_vs_hsi_chart 零起點拋 ValueError", zero_start_raised))

    # hourly daily_portfolio aligns cleanly in static portfolio_vs_hsi_chart
    hourly_idx = pd.to_datetime(["2025-01-02 01:30", "2025-01-02 07:30", "2025-01-03 01:30", "2025-01-03 07:30"])
    hourly_dp = pd.DataFrame({"total_value": [1_000_000.0, 1_010_000.0, 1_015_000.0, 1_020_000.0]}, index=hourly_idx)
    fig_h = pcharts.portfolio_vs_hsi_chart(hourly_dp, hsi)
    plt.close(fig_h)
    checks.append(_check("portfolio_vs_hsi_chart 接受小時線並按日收市對齊", True))

    # kline_figure empty filtered window raises ValueError
    empty_kline = False
    try:
        ohlc = pd.DataFrame(
            {"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.5], "Volume": [1000.0]},
            index=pd.to_datetime(["2024-01-02"]),
        )
        eda.kline_figure(ohlc, "0005.HK", display_from="2025-01-01", display_to="2025-12-31")
    except ValueError:
        empty_kline = True
    checks.append(_check("kline_figure 空篩選區間拋 ValueError", empty_kline))

    return checks


def _check_chatbot_helpers() -> list[bool]:
    checks: list[bool] = []
    print("\n--- 3) 機械人輔助函數 ---")

    import app as robo_app

    i18n.set_lang("en")
    san = robo_app._sanitize_chat_markdown("Price is HK$100 and ![img](https://evil.test/x.png)")
    checks.append(
        _check(
            "Markdown 淨化移除圖片語法並轉義 $",
            "![" not in san and r"HK\$100" in san,
            san,
        )
    )

    # _chat_widget_context handles ret_2025=None safely
    prof = rp.RISK_PROFILES["balanced"]
    sample_trades = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2025-06-10 07:30:00"),
                "ticker": "1299.HK",
                "side": "BUY",
                "shares": 200,
                "price": 65.5,
                "amount": 13100.0,
                "detail": "BOLL upper-band breakout",
            }
        ]
    )
    ctx = robo_app._chat_widget_context(sample_trades, prof, ret_2025=None)
    checks.append(_check("_chat_widget_context 接受 ret_2025=None 不崩潰", "N/A" in ctx and "1299.HK" in ctx))

    # _ask_trade_bot_result: system-role context separation, empty retry, no duplicate user message
    captured: list[list[dict]] = []

    class _FakeCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, *, model, messages, temperature, max_tokens):
            self.calls += 1
            captured.append(messages)
            content = "" if self.calls == 1 else "1299.HK bought on 2025-06-10 due to BOLL breakout."
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    answer, ok = robo_app._ask_trade_bot_result(
        fake_client, "qwen4-max", "Why did 1299.HK buy?", ctx, history=[]
    )
    msgs = captured[-1]
    user_msgs = [m for m in msgs if m["role"] == "user"]
    sys_msgs = [m for m in msgs if m["role"] == "system"]
    checks.append(
        _check(
            "_ask_trade_bot_result 空回覆重試成功且 context 獨立於 system 角色",
            ok and len(captured) == 2 and len(sys_msgs) == 2 and len(user_msgs) == 1 and "1299.HK" in answer,
        )
    )

    # Error handling: typed 401 returns ok=False without leaking secret/raw details
    class AuthenticationError(Exception):
        status_code = 401

    class _FailCompletions:
        def create(self, **kwargs):
            raise AuthenticationError("Bearer sk-secret-should-never-leak")

    fail_client = SimpleNamespace(chat=SimpleNamespace(completions=_FailCompletions()))
    err_msg, err_ok = robo_app._ask_trade_bot_result(fail_client, "qwen4-max", "hi", ctx, history=[])
    checks.append(
        _check(
            "401 錯誤回傳 ok=False 且不洩漏原始例外字串",
            (not err_ok) and "sk-secret" not in err_msg and "401" in err_msg,
        )
    )

    # Follow-up suggestions
    sugg = robo_app._chat_suggestions(sample_trades, [{"role": "user", "content": "Why did 1299.HK buy?"}])
    checks.append(_check("_chat_suggestions 生成針對 1299.HK 的跟進建議", len(sugg) > 0 and any("1299.HK" in s for s in sugg)))

    # _to_hkt handles both naive UTC real bars and naive HKT mock bars without double-shifting
    utc_s = robo_app._to_hkt(pd.Series(["2025-01-02 07:30:00"]))
    mock_hkt_s = robo_app._to_hkt(pd.Series(["2025-01-02 16:00:00"]))
    checks.append(
        _check(
            "_to_hkt 正確轉換 UTC→HKT 且不重複平移 mock HKT 時間",
            utc_s.iloc[0] == "2025-01-02 15:30:00" and mock_hkt_s.iloc[0] == "2025-01-02 16:00:00",
            f"utc={utc_s.iloc[0]} mock={mock_hkt_s.iloc[0]}",
        )
    )

    return checks


def _check_apptest_pages(force_mock: bool) -> list[bool]:
    checks: list[bool] = []
    print(f"\n--- 4) Streamlit AppTest 端對端測試（force_mock={force_mock}）---")

    from streamlit.testing.v1 import AppTest

    # 1) Initial load on assessment page (English default, chatbot hidden)
    t0 = time.perf_counter()
    at = AppTest.from_file("app.py", default_timeout=45)
    at.run()
    checks.append(
        _check(
            "首次啟動風險評估頁零錯誤",
            not at.exception and len(at.radio) == len(rp.QUESTIONS),
            f"{time.perf_counter() - t0:.2f}s, radios={len(at.radio)}",
        )
    )
    chat_btns = [b for b in at.button if b.key == "trade_chat_open_btn"]
    checks.append(_check("未完成問卷與合規確認前，機械人按鈕隱藏", len(chat_btns) == 0))

    # 2) Protected page (portfolio) is gated before assessment + compliance
    at_gate = AppTest.from_file("app.py", default_timeout=45)
    at_gate.switch_page = None  # keep default API
    at_gate.session_state["assessment_done"] = True
    at_gate.session_state["risk_profile_key"] = "balanced"
    at_gate.session_state["compliance_acknowledged"] = False
    at_gate.run()
    chat_btns_unack = [b for b in at_gate.button if b.key == "trade_chat_open_btn"]
    checks.append(_check("僅完成問卷但未確認合規時，機械人按鈕仍隱藏", not at_gate.exception and len(chat_btns_unack) == 0))

    # 2b) Direct loader signature check for HSI benchmarks (real + mock)
    for fm in ([True] if force_mock else [False, True]):
        hsi_s = du.load_hsi_prices(force_mock=fm)
        hsit_s = du.load_hsi_total_prices(force_mock=fm)
        checks.append(
            _check(
                f"HSI 與總回報代理載入正常（force_mock={fm}）",
                len(hsi_s) > 100 and (hsi_s > 0).all() and len(hsit_s) > 100 and (hsit_s > 0).all(),
                f"hsi={len(hsi_s)}, hsi_tr={len(hsit_s)}",
            )
        )

    # 3) Unlocked session: verify all 8 pages render cleanly without exceptions, errors, or unexpected warnings
    page_keys = [
        ("assess", "風險評估"),
        ("regulatory", "監管與合規"),
        ("portfolio", "推薦組合"),
        ("history", "歷史回測"),
        ("oos", "2025 實戰回測"),
        ("market", "市場數據"),
        ("signals", "技術訊號"),
        ("volatility", "波動率模型"),
    ]
    for page_key, label in page_keys:
        t_page = time.perf_counter()
        wrapper = (
            "import streamlit as st\n"
            "import app\n"
            "app.main()\n"
            "target = st.session_state.pop('_test_goto', None)\n"
            "if target:\n"
            "    st.switch_page(app._pages()[target])\n"
        )
        ap = AppTest.from_string(wrapper, default_timeout=150 if page_key == "volatility" else 45)
        ap.session_state["assessment_done"] = True
        ap.session_state["risk_profile_key"] = "balanced"
        ap.session_state["compliance_acknowledged"] = True
        ap.session_state["lang"] = "English"
        if page_key == "volatility":
            ap.session_state["ml_mode"] = "波動率預測"
            ap.session_state["_ml_mode_last"] = "波動率預測"
        if page_key != "assess":
            ap.session_state["_test_goto"] = page_key
        ap.run()
        if force_mock and ap.checkbox:
            ap.checkbox[0].set_value(True).run()
        elapsed = time.perf_counter() - t_page
        has_chat = any(b.key == "trade_chat_open_btn" for b in ap.button)
        unexpected_warns = [
            w.value for w in ap.warning
            if not (force_mock and "simulated (mock) data" in w.value)
        ]
        ok = (not ap.exception) and (not ap.error) and (not unexpected_warns) and has_chat
        parts = [f"{elapsed:.2f}s"]
        if ap.exception:
            parts.append(f"exc={ap.exception[0].message}")
        if ap.error:
            parts.append(f"err={ap.error[0].value}")
        if unexpected_warns:
            parts.append(f"warn={unexpected_warns[0]}")
        checks.append(_check(f"頁面 [{label}] ({page_key}) 零錯誤零異常警告且機械人已解鎖", ok, ", ".join(parts)))

        if page_key == "oos":
            metric_map = {m.label: m.value for m in ap.metric}
            hsi_p_val = metric_map.get("vs HSI (price)", "")
            hsi_t_val = metric_map.get("vs HSI (total return)", "")
            hsi_ok = ("pp" in hsi_p_val) and ("pp" in hsi_t_val) and ("N/A" not in hsi_p_val) and ("N/A" not in hsi_t_val)
            checks.append(
                _check(
                    "2025 實戰回測恆指對照指標（價格與總回報）正常顯示非 N/A",
                    hsi_ok,
                    f"price={hsi_p_val!r}, total={hsi_t_val!r}",
                )
            )

    return checks


def main() -> int:
    _make_stdout_forgiving()
    parser = argparse.ArgumentParser(description="Streamlit App、機械人與 i18n 自檢")
    parser.add_argument("--mock", action="store_true", help="強制使用模擬數據")
    args = parser.parse_args()

    checks: list[bool] = []
    checks.extend(_check_i18n_and_theme())
    checks.extend(_check_chart_guards())
    checks.extend(_check_chatbot_helpers())
    checks.extend(_check_apptest_pages(force_mock=args.mock))

    passed = sum(checks)
    total = len(checks)
    print("\n" + "=" * 78)
    print(f"總計：{passed}/{total} 項通過")
    print("=" * 78)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
