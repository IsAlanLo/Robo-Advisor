"""風險承受能力問卷與三檔風險配置（階段 2）。

問卷共 8 題，每題 1–4 分，總分 8–32 分（2026-11-11 使用者決定：由 5 題擴充到 8 題，
加入銀行問卷嘅收入分配百分比、投資目標、最長投資年期、緊急備用資金四題；
Q2 同 Q9（一年價格波動）實質係同一條問題，保留 Q2、刪 Q9）：
    8  – 16  保守（Conservative）   objective = min_variance，單資產上限 0.20
    17 – 24  平穩（Balanced）       objective = max_sharpe，  單資產上限 0.30
    25 – 32  激進（Aggressive）     objective = max_return，  單資產上限 0.45

題目覆蓋（銀行問卷常見次序：目標 → 年期 → 財務狀況 → 經驗 → 風險意願）：
投資目標、投資期限、最長投資年期、收入分配百分比、緊急備用資金、投資經驗、
可接受最大回撤、短期下跌 15% 的反應。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

MIN_SCORE_PER_QUESTION = 1
MAX_SCORE_PER_QUESTION = 4


@dataclass(frozen=True)
class Question:
    """一道問卷題目。options 為 (選項文字, 分數) 的序列，分數越高代表越能承受風險。"""

    key: str
    text: str
    help: str
    options: Tuple[Tuple[str, int], ...]


QUESTIONS: Tuple[Question, ...] = (
    Question(
        key="objective",
        text="你的投資目標是？",
        help="投資目標直接反映你願意為回報承受幾大風險。",
        options=(
            ("資本保障：旨在保障本金，爭取穩定但較低的回報", 1),
            ("收益：旨在收取定期收益（利息／股息），本金輕微波動可接受", 2),
            ("平衡增長：旨在平衡收益與增長，中等波動可接受", 3),
            ("進取型增長：旨在透過投資以爭取最高總回報，投資可能包括槓桿及複雜／非傳統產品", 4),
        ),
    ),
    Question(
        key="horizon",
        text="你的投資期限大約多長？（短期內是否需要取回本金）",
        help="投資期限越長，越有時間承受短期波動、等待價值回歸。",
        options=(
            ("少於 1 年", 1),
            ("1 – 3 年", 2),
            ("3 – 5 年", 3),
            ("5 年以上", 4),
        ),
    ),
    Question(
        key="max_horizon",
        text="你可接受的最長投資年期是？",
        help="最長可接受年期越長，越有時間承受短期波動、等待價值回歸。",
        options=(
            ("1 年或以下", 1),
            ("3 年或以下", 2),
            ("5 年或以下", 3),
            ("10 年或以下", 4),
        ),
    ),
    Question(
        key="income_share",
        text="你計劃將收入的多少百分比分配作投資及儲蓄用途？",
        help="願意將較高比例收入投放市場，代表承受能力較高。",
        options=(
            ("10% 或以下", 1),
            ("10% 至 20%", 2),
            ("20% 至 30%", 3),
            ("超過 30%", 4),
        ),
    ),
    Question(
        key="emergency_fund",
        text="你已預留多少個月的支出作為緊急備用資金？（不包括投資資產）",
        help="應急儲備越充足，越有能力承受投資波動而唔使被迫賣出。",
        options=(
            ("少於 3 個月", 1),
            ("3 至 <6 個月", 2),
            ("6 至 <12 個月", 3),
            ("12 個月或以上", 4),
        ),
    ),
    Question(
        key="experience",
        text="你的投資經驗如何？",
        help="有實戰經驗的投資者通常對波動與回撤有更真實的心理預期。",
        options=(
            ("完全沒有投資經驗", 1),
            ("少於 2 年，主要買過基金或定期存款", 2),
            ("2 – 5 年，自己選股或買賣 ETF", 3),
            ("5 年以上，熟悉股票、ETF、債券等多種資產", 4),
        ),
    ),
    Question(
        key="drawdown",
        text="組合一年內最多下跌幾多，你先接受到？（可接受的最大回撤）",
        help="最大回撤是評估風險承受能力最直接的指標之一。",
        options=(
            ("最多只能接受 5% 的下跌", 1),
            ("最多能接受 15% 的下跌", 2),
            ("最多能接受 30% 的下跌", 3),
            ("30% 以上的下跌也可以接受", 4),
        ),
    ),
    Question(
        key="reaction",
        text="假設組合在一個月內下跌 15%，你會怎麼做？",
        help="面對虧損的第一反應，往往比自評風險偏好更真實。",
        options=(
            ("立即全部賣出，避免繼續虧損", 1),
            ("賣出一部分，降低風險", 2),
            ("繼續持有，觀察一段時間", 3),
            ("趁低加碼買入", 4),
        ),
    ),
)


@dataclass(frozen=True)
class RiskProfile:
    """一檔風險等級對應的優化設定與說明。"""

    key: str
    name: str
    objective: str
    max_weight: float
    min_score: int
    max_score: int
    headline: str
    strategy: str
    risk_note: str


RISK_PROFILES: Dict[str, RiskProfile] = {
    "conservative": RiskProfile(
        key="conservative",
        name="保守型（Conservative）",
        objective="min_variance",
        max_weight=0.20,
        min_score=8,
        max_score=16,
        headline="優先控制波動與回撤",
        strategy=(
            "目標函數 **min_variance**：在可行範圍內最小化組合年化變異數，令淨值曲線盡量平順。\n\n"
            "單一資產權重上限 **20%**（10 隻股票最多分散到 10 檔），避免任何一隻股票主導整個組合；"
            "預期會偏向香港電訊、中電控股、中國移動等低波動防守型標的。\n\n"
            "適合投資期限較短、對本金損失容忍度低的投資者。代價是長期預期收益通常低於進取型組合。"
        ),
        risk_note="保守不等於保本：最小方差組合仍可能在市場急跌時出現明顯回撤。",
    ),
    "balanced": RiskProfile(
        key="balanced",
        name="平穩型（Balanced）",
        objective="max_sharpe",
        max_weight=0.30,
        min_score=17,
        max_score=24,
        headline="在收益與風險之間取得平衡",
        strategy=(
            "目標函數 **max_sharpe**：最大化風險調整後報酬（以無風險利率 3% 計算超額收益）。\n\n"
            "單一資產權重上限 **30%**，容許適度集中於高 Sharpe 標的，同時保留分散效果。\n\n"
            "適合投資期限 2–5 年、能承受中等波動的投資者。這也是多數 Robo-Advisor 的預設檔位。"
        ),
        risk_note="Sharpe 最大化依賴歷史平均收益估計，估計誤差會直接影響權重。",
    ),
    "aggressive": RiskProfile(
        key="aggressive",
        name="進取型（Aggressive）",
        objective="max_return",
        max_weight=0.45,
        min_score=25,
        max_score=32,
        headline="以追求預期收益為目標，接受較大波動",
        strategy=(
            "目標函數 **max_return**：在權重上限內最大化組合預期年化收益。\n\n"
            "單一資產權重上限 **45%**，允許較高集中度，預期會重倉歷史收益最高的標的。\n\n"
            "適合投資期限 5 年以上、有實戰經驗、能承受 30% 以上回撤的投資者。"
            "注意：最大化歷史收益本質上是在押注「過去的贏家會延續」，並不保證未來回報。"
        ),
        risk_note="進取型組合的行業與個股集中度較高，短期回撤可能顯著大於保守型。",
    ),
}


def total_score(answers: Dict[str, int]) -> int:
    """問卷總分（每題 1–4 分，5 題共 5–20 分）。"""
    return int(sum(answers.get(q.key, 0) for q in QUESTIONS))


def classify(score: int) -> RiskProfile:
    """按總分回傳對應的風險等級。"""
    for profile in RISK_PROFILES.values():
        if profile.min_score <= score <= profile.max_score:
            return profile
    # 分數落在範圍外（理論上不會發生）時就近歸檔
    return RISK_PROFILES["conservative"] if score < RISK_PROFILES["balanced"].min_score else RISK_PROFILES["aggressive"]


def profile_from_key(key: str) -> RiskProfile:
    """由 session_state 記錄的 key 取回風險等級。"""
    return RISK_PROFILES.get(key, RISK_PROFILES["balanced"])


def score_bounds() -> Tuple[int, int]:
    """(最低總分, 最高總分)。"""
    return len(QUESTIONS) * MIN_SCORE_PER_QUESTION, len(QUESTIONS) * MAX_SCORE_PER_QUESTION


def band_table() -> List[Tuple[str, str, str]]:
    """給 UI 顯示的分檔規則表：(等級, 分數區間, 目標函數與上限)。"""
    return [
        (
            profile.name,
            f"{profile.min_score} – {profile.max_score} 分",
            f"{profile.objective}，單資產上限 {profile.max_weight:.0%}",
        )
        for profile in RISK_PROFILES.values()
    ]
