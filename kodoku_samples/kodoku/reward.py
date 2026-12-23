"""戦闘イベントから報酬と勝敗を計算する。"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum


def attack_reward(events: Mapping[str, float]) -> float:
    """攻撃側から見た報酬を返す。防御側には符号を反転して与える。"""
    return float(
        0.1 * (events["DEF_KILLED"] - events["ATK_KILLED"])
        + events["ATK_APPROACH"]
        - 0.5 * events["TIME_ELAPSE"]
        + events.get("ATK_BREACH", 0)
        - events.get("ATK_EXTINCT", 0)
    )


def symmetric_reward(events: Mapping[str, float]) -> float:
    """撃破数の差と勝敗を評価する。陣営を入れ替えると符号だけが反転する。"""
    return float(
        0.1 * (events["DEF_KILLED"] - events["ATK_KILLED"])
        + events.get("DEF_EXTINCT", 0)
        - events.get("ATK_EXTINCT", 0)
    )


class MatchOutcome(StrEnum):
    """攻撃側から見た試合結果。"""

    ATTACKER_WIN = "attacker_win"
    DEFENDER_WIN = "defender_win"
    DRAW = "draw"


@dataclass(frozen=True, slots=True)
class Finish:
    """終了時のイベントを試合ごとに一度だけ記録する。"""

    outcome: MatchOutcome
    length: int
    breach: bool
    timeout: bool
    atk_extinct: bool
    def_extinct: bool


def finish(
    events: Mapping[str, float], *, defense_line: bool, length: int
) -> Finish | None:
    """同時成立は引き分け。時間切れよりも突破・損耗条件を優先する。"""
    breach = defense_line and bool(events.get("ATK_BREACH"))
    atk = bool(events.get("ATK_EXTINCT"))
    defense = bool(events.get("DEF_EXTINCT"))
    win = breach if defense_line else defense
    timeout = not (win or atk) and bool(events.get("TIMELIMIT"))
    if timeout:
        outcome = MatchOutcome.DEFENDER_WIN if defense_line else MatchOutcome.DRAW
    elif win and atk:
        outcome = MatchOutcome.DRAW
    elif win:
        outcome = MatchOutcome.ATTACKER_WIN
    elif atk:
        outcome = MatchOutcome.DEFENDER_WIN
    else:
        return None
    return Finish(outcome, length, breach, timeout, atk, defense)
