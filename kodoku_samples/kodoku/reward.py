"""戦闘イベントから共有報酬を計算する。"""

from collections.abc import Mapping


def attack_reward(events: Mapping[str, float]) -> float:
    """攻撃側から見た報酬を返す。防御側には符号を反転して与える。"""
    return float(
        0.1 * (events["DEF_KILLED"] - events["ATK_KILLED"])
        + events["ATK_APPROACH"]
        - 0.5 * events["TIME_ELAPSE"]
        + events.get("ATK_BREACH", 0)
        - events.get("ATK_EXTINCT", 0)
    )
