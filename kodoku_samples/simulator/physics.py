"""両陣営の距離と戦闘による影響の計算。"""

import numpy as np
from numpy.typing import NDArray

from simulator.objects import SimpleBattlefieldUnit

type Matrix = NDArray[np.float64]


def distances(attackers: Matrix, defenders: Matrix) -> Matrix:
    """座標 (N, 2) と (M, 2) から、防御側を行とする距離行列 (M, N) を返す。"""
    return np.linalg.norm(attackers[None, :, :] - defenders[:, None, :], axis=2)


def influence(distance: Matrix, ranges: Matrix, health: Matrix) -> Matrix:
    """各列の攻撃元の射程と残存HP比から、行ごとの影響度を計算する。"""
    return np.sqrt(np.maximum(1 - 3 * distance / (4 * ranges), 0)) * health


class Team:
    """各ステップで変化しない戦力と移動範囲を保持する。"""

    def __init__(
        self, units: list[SimpleBattlefieldUnit], depth: float, width: float
    ) -> None:
        """固定属性を戦闘開始時に一度だけ配列化する。"""
        self.units = units
        self.power = np.array([u.power for u in units])
        self.ranges = np.array([u.range for u in units])
        self.lower = np.zeros(2, dtype=np.float32)
        self.upper = np.array([depth, width], dtype=np.float32)

    def positions(self) -> Matrix:
        """全ユニットの座標を初期配置順で返す。"""
        return np.array([u.pos for u in self.units])

    def health(self) -> Matrix:
        """各ユニットの残存HP比を返す。"""
        return np.array([u.hp / u.max_hp for u in self.units])

    def advance(self, incoming: Matrix, enemy_power: Matrix) -> int:
        """被弾を先に処理して生存者だけを移動し、新たな撃破数を返す。"""
        damage = np.sum(incoming * enemy_power, axis=1)
        pressure = np.sum(incoming, axis=1)
        killed = 0
        for unit, hit, zoc in zip(self.units, damage, pressure, strict=True):
            if unit.hp <= 0:
                continue
            unit.do_damage(hit)
            if unit.hp <= 0:
                killed += 1
            else:
                unit.step(zoc, self.lower, self.upper)
        return killed
