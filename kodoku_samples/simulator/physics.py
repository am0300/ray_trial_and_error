"""陣営単位の状態更新。両軍の攻撃を同時に解決する。"""

from functools import cached_property

import numpy as np

from kodoku.config import Unit
from simulator.objects import Matrix, SimpleBattlefieldUnit, State

type Effects = tuple[Matrix, Matrix]


class Team:
    """同じ諸元のユニットを一括で更新する。"""

    def __init__(
        self, stats: Unit, positions: Matrix, depth: float, width: float
    ) -> None:
        """名前の接頭辞と行番号からユニットIDを決める。"""
        self.stats = stats
        self.state = State.create(positions, stats.max_hp)
        self.upper = np.array([depth, width], dtype=np.float32)

    @cached_property
    def units(self) -> list[SimpleBattlefieldUnit]:
        """描画や個別操作が必要になったときだけ、既存の状態への参照を作る。"""
        return [
            SimpleBattlefieldUnit(
                self.stats.model_copy(update={"name": f"{self.stats.name}{i}"}),
                pos,
                self.state.accel[i],
                state=self.state,
                index=i,
            )
            for i, pos in enumerate(self.state.pos)
        ]

    def advance(self, damage: Matrix, pressure: Matrix) -> int:
        """被弾後の生存者だけ移動し、新たな撃破数を返す。"""
        s = self.state
        before = np.count_nonzero(s.hp)
        s.hp -= damage
        np.maximum(s.hp, 0, out=s.hp)
        live = s.hp > 0
        displacement = (self.stats.speed * s.accel) * (1 - pressure[:, None])
        np.add(s.pos, displacement, where=live[:, None], out=s.pos)
        np.clip(s.pos, 0, self.upper, out=s.pos)
        return int(before - np.count_nonzero(live))


def effects(distance: Matrix, source: Team) -> Effects:
    """行ごとに合計ダメージと移動への影響を求める。"""
    stats = source.stats
    # 距離はもう一方の陣営も使う。作業配列だけを上書きする。
    strength = 3 * distance
    strength /= 4 * stats.range
    np.subtract(1, strength, out=strength)
    np.maximum(strength, 0, out=strength)
    np.sqrt(strength, out=strength)
    strength *= source.state.hp / stats.max_hp
    pressure = strength.sum(axis=1)
    strength *= stats.power
    return strength.sum(axis=1), pressure


def combat(attackers: Team, defenders: Team) -> tuple[Effects, Effects]:
    """防御側を行、攻撃側を列として両軍の被害を計算する。"""
    a, d = attackers.state.pos, defenders.state.pos
    dx = a[None, :, 0] - d[:, None, 0]
    dy = a[None, :, 1] - d[:, None, 1]
    np.square(dx, out=dx)
    np.square(dy, out=dy)
    dx += dy
    distance = np.sqrt(dx, out=dx)
    return effects(distance.T, defenders), effects(distance, attackers)
