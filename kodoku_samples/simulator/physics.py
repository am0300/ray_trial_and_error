"""陣営単位の状態更新。両軍の攻撃を同時に解決する。"""

import numpy as np

from kodoku.schemas import Unit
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
        self.units = [
            SimpleBattlefieldUnit(
                stats.model_copy(update={"name": f"{stats.name}{i}"}),
                pos,
                (0, 0),
                state=self.state,
                index=i,
            )
            for i, pos in enumerate(positions)
        ]

    def advance(self, damage: Matrix, pressure: Matrix) -> int:
        """被弾後の生存者だけ移動し、新たな撃破数を返す。"""
        s = self.state
        before = np.count_nonzero(s.hp)
        np.maximum(s.hp - damage, 0, out=s.hp)
        live = s.hp > 0
        displacement = (self.stats.speed * s.accel) * (1 - pressure[:, None])
        np.add(s.pos, displacement, where=live[:, None], out=s.pos)
        np.clip(s.pos, 0, self.upper, out=s.pos)
        return int(before - np.count_nonzero(live))


def effects(distance: Matrix, source: Team) -> Effects:
    """行ごとに合計ダメージと移動への影響を求める。"""
    stats = source.stats
    strength = np.sqrt(np.maximum(1 - 3 * distance / (4 * stats.range), 0)) * (
        source.state.hp / stats.max_hp
    )
    return (strength * stats.power).sum(axis=1), strength.sum(axis=1)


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
