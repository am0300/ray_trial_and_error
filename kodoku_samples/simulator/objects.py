"""ユニットの固定属性と戦闘中に変化する状態。"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kodoku.schemas import Unit


class SimpleBattlefieldUnit:
    """1体の位置、行動、残存HPを保持する。"""

    __slots__ = ("unit", "pos", "accel", "hp")

    def __init__(self, unit: Unit, pos: ArrayLike, accel: ArrayLike) -> None:
        """座標は物理計算の精度を維持し、行動はRLlibのfloat32に合わせる。"""
        self.unit = unit
        self.hp = unit.max_hp
        self.pos = np.asarray(pos, dtype=np.float64)
        self.accel = np.asarray(accel, dtype=np.float32)

    def step(
        self, zoc: float, pos_min: NDArray[np.float32], pos_max: NDArray[np.float32]
    ) -> None:
        """敵の影響度で移動量を調整し、戦場の境界内に収める。"""
        if self.hp > 0:
            self.pos += self.speed * self.accel * (1 - zoc)
            np.clip(self.pos, pos_min, pos_max, out=self.pos)

    def do_damage(self, damage: float) -> None:
        """ダメージを反映する。撃破後のHPは0に保つ。"""
        self.hp = max(0.0, self.hp - damage)

    @property
    def name(self) -> str:
        """エージェントID。"""
        return self.unit.name

    @property
    def max_hp(self) -> float:
        """初期HP。"""
        return self.unit.max_hp

    @property
    def power(self) -> float:
        """攻撃力。"""
        return self.unit.power

    @property
    def range(self) -> float:
        """射程。"""
        return self.unit.range

    @property
    def speed(self) -> float:
        """移動速度。"""
        return self.unit.speed
