"""陣営単位で保持する連続配列と、描画やテストで使う個別の参照。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kodoku.schemas import Unit

type Matrix = NDArray[np.float64]


@dataclass(slots=True)
class State:
    """位置、HP、行動の行番号はエピソード中に変化しない。"""

    pos: Matrix
    hp: Matrix
    accel: NDArray[np.float32]

    @classmethod
    def create(cls, positions: Matrix, max_hp: float) -> "State":
        """指定された配置で全員を全快、静止状態にする。"""
        return cls(
            positions,
            np.full(len(positions), max_hp, dtype=np.float64),
            np.zeros(positions.shape, dtype=np.float32),
        )


class SimpleBattlefieldUnit:
    """配列と二重に状態を持たず、ユニット単位の読み書きを提供する。"""

    __slots__ = ("unit", "_state", "_index")

    def __init__(
        self,
        unit: Unit,
        pos: ArrayLike,
        accel: ArrayLike,
        *,
        state: State | None = None,
        index: int = 0,
    ) -> None:
        """単独で生成した場合も1体分の配列を使う。"""
        self.unit = unit
        self._state = (
            state
            if state is not None
            else State.create(np.array([pos], dtype=np.float64), unit.max_hp)
        )
        self._index = index
        self.accel = accel

    @property
    def pos(self) -> Matrix:
        """戦場内の座標。"""
        return self._state.pos[self._index]

    @pos.setter
    def pos(self, value: ArrayLike) -> None:
        self._state.pos[self._index] = value

    @property
    def hp(self) -> float:
        """残存HP。"""
        return float(self._state.hp[self._index])

    @hp.setter
    def hp(self, value: float) -> None:
        self._state.hp[self._index] = value

    @property
    def accel(self) -> NDArray[np.float32]:
        """移動指令。"""
        return self._state.accel[self._index]

    @accel.setter
    def accel(self, value: ArrayLike) -> None:
        self._state.accel[self._index] = value

    def step(
        self, zoc: float, pos_min: NDArray[np.float32], pos_max: NDArray[np.float32]
    ) -> None:
        """単体操作用。戦場全体の更新はTeam.advanceが一括処理する。"""
        if self.hp > 0:
            self.pos = np.clip(
                self.pos + self.speed * self.accel * (1 - np.float64(zoc)),
                pos_min,
                pos_max,
            )

    def do_damage(self, damage: float) -> None:
        """HPが負にならないようにダメージを適用する。"""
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
