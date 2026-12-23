"""正規化と視点別の観測生成。"""

import numpy as np
from numpy.typing import NDArray

from simulator.engine import SimpleBattlefieldSimulator

type Observations = dict[str, NDArray[np.float32]]


class ObservationBuilder:
    """味方は自分から循環順、敵は初期順に並べる。撃破済みの列も残す。"""

    def __init__(self, attackers: int, defenders: int) -> None:
        """エピソードを通して変わらない行の参照順を作る。"""
        count = attackers + defenders
        indices = np.arange(count)
        self.order = np.empty((count, count), dtype=np.intp)
        for start, stop in ((0, attackers), (attackers, count)):
            allies = indices[start:stop]
            enemies = indices[stop:] if start == 0 else indices[:start]
            for offset, row in enumerate(allies):
                self.order[row, : len(allies)] = np.roll(allies, -offset)
                self.order[row, len(allies) :] = enemies

    def build(self, sim: SimpleBattlefieldSimulator, agents: list[str]) -> Observations:
        """行動対象ごとに長さ3Nのfloat32観測を返す。過去の観測は上書きしない。"""
        if not agents:
            return {}
        units = sim.atk_units + sim.def_units
        state = np.array(
            [
                (u.pos[0] / sim.depth, u.pos[1] / sim.width, u.hp / u.max_hp)
                for u in units
            ],
            dtype=np.float32,
        )
        order = self.order
        if len(agents) != len(units):
            active = set(agents)
            order = order[[u.name in active for u in units]]
        rows = np.take(state, order, axis=0).reshape(len(agents), -1)
        return dict(zip(agents, rows, strict=True))
