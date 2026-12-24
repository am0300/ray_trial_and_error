"""正規化と視点別の観測生成。"""

import numpy as np
from numpy.typing import NDArray

from simulator.engine import SimpleBattlefieldSimulator
from simulator.physics import Team

type Observations = dict[str, NDArray[np.float32]]


def _normalized(team: Team, depth: float, width: float) -> NDArray[np.float32]:
    state = team.state
    rows = np.empty((len(state.hp), 3), dtype=np.float32)
    rows[:, 0] = state.pos[:, 0] / depth
    rows[:, 1] = state.pos[:, 1] / width
    rows[:, 2] = state.hp / team.stats.max_hp
    return rows


def build_observations(
    sim: SimpleBattlefieldSimulator, agents: list[str]
) -> Observations:
    """自分を先頭に味方を循環させ、敵を初期順に続ける。撃破済みの列も残す。"""
    if not agents:
        return {}
    atk = _normalized(sim.attackers, sim.depth, sim.width)
    defense = _normalized(sim.defenders, sim.depth, sim.width)
    rows = np.empty((len(agents), 3 * (len(atk) + len(defense))), dtype=np.float32)
    offset = 0
    for team, allies, enemies in (
        (sim.attackers, atk, defense),
        (sim.defenders, defense, atk),
    ):
        # 味方の列を2周分用意し、各生存者の開始位置から1周分だけコピーする。
        doubled = np.concatenate((allies, allies)).ravel()
        start = offset
        for index in np.flatnonzero(team.state.hp > 0).tolist():
            rows[offset, : allies.size] = doubled[3 * index : 3 * index + allies.size]
            offset += 1
        rows[start:offset, allies.size :] = enemies.ravel()
    return dict(zip(agents, rows, strict=True))
