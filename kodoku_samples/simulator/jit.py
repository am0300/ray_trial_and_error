"""距離行列を保持せず、1組ずつ両軍への影響を積算する。"""

import math

import numpy as np
from numba import njit

from simulator.objects import Matrix
from simulator.physics import Effects, Team


@njit(cache=True)
def _pairs(
    a: Matrix,
    d: Matrix,
    ah: Matrix,
    dh: Matrix,
    ar: float,
    dr: float,
    ap: float,
    dp: float,
) -> tuple[Effects, Effects]:
    hits_a, pressure_a = np.zeros(len(a)), np.zeros(len(a))
    hits_d, pressure_d = np.zeros(len(d)), np.zeros(len(d))
    for i in range(len(a)):
        for j in range(len(d)):
            dx = a[i, 0] - d[j, 0]
            dy = a[i, 1] - d[j, 1]
            dist = math.sqrt(dx * dx + dy * dy)
            attack = math.sqrt(max(1 - 3 * dist / (4 * ar), 0.0)) * ah[i]
            defense = math.sqrt(max(1 - 3 * dist / (4 * dr), 0.0)) * dh[j]
            hits_a[i] += defense * dp
            pressure_a[i] += defense
            hits_d[j] += attack * ap
            pressure_d[j] += attack
    return (hits_a, pressure_a), (hits_d, pressure_d)


def combat(attackers: Team, defenders: Team) -> tuple[Effects, Effects]:
    """最初の呼び出しでコンパイルする。浮動小数の演算順はNumPyと異なりうる。"""
    a, d = attackers.stats, defenders.stats
    return _pairs(
        attackers.state.pos,
        defenders.state.pos,
        attackers.state.hp / a.max_hp,
        defenders.state.hp / d.max_hp,
        a.range,
        d.range,
        a.power,
        d.power,
    )
