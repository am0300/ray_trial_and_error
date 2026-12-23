"""強化学習で使用するシミュレータの定義."""

import numpy as np

from kodoku.schemas import Config, Unit
from simulator.objects import SimpleBattlefieldUnit
from simulator.physics import Team, distances, influence


class SimpleBattlefieldSimulator:
    """戦場全体の時間進行・戦闘処理."""

    def __init__(
        self,
        config: Config,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        """シミュレーションの初期化."""
        self.depth = config.depth  # 戦場の奥行
        self.width = config.width  # 戦場の幅
        self.timelimit = config.timelimit  # 戦闘時間
        self.def_line = config.def_line

        if rng is None:
            rng = np.random.default_rng()
        self.atk_units = [
            SimpleBattlefieldUnit(
                Unit(
                    name="atk" + str(i),
                    max_hp=config.atk_unit_hp,
                    power=config.atk_unit_power,
                    range=config.atk_unit_range,
                    speed=config.atk_unit_speed,
                ),
                pos=[
                    rng.uniform(config.atk_spawn_line, config.depth),
                    rng.uniform(0, config.width),
                ],
                accel=[0, 0],
            )
            for i in range(config.atk_num)
        ]

        self.def_units = [
            SimpleBattlefieldUnit(
                Unit(
                    name="def" + str(i),
                    max_hp=config.def_unit_hp,
                    power=config.def_unit_power,
                    range=config.def_unit_range,
                    speed=config.def_unit_speed,
                ),
                pos=[
                    rng.uniform(0, config.def_spawn_line),
                    rng.uniform(0, config.width),
                ],
                accel=[0, 0],
            )
            for i in range(config.def_num)
        ]

        self.elapsed = 0

        self._attackers = Team(self.atk_units, self.depth, self.width)
        self._defenders = Team(self.def_units, self.depth, self.width)

    def step(self) -> dict[str, float]:
        """両チームが同じ時点の状態を使って行動し、判定イベントを返す。"""
        self.elapsed += 1
        attackers, defenders = self._attackers, self._defenders
        distance = distances(attackers.positions(), defenders.positions())
        # 片方の被弾によって同一ステップの反撃が弱まらないよう、両方を先に計算する。
        attack = influence(distance, attackers.ranges, attackers.health())
        defense = influence(distance.T, defenders.ranges, defenders.health())
        killed_attackers = attackers.advance(defense, defenders.power)
        killed_defenders = defenders.advance(attack, attackers.power)
        return self._events(killed_attackers, killed_defenders)

    def _events(self, killed_attackers: int, killed_defenders: int) -> dict[str, float]:
        alive = [u for u in self.atk_units if u.hp > 0]
        events: dict[str, float] = {
            "ATK_KILLED": killed_attackers,
            "DEF_KILLED": killed_defenders,
            "TIME_ELAPSE": 1 / self.timelimit,
            # 現行の接近報酬は移動後同士の差で常に0。符号と仕様の変更は別途扱う。
            "ATK_APPROACH": 0.0,
        }
        if len(alive) <= len(self.atk_units) / 2:
            events["ATK_EXTINCT"] = 1
        if sum(u.hp > 0 for u in self.def_units) <= len(self.def_units) / 2:
            events["DEF_EXTINCT"] = 1
        if self.elapsed >= self.timelimit:
            events["TIMELIMIT"] = 1
        if sum(u.pos[0] <= self.def_line for u in alive) >= len(self.atk_units) / 2:
            events["ATK_BREACH"] = 1
        return events
