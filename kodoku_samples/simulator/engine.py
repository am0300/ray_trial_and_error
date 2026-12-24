"""戦場全体の時間進行とイベント判定。"""

import numpy as np

from kodoku.config import Config, Unit
from simulator.objects import SimpleBattlefieldUnit
from simulator.physics import Team, combat


class SimpleBattlefieldSimulator:
    """両陣営を同一時刻の状態から更新する。"""

    def __init__(
        self, config: Config, *, rng: np.random.Generator | None = None
    ) -> None:
        """同じシードで初期配置が変わらないよう各ユニットの座標を順番に引く。"""
        self.depth, self.width = config.depth, config.width
        self.def_line = config.def_line
        self.timelimit = config.timelimit
        self.elapsed = 0
        self.uses_defense_line = config.battle_mode == "asymmetric"
        self._scale = config.approach_reward_scale if self.uses_defense_line else 0.0
        self._combat = combat
        if config.physics_backend == "numba":
            from simulator.jit import combat as jit_combat

            self._combat = jit_combat
        generator = rng if rng is not None else np.random.default_rng()

        def spawn(stats: Unit, count: int, start: float, end: float) -> Team:
            positions = generator.uniform(
                [start, 0], [end, self.width], size=(count, 2)
            )
            return Team(stats, positions, self.depth, self.width)

        self.attackers = spawn(
            Unit(
                name="atk",
                max_hp=config.atk_unit_hp,
                power=config.atk_unit_power,
                range=config.atk_unit_range,
                speed=config.atk_unit_speed,
            ),
            config.atk_num,
            config.atk_spawn_line,
            self.depth,
        )
        self.defenders = spawn(
            Unit(
                name="def",
                max_hp=config.def_unit_hp,
                power=config.def_unit_power,
                range=config.def_unit_range,
                speed=config.def_unit_speed,
            ),
            config.def_num,
            0,
            config.def_spawn_line,
        )

    @property
    def atk_units(self) -> list[SimpleBattlefieldUnit]:
        """攻撃側のユニットを初期配置順に返す。"""
        return self.attackers.units

    @property
    def def_units(self) -> list[SimpleBattlefieldUnit]:
        """防御側のユニットを初期配置順に返す。"""
        return self.defenders.units

    def _remaining(self) -> float:
        # 撃破済みも初期人数に含め、撃破だけで平均距離が変動するのを防ぐ。
        return float(
            np.maximum(self.attackers.state.pos[:, 0] - self.def_line, 0).mean()
        )

    def step(self) -> dict[str, float]:
        """防衛線までの距離の減少を正の接近報酬とし、突破後の前進は加点しない。"""
        self.elapsed += 1
        before = self._remaining() if self._scale else 0.0
        attack_losses, defense_losses = self._combat(self.attackers, self.defenders)
        killed_attackers = self.attackers.advance(*attack_losses)
        killed_defenders = self.defenders.advance(*defense_losses)
        approach = (
            self._scale * (before - self._remaining()) / (self.depth - self.def_line)
            if self._scale
            else 0.0
        )
        return self._events(killed_attackers, killed_defenders, approach)

    def _events(
        self, killed_attackers: int, killed_defenders: int, approach: float
    ) -> dict[str, float]:
        a, d = self.attackers.state, self.defenders.state
        alive = a.hp > 0
        events: dict[str, float] = {
            "ATK_KILLED": killed_attackers,
            "DEF_KILLED": killed_defenders,
            "TIME_ELAPSE": 1 / self.timelimit,
            "ATK_APPROACH": approach,
        }
        if np.count_nonzero(alive) * 2 <= len(a.hp):
            events["ATK_EXTINCT"] = 1
        if np.count_nonzero(d.hp) * 2 <= len(d.hp):
            events["DEF_EXTINCT"] = 1
        if self.elapsed >= self.timelimit:
            events["TIMELIMIT"] = 1
        if self.uses_defense_line and np.count_nonzero(
            (a.pos[:, 0] <= self.def_line) & alive
        ) * 2 >= len(a.hp):
            events["ATK_BREACH"] = 1
        return events
