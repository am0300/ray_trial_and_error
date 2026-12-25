"""マルチエージェント環境の契約とKODOKU環境。"""

import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
from gymnasium.spaces import Box
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.typing import MultiAgentDict

from kodoku.config import Config
from kodoku.observation import Observations, build_observations
from kodoku.reward import Finish, attack_reward, finish, symmetric_reward
from simulator.engine import SimpleBattlefieldSimulator


class MultiEnvWrapper(MultiAgentEnv, ABC):
    """学習設定とイベント集計に必要な操作を定義する。"""

    @abstractmethod
    def get_policy_mapping_fn(self) -> Callable[[str, MultiAgentEpisode | None], str]:
        """エージェントとモジュールの対応関数を返す。"""

    @abstractmethod
    def get_spaces(self) -> dict[str, tuple[Box, Box]]:
        """方策ごとの観測空間と行動空間を返す。"""

    @abstractmethod
    def log(self) -> dict:
        """最後のステップで発生したイベントを返す。"""


type StepResult = tuple[
    Observations,
    dict[str, float],
    dict[str, bool],
    dict[str, bool],
    dict[str, dict[str, Any]],
]


class SimpleBattlefieldEnv(MultiEnvWrapper):
    """対戦ルールと方策の共有を独立して指定できる戦場環境。"""

    def __init__(self, config: dict[str, Any]) -> None:
        """環境の初期化."""
        super().__init__()
        self.config = Config.from_dict(config)
        self.render_enabled = self.config.render and bool(os.getenv("DISPLAY"))
        self.sim: SimpleBattlefieldSimulator
        self._window_open = False
        self.finish: Finish | None = None
        self.events: dict[str, float] = {}
        self.possible_agents = [
            f"{team}{i}"
            for team, count in (
                ("atk", self.config.atk_num),
                ("def", self.config.def_num),
            )
            for i in range(count)
        ]
        self.agents = self.possible_agents.copy()
        self._modules = {
            agent: agent[:3] if self.config.policy_sharing == "team" else agent
            for agent in self.agents
        }
        spaces_by_module = self.get_spaces()
        self.observation_spaces = {
            a: spaces_by_module[m][0] for a, m in self._modules.items()
        }
        self.action_spaces = {
            a: spaces_by_module[m][1] for a, m in self._modules.items()
        }

    def get_spaces(self) -> dict[str, tuple[Box, Box]]:
        """学習モジュールごとに観測空間と行動空間を返す。"""
        obs = Box(0, 1, (3 * len(self.possible_agents),), dtype=np.float32)
        act = Box(-1, 1, (2,), dtype=np.float32)
        return dict.fromkeys(self._modules.values(), (obs, act))

    def get_policy_mapping_fn(self) -> Callable[[str, MultiAgentEpisode | None], str]:
        """環境本体をキャプチャせずにエージェントを方策に割り当てる。"""
        modules = self._modules

        def mapping(
            agent_id: str, episode: MultiAgentEpisode | None, **kwargs: Any
        ) -> str:
            return modules[agent_id]

        return mapping

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observations, dict[str, Any]]:
        """初期配置を作り直し、全員を行動対象に戻す。"""
        super().reset(seed=seed, options=options)
        self.sim = SimpleBattlefieldSimulator(self.config, rng=self.np_random)
        # ユニットの行番号は撃破後も固定。reset時に新しい配列へ結び直す。
        self._rows = {
            f"{team.stats.name}{i}": (team.state, i)
            for team in (self.sim.attackers, self.sim.defenders)
            for i in range(len(team.state.hp))
        }
        self.events = {}
        self.finish = None
        self.agents = self.possible_agents.copy()
        return self.get_obs(), {}

    def step(self, action_dict: MultiAgentDict) -> StepResult:
        """今回の行動対象にだけ報酬と終了フラグを返す。"""
        for name in self.agents:
            state, index = self._rows[name]
            if state.hp[index] > 0:
                state.accel[index] = action_dict[name]

        events = self.events = self.sim.step()
        self.finish = finish(
            events, defense_line=self.sim.uses_defense_line, length=self.sim.elapsed
        )
        timeout = self.finish is not None and self.finish.timeout
        done = self.finish is not None and not timeout
        reward = (
            attack_reward(events)
            if self.sim.uses_defense_line
            else symmetric_reward(events)
        )
        rewards = {}
        terminated = {}
        truncated = {}
        survivors = []
        for name in self.agents:
            state, index = self._rows[name]
            eliminated = done or bool(state.hp[index] <= 0)
            rewards[name] = reward if name.startswith("atk") else -reward
            terminated[name] = eliminated
            truncated[name] = timeout and not eliminated
            if not eliminated:
                survivors.append(name)
        terminated["__all__"] = done
        truncated["__all__"] = timeout
        # 時間切れのときは価値推定に必要な最終観測を返す。
        obs = build_observations(self.sim, survivors)
        self.agents = [] if timeout else survivors
        if self.render_enabled:
            self.render()
        return obs, rewards, terminated, truncated, {}

    def log(self) -> dict[str, dict[str, float]]:
        """直近のイベントをコールバックに渡す。"""
        return {"events": self.events}

    def get_obs(self) -> Observations:
        """現在の行動対象の観測を返す。"""
        return build_observations(self.sim, self.agents)

    def render(self, mode: str = "human") -> None:
        """表示が要求された場合のみOpenCVを初期化する。"""
        if mode != "human":
            raise NotImplementedError(mode)
        from simulator import renderer

        self._window_open = True
        if not renderer.show(self.sim, self.config.render_delay_ms):
            self.close()

    def close(self) -> None:
        """描画を停止する。未描画時はGUIにアクセスしない。"""
        if self._window_open:
            from simulator import renderer

            renderer.close()
            self._window_open = False
        self.render_enabled = False
