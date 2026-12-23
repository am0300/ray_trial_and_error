"""マルチエージェント環境のインターフェース。"""

from abc import ABC, abstractmethod
from collections.abc import Callable

from gymnasium.spaces import Box
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode


class MultiEnvWrapper(MultiAgentEnv, ABC):
    """学習設定とイベント集計に必要な操作を定義する。"""

    @abstractmethod
    def get_policy_mapping_fn(self) -> Callable[[str, MultiAgentEpisode | None], str]:
        """エージェントとモジュールの対応関数を返す。"""

    @abstractmethod
    def get_spaces(self) -> dict[str, tuple[Box, Box]]:
        """チームごとの観測空間と行動空間を返す。"""

    @abstractmethod
    def log(self) -> dict:
        """最後のステップで発生したイベントを返す。"""
