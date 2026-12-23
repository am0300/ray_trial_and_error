"""環境のメトリクスとモデル構成の出力。"""

from collections.abc import Iterable
from typing import Any

from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger


class LogCallbacks(RLlibCallback):
    """並列環境ごとにイベントを記録する。"""

    def on_episode_step(
        self,
        *,
        episode: MultiAgentEpisode,
        env: Any,
        env_index: int,
        metrics_logger: MetricsLogger,
        **kwargs: Any,
    ) -> None:
        """現在の環境のイベントだけを反復単位で合算する。"""
        events = env.envs[env_index].unwrapped.log()["events"]
        for name, value in events.items():
            metrics_logger.log_value(("battlefield", name), float(value), reduce="sum")


def print_network_architecture(trainer: Algorithm, module_ids: Iterable[str]) -> None:
    """指定されたモジュールのネットワークを表示する。"""
    for module_id in module_ids:
        print(module_id, trainer.get_module(module_id))
