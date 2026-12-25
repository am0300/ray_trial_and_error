"""通常学習の実行、記録、復元。"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any

from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EPISODE_MODULE_RETURN_MEAN,
    LEARNER_RESULTS,
)
from torch.utils.tensorboard import SummaryWriter

from kodoku.algorithm import get_algorithm_config, ray_session
from kodoku.config import SelfPlayConfig, TrainingConfig
from kodoku.env import MultiEnvWrapper
from kodoku.self_play.policy import PolicyMappingManager
from kodoku.weights import save_team_weights

SECTIONS = ("battle", "self_play", "wolf")


def _scalars(prefix: str, values: Mapping[str, Any]) -> Iterator[tuple[str, float]]:
    for name, value in values.items():
        if isinstance(value, Real) and isfinite(value):
            yield f"{prefix}/{name}", float(value)


def match_scalars(result: Mapping[str, Any]) -> Iterator[tuple[str, float]]:
    """戦場全体は直接、自己対戦とWoLFはモジュール別に記録する。"""
    yield from _scalars("battle", result.get("battle", {}))
    for section in ("self_play", "wolf"):
        for module, values in result.get(section, {}).items():
            yield from _scalars(f"{section}/{module}", values)


type Result = dict[str, Any]


class KODOKUTrainer:
    """学習器、TensorBoard、Rayを取得と逆の順で解放する。"""

    def __init__(
        self,
        log_dir: str,
        env_class: type[MultiEnvWrapper],
        callbacks: type[RLlibCallback],
        train_config: TrainingConfig,
        env_config: dict[str, Any],
        policy_mapping_manager: PolicyMappingManager | None = None,
        ray_config: dict[str, Any] | None = None,
        self_play_config: SelfPlayConfig | None = None,
    ) -> None:
        """設定を構築し、途中で失敗した場合も取得済みの資源を解放する。"""
        config = get_algorithm_config(
            train_config,
            env_class,
            env_config,
            callbacks,
            policy_mapping_manager,
            self_play_config,
        )
        self.log_dir = Path(log_dir)
        self._log: Result = {}
        with ExitStack() as stack:
            stack.enter_context(ray_session(ray_config))
            self.trainer = config.build_algo()
            stack.callback(self.trainer.stop)
            self.writer = SummaryWriter(log_dir)
            stack.callback(self.writer.close)
            self._resources = stack.pop_all()

    def train(
        self,
        num_epochs: int,
        start_epoch: int = 0,
        epoch_callback: Callable[["KODOKUTrainer", int, Result], None] | None = None,
    ) -> None:
        """開始番号からnum_epochs未満まで学習し、各更新後にコールバックを呼ぶ。"""
        for epoch in range(start_epoch, num_epochs):
            result = self.trainer.train()
            metrics = result[ENV_RUNNER_RESULTS]
            self._log = {
                "iteration": result["training_iteration"],
                **{name: result[name] for name in SECTIONS if name in result},
                "events": {
                    k: float(v)
                    for k, v in metrics.get("battlefield", {}).items()
                    if isfinite(v)
                },
                "returns": {
                    k: float(v)
                    for k, v in metrics.get(EPISODE_MODULE_RETURN_MEAN, {}).items()
                    if isfinite(v)
                },
            }
            self.log_to_tensorboard(epoch, result)
            print(self._log)
            if epoch_callback is not None:
                epoch_callback(self, epoch, result)

    def log_to_tensorboard(self, epoch: int, result: Result) -> None:
        """学習統計とモジュール別リターンを記録する。"""
        for tag, value in match_scalars(result):
            self.add_scalar(tag, value, epoch)
        for module_id, values in result.get(LEARNER_RESULTS, {}).items():
            for tag, value in _scalars(f"learners/{module_id}", values):
                self.add_scalar(tag, value, epoch)
        for scope, values in (
            ("train", result),
            ("evaluation", result.get("evaluation", {})),
        ):
            metrics = values.get(ENV_RUNNER_RESULTS, {})
            for key, value in metrics.get(EPISODE_MODULE_RETURN_MEAN, {}).items():
                self.add_scalar(f"{scope}/return/{key}", value, epoch)

    def add_scalar(self, name: str, value: Any, epoch: int) -> None:
        """スカラー値を記録する。"""
        self.writer.add_scalar(name, value, epoch)

    def add_figure(self, name: str, figure: Any, epoch: int) -> None:
        """グラフを記録する。"""
        self.writer.add_figure(name, figure, epoch)

    def evaluate(self) -> Result:
        """現在の重みで評価し、集計結果を返す。"""
        result = self.trainer.evaluate()
        print(
            "Evaluation:",
            result[ENV_RUNNER_RESULTS].get(EPISODE_MODULE_RETURN_MEAN, {}),
        )
        return result

    def shutdown(self) -> None:
        """自分で確保した資源を一度だけ解放する。"""
        self._resources.close()

    def log(self) -> Result:
        """最後の学習反復の集計結果を返す。"""
        return self._log

    def reward(self) -> dict[str, float]:
        """直近のモジュール別平均リターンを返す。"""
        return self._log.get("returns", {})

    def get_module(self, module_id: str) -> RLModule | None:
        """サンプリング用モジュールを取得する。"""
        return self.trainer.get_module(module_id)

    def save_team_weights(self, path: str | Path, team: str) -> Path:
        """初期重みに再利用できるよう陣営全体を1ファイルに保存する。"""
        return save_team_weights(self.trainer, path, team)

    def save_module(self, path: str | Path, module_id: str) -> str:
        """価値関数も含めるため、Learner側のモジュールを保存する。"""
        destination = str(Path(path).resolve())
        results = self.trainer.learner_group.foreach_learner(
            lambda learner: learner.module[module_id].save_to_path(destination),
            remote_actor_ids=[0],
        )
        response = next(iter(results))
        if not response.ok:
            raise response.get()
        return response.get()

    def load_module(self, path: str | Path, module_id: str) -> None:
        """指定したモジュールの状態だけを復元する。"""
        self.trainer.restore_from_path(
            str(Path(path).resolve()),
            component=f"learner_group/learner/rl_module/{module_id}",
        )

    def save_checkpoint(self, path: str | Path) -> str:
        """学習を再開できる状態を保存する。"""
        return self.trainer.save_to_path(str(Path(path).resolve()))

    def load_checkpoint(self, path: str | Path) -> None:
        """保存した学習状態を復元する。"""
        self.trainer.restore_from_path(str(Path(path).resolve()))
