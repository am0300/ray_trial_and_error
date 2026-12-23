"""Ray Tuneでの学習とチェックポイント管理。"""

from pathlib import Path
from typing import Any

from ray import tune
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EPISODE_MODULE_RETURN_MEAN,
    EPISODE_RETURN_MEAN,
)
from ray.tune.result_grid import ResultGrid

from kodoku.env_wrapper import MultiEnvWrapper
from kodoku.schemas import SelfPlayConfig, TrainingConfig
from kodoku.self_play.policy import PolicyMappingManager
from kodoku.training.algorithm import get_algorithm_config
from kodoku.training.runtime import ray_session


def tune_function(
    log_dir: str,
    env_class: type[MultiEnvWrapper],
    callbacks: type[RLlibCallback],
    train_config: TrainingConfig,
    env_config: dict[str, Any],
    policy_mapping_manager: PolicyMappingManager | None = None,
    ray_config: dict[str, Any] | None = None,
    self_play_config: SelfPlayConfig | None = None,
) -> ResultGrid:
    """通常学習と同じ設定で試行し、失敗した場合は元の例外を連鎖させる。"""
    config = get_algorithm_config(
        train_config,
        env_class,
        env_config,
        callbacks,
        policy_mapping_manager,
        self_play_config,
    )
    reporter = tune.CLIReporter(
        metric_columns={
            "training_iteration": "epoch",
            "battle/matches_total": "matches",
            "battle/atk_win_rate": "atk_win",
            "battle/def_win_rate": "def_win",
            "battle/draw_rate": "draw",
            f"{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}": "return",
            **{
                f"{ENV_RUNNER_RESULTS}/{EPISODE_MODULE_RETURN_MEAN}/{module_id}": module_id
                for module_id in sorted(config.policies)
            },
        }
    )
    with ray_session(ray_config):
        tuner = tune.Tuner(
            config.algo_class,
            param_space=config,
            run_config=tune.RunConfig(
                storage_path=str(Path(log_dir).resolve()),
                stop={"training_iteration": 10},
                progress_reporter=reporter,
                checkpoint_config=tune.CheckpointConfig(
                    checkpoint_frequency=2,
                    checkpoint_at_end=True,
                ),
            ),
        )
        results = tuner.fit()
        if results.errors:
            raise RuntimeError("Tune trial failed") from results.errors[0]
        return results
