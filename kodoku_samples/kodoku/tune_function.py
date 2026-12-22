"""Run the multi-agent experiment through Ray Tune."""

from pathlib import Path

import ray
from ray import tune
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EPISODE_MODULE_RETURN_MEAN,
    EPISODE_RETURN_MEAN,
)

from kodoku.algorithm import get_algorithm_config


def tune_function(
    log_dir,
    env_class,
    callbacks,
    train_config,
    env_config,
    policy_mapping_manager=None,
    ray_config=None,
):
    config = get_algorithm_config(
        train_config, env_class, env_config, callbacks, policy_mapping_manager
    )
    reporter = tune.CLIReporter(
        metric_columns={
            "training_iteration": "epoch",
            f"{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}": "return",
            **{
                f"{ENV_RUNNER_RESULTS}/{EPISODE_MODULE_RETURN_MEAN}/{mid}": mid
                for mid in sorted(config.policies)
            },
        }
    )
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(**(ray_config or {}))
    try:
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
    finally:
        if owns_ray:
            ray.shutdown()
