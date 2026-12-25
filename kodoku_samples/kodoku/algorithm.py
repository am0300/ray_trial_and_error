"""通常学習とTuneに共通するRayセッションとRLlib設定。"""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

import ray
from gymnasium.spaces import Box
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from kodoku.config import SelfPlayConfig, TrainingConfig
from kodoku.env import MultiEnvWrapper
from kodoku.self_play.callbacks import MatchCallbacks, MatchRouter
from kodoku.self_play.policy import (
    FictitiousSelfPlayManager,
    PolicyMappingManager,
    create_manager,
)
from kodoku.weights import initial_weights_callback


@contextmanager
def ray_session(options: dict[str, Any] | None = None) -> Iterator[None]:
    """呼び出し元が用意したRayは維持し、ここで初期化した場合だけ終了する。"""
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(**(options or {}))
    try:
        yield
    finally:
        if owns_ray:
            ray.shutdown()


def get_algorithm_config(
    train_config: TrainingConfig,
    env_class: type[MultiEnvWrapper],
    env_config: dict[str, Any],
    callbacks: type[RLlibCallback],
    policy_mapping_manager: PolicyMappingManager | None = None,
    self_play_config: SelfPlayConfig | None = None,
) -> AlgorithmConfig:
    """呼び出し元の設定を変更せずに、両チーム用のRLModuleを構成する。"""
    settings = deepcopy(train_config)
    environment = settings["environment"]
    simulation = {**env_config, **environment.pop("env_config", {})}
    sample_env = env_class(simulation)
    try:
        mapping = sample_env.get_policy_mapping_fn()
        spaces = sample_env.get_spaces()
    finally:
        sample_env.close()

    options = self_play_config or SelfPlayConfig()
    if options.mode != "disabled":
        if policy_mapping_manager is not None:
            raise ValueError("自己対戦設定と明示的なマネージャーは併用できません")
        policy_mapping_manager = create_manager(options)

    router = MatchRouter(mapping, policy_mapping_manager, options)
    specs = _module_specs(spaces, policy_mapping_manager)
    _validate_trainable(settings["multi_agent"].get("policies_to_train"), specs)
    initialize = initial_weights_callback(settings.get("initial_weights", {}))
    _configure_wolf(settings, router)

    if settings["algorithm"] == "PPO":
        config = PPOConfig()
    else:
        from ray.tune.registry import get_trainable_cls

        config = get_trainable_cls(settings["algorithm"]).get_default_config()
    return (
        config.api_stack(
            enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True
        )
        .framework(settings["framework"])
        .environment(env=env_class, env_config=simulation, **environment)
        .env_runners(**settings["env_runners"])
        .multi_agent(
            policies=set(specs), policy_mapping_fn=router, **settings["multi_agent"]
        )
        .rl_module(
            rl_module_spec=MultiRLModuleSpec(rl_module_specs=specs),
            **settings["rl_module"],
        )
        .learners(**settings["learners"])
        .training(**settings["training"])
        .evaluation(**settings["evaluation"])
        .debugging(**settings["debugging"])
        .callbacks(
            callbacks_class=[callbacks, MatchCallbacks], on_algorithm_init=initialize
        )
    )


def _configure_wolf(settings: TrainingConfig, router: MatchRouter) -> None:
    custom = (
        isinstance(router.manager, FictitiousSelfPlayManager)
        and router.manager.wolf_fn is not None
    )
    if not (router.options.wolf.enabled or custom):
        return
    if settings["algorithm"] != "PPO" or settings["framework"] != "torch":
        raise ValueError("WoLFはPyTorchのPPOに対応しています")
    from kodoku.self_play.wolf import WolfLearner

    settings["learners"]["learner_class"] = WolfLearner


def _module_specs(
    spaces: dict[str, tuple[Box, Box]], manager: PolicyMappingManager | None
) -> dict[str, RLModuleSpec]:
    specs = {}
    for team, (observation_space, action_space) in spaces.items():
        ids = manager.get_policy_mapping_list(team) if manager else [team]
        for module_id in ids:
            specs[module_id] = RLModuleSpec(
                observation_space=observation_space, action_space=action_space
            )
    return specs


def _validate_trainable(targets: Any, specs: dict[str, RLModuleSpec]) -> None:
    if targets is None or callable(targets):
        return
    if not isinstance(targets, (list, set, tuple)) or not targets:
        raise ValueError(
            "policies_to_train は null または空でないIDリストを指定してください"
        )
    unknown = set(targets) - specs.keys()
    if unknown:
        raise ValueError(f"policies_to_train: 未定義のモジュール {unknown}")
