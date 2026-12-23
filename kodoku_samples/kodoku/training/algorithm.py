"""通常学習とTuneに共通するRLlib設定。"""

from copy import deepcopy
from typing import Any

from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

from kodoku.env_wrapper import MultiEnvWrapper
from kodoku.schemas import SelfPlayConfig, TrainingConfig
from kodoku.self_play.factory import create_manager
from kodoku.self_play.policy import FictitiousSelfPlayManager, PolicyMappingManager
from kodoku.self_play.sync import MatchCallbacks, MatchRouter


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
        policy_mapping_manager = create_manager(options, shared="common" in spaces)

    def module_for(
        agent_id: str, episode: MultiAgentEpisode | None, **kwargs: Any
    ) -> str:
        team = mapping(agent_id, episode)
        if policy_mapping_manager is None:
            return team
        return policy_mapping_manager.get_policy_mapping(agent_id, team, episode)

    custom_wolf = (
        isinstance(policy_mapping_manager, FictitiousSelfPlayManager)
        and policy_mapping_manager.wolf_fn is not None
    )
    if options.wolf.enabled or custom_wolf:
        if settings["algorithm"] != "PPO" or settings["framework"] != "torch":
            raise ValueError("WoLFはPyTorchのPPOに対応しています")
        from kodoku.self_play.wolf import WolfLearner

        settings["learners"]["learner_class"] = WolfLearner
    router = (
        MatchRouter(mapping, policy_mapping_manager, options)
        if isinstance(policy_mapping_manager, FictitiousSelfPlayManager)
        else MatchRouter(module_for, None, options)
    )
    specs = {}
    for team, (observation_space, action_space) in spaces.items():
        ids = (
            policy_mapping_manager.get_policy_mapping_list(team)
            if policy_mapping_manager
            else [team]
        )
        for module_id in ids:
            specs[module_id] = RLModuleSpec(
                observation_space=observation_space, action_space=action_space
            )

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
        .callbacks(callbacks_class=[callbacks, MatchCallbacks])
    )
